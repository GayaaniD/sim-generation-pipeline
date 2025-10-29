"""Service layer for ML configuration API workflows."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Dict

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.config.settings import get_settings
from hirednow_self_serve.errors.base import BaseAPIException
from hirednow_self_serve.errors.pipeline import PipelineError
from hirednow_self_serve.errors.resources import ResourceNotFoundError
from hirednow_self_serve.services.generate import refine_prompts_with_feedback
from hirednow_self_serve.services.ml_api import create_diorama, update_diorama_inputs
from hirednow_self_serve.services.pipeline import run_pipeline_stages_two_to_four, run_stage_one_prompts
from hirednow_self_serve.services.preview import (
    generate_previews_parallel,
    get_preview_by_id,
    record_refinement_messages,
    update_prompt_components,
)
from hirednow_self_serve.utils.candidate_instructions import generate_candidate_instructions

logger = get_logger(__name__)


async def create_previews(scenario_details: str) -> Dict[str, Any]:
    """Generate previews and compute associated metadata."""

    logger.info("Preview generation request received")
    start_time = time.perf_counter()

    try:
        generation_result = await generate_previews_parallel(scenario_details)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.exception("Unexpected error during preview generation")
        raise BaseAPIException(
            "Preview generation failed",
            status_code=500,
            details={"error": str(exc)},
        ) from exc

    duration = time.perf_counter() - start_time
    logger.info("[Latency] Preview generation completed", duration_seconds=round(duration, 2))

    previews = generation_result.get("previews", [])
    if not generation_result.get("success") or not previews:
        raise BaseAPIException(
            "Preview generation failed",
            status_code=500,
            details={"errors": generation_result.get("errors", ["unknown error"])},
        )

    preview_config = generation_result.get("preview_config", [])
    temperatures_used = [temperature for _preview_id, temperature in preview_config]

    if not temperatures_used:
        settings = get_settings()
        base_temperatures = settings.preview_temperatures
        requested = len(previews)
        if base_temperatures and requested > len(base_temperatures):
            temperatures_used = base_temperatures + [base_temperatures[-1]] * (requested - len(base_temperatures))
        else:
            temperatures_used = base_temperatures[:requested]

    storage_summary = generation_result.get(
        "storage_summary",
        {"saved_preview_ids": [], "failed_preview_ids": []},
    )

    metadata = {
        "generation_timestamp": datetime.now().isoformat(),
        "base_context": scenario_details,
        "total_duration_seconds": round(duration, 2),
        "previews_generated": len(previews),
        "temperatures_used": temperatures_used,
        "stored_preview_ids": storage_summary.get("saved_preview_ids", []),
        "preview_storage_failures": storage_summary.get("failed_preview_ids", []),
    }

    return {
        "previews": previews,
        "metadata": metadata,
    }


async def generate_stage_one_by_id(preview_id: str) -> Dict[str, Any]:
    """Run pipeline stage 1 (prompt generation) for a stored preview."""

    logger.info("Stage 1 generation request received", preview_id=preview_id)
    stored_preview = await get_preview_by_id(preview_id)
    if not stored_preview:
        raise ResourceNotFoundError("Preview not found", resource_type="preview", resource_id=preview_id)

    scenario_details: str = stored_preview["scenario_details"]
    selected_preview_dict: Dict[str, Any] = stored_preview["preview_payload"]

    start_time = time.perf_counter()
    try:
        prompt_result, stage_duration = await run_stage_one_prompts(scenario_details, selected_preview_dict)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.exception("Stage 1 generation failed", preview_id=preview_id)
        raise PipelineError(
            "Prompt generation failed",
            details={"error": str(exc), "preview_id": preview_id},
        ) from exc

    update_result = await update_prompt_components(
        preview_id,
        actor_prompt=prompt_result["actor_prompt"],
        critic_prompt=prompt_result["critic_prompt"],
        selected_preview=selected_preview_dict,
        source_type="stage1",
        components_modified=["actor_prompt", "critic_prompt"],
        reset_pipeline_fields=True,
    )

    if not update_result.get("success"):
        logger.error(
            "Failed to persist stage 1 prompts",
            preview_id=preview_id,
            error=update_result.get("error"),
        )
        raise BaseAPIException(
            "Failed to store generated prompts",
            status_code=500,
            details={
                "error": update_result.get("error"),
                "preview_id": preview_id,
            },
        )

    persisted_preview = update_result.get("preview") or {}
    updated_at = persisted_preview.get("updated_at")
    if hasattr(updated_at, "isoformat"):
        updated_at = updated_at.isoformat()

    metadata = {
        "preview_id": preview_id,
        "generation_method": prompt_result.get("method"),
        "duration_seconds": round(stage_duration, 2),
        "scenario_details": scenario_details,
        "version": persisted_preview.get("version"),
        "updated_at": updated_at,
    }

    persisted_selected_preview = persisted_preview.get("selected_preview")
    if not isinstance(persisted_selected_preview, dict):
        persisted_selected_preview = {}

    diorama_name = (
        selected_preview_dict.get("title") or selected_preview_dict.get("name") or persisted_selected_preview.get("title") or preview_id
    )

    await create_diorama(preview_id, diorama_name)
    await update_diorama_inputs(preview_id, prompt_result["actor_prompt"], prompt_result["critic_prompt"])

    logger.info("Stage 1 generation completed", preview_id=preview_id, duration_seconds=metadata["duration_seconds"])

    return {
        "preview_id": preview_id,
        "actor_prompt": prompt_result["actor_prompt"],
        "critic_prompt": prompt_result["critic_prompt"],
        "selected_preview": selected_preview_dict,
        "metadata": metadata,
    }


async def refine_stage_one_by_id(preview_id: str, user_feedback: str) -> Dict[str, Any]:
    """Refine stage 1 prompts using targeted user feedback."""

    logger.info("Refining stage 1 prompts", preview_id=preview_id)
    stored_preview = await get_preview_by_id(preview_id)
    if not stored_preview:
        raise ResourceNotFoundError("Preview not found", resource_type="preview", resource_id=preview_id)

    actor_prompt: str = stored_preview.get("actor_prompt") or ""
    critic_prompt: str = stored_preview.get("critic_prompt") or ""
    if not actor_prompt or not critic_prompt:
        raise BaseAPIException(
            "Prompts must be generated before refinement",
            status_code=409,
            details={"preview_id": preview_id},
        )

    scenario_details: str = stored_preview["scenario_details"]
    selected_preview: Dict[str, Any] = stored_preview.get("selected_preview") or stored_preview["preview_payload"]
    selected_preview_copy: Dict[str, Any] = dict(selected_preview)

    start_time = time.perf_counter()
    refinement_result = await refine_prompts_with_feedback(
        scenario_details,
        actor_prompt,
        critic_prompt,
        user_feedback,
        selected_preview=selected_preview,
    )

    if not refinement_result.get("success"):
        raise BaseAPIException(
            "Prompt refinement failed",
            status_code=500,
            details={
                "error": refinement_result.get("error"),
                "preview_id": preview_id,
            },
        )

    duration = time.perf_counter() - start_time
    changes_made = refinement_result.get("changes_made", {})
    candidate_instructions = await generate_candidate_instructions(scenario_details, selected_preview_copy)
    selected_preview_copy["candidate_instructions"] = candidate_instructions

    update_result = await update_prompt_components(
        preview_id,
        actor_prompt=refinement_result["actor_prompt"],
        critic_prompt=refinement_result["critic_prompt"],
        selected_preview=selected_preview_copy,
        candidate_instructions=candidate_instructions,
        source_type="stage1_refine",
        user_feedback=user_feedback,
        changes_summary=changes_made.get("change_summary"),
        components_modified=changes_made.get("components_modified"),
        reset_pipeline_fields=True,
    )

    if not update_result.get("success"):
        logger.error("Failed to persist prompt refinement", preview_id=preview_id, error=update_result.get("error"))
        raise BaseAPIException(
            "Failed to save refined prompts",
            status_code=500,
            details={
                "error": update_result.get("error"),
                "preview_id": preview_id,
            },
        )

    persisted_preview = update_result.get("preview") or {}
    version = persisted_preview.get("version", 0)
    assistant_message = _build_prompt_refinement_response(changes_made)
    await record_refinement_messages(
        preview_id,
        version,
        [
            {"type": "user", "content": user_feedback},
            {"type": "assistant", "content": assistant_message},
        ],
    )

    updated_at = persisted_preview.get("updated_at")
    if hasattr(updated_at, "isoformat"):
        updated_at = updated_at.isoformat()

    metadata = {
        "preview_id": preview_id,
        "duration_seconds": round(duration, 2),
        "scenario_details": scenario_details,
        "version": version,
        "updated_at": updated_at,
    }

    await update_diorama_inputs(preview_id, refinement_result["actor_prompt"], refinement_result["critic_prompt"])

    logger.info("Prompt refinement completed", preview_id=preview_id, duration_seconds=metadata["duration_seconds"])

    return {
        "preview_id": preview_id,
        "actor_prompt": refinement_result["actor_prompt"],
        "critic_prompt": refinement_result["critic_prompt"],
        "candidate_instructions": candidate_instructions,
        "changes_made": changes_made,
        "metadata": metadata,
    }


async def optimize_preview_by_id(preview_id: str) -> Dict[str, Any]:
    """Execute pipeline stages 2-4 to create a full simulation."""

    logger.info("Optimization (stages 2-4) requested", preview_id=preview_id)
    stored_preview = await get_preview_by_id(preview_id)
    if not stored_preview:
        raise ResourceNotFoundError("Preview not found", resource_type="preview", resource_id=preview_id)

    actor_prompt: str = stored_preview.get("actor_prompt") or ""
    critic_prompt: str = stored_preview.get("critic_prompt") or ""
    if not actor_prompt or not critic_prompt:
        raise BaseAPIException(
            "Generate prompts before optimization",
            status_code=409,
            details={"preview_id": preview_id},
        )

    scenario_details: str = stored_preview["scenario_details"]
    selected_preview: Dict[str, Any] = stored_preview.get("selected_preview") or stored_preview["preview_payload"]

    prompt_result = {
        "success": True,
        "actor_prompt": actor_prompt,
        "critic_prompt": critic_prompt,
        "method": stored_preview.get("source_type", "stage1"),
    }

    start_time = time.perf_counter()
    try:
        pipeline_result = await run_pipeline_stages_two_to_four(
            preview_id,
            scenario_details,
            prompt_result,
            selected_preview,
        )
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.exception("Optimization pipeline execution failed", preview_id=preview_id)
        raise PipelineError(
            "Simulation pipeline execution failed",
            details={"error": str(exc), "preview_id": preview_id},
        ) from exc

    duration = time.perf_counter() - start_time
    logger.info("Optimization completed", preview_id=preview_id, duration_seconds=round(duration, 2))

    if not pipeline_result.get("pipeline_success"):
        raise PipelineError(
            "Simulation pipeline failed",
            details={
                "errors": pipeline_result.get("errors", []),
                "preview_id": preview_id,
            },
        )

    final_sim = pipeline_result["final_simulation"]
    persistence_result = pipeline_result.get("persistence_result", {})

    metadata = {
        "creation_timestamp": final_sim.get("creation_timestamp"),
        "selected_preview_used": selected_preview is not None,
        "preview_source": "database",
        "stored_preview_id": preview_id,
        "pipeline_duration_seconds": pipeline_result.get("pipeline_duration_seconds"),
        "stage_timings": pipeline_result.get("stage_timings", {}),
        "persisted": persistence_result.get("success", False),
    }

    return {
        "simulation_id": final_sim.get("simulation_id", ""),
        "actor_prompt": final_sim.get("actor_prompt", ""),
        "critic_prompt": final_sim.get("critic_prompt", ""),
        "test_data": final_sim.get("test_data", []),
        "final_evaluation_score": final_sim.get("quality_metrics", {}),
        "iterations_completed": final_sim.get("iterations_completed", 0),
        "ready_for_production": final_sim.get("ready_for_production", False),
        "metadata": metadata,
    }


def _build_prompt_refinement_response(changes_made: Dict[str, Any]) -> str:
    """Create a concise assistant response summarizing prompt refinements."""
    if not changes_made:
        return "Prompts updated successfully."

    summary = changes_made.get("change_summary") or "Prompts updated successfully."
    components = changes_made.get("components_modified") or []
    specific_changes = changes_made.get("specific_changes") or {}

    parts = [summary.strip()]

    if components:
        component_list = ", ".join(str(component).strip() for component in components if str(component).strip())
        if component_list:
            parts.append(f"Components updated: {component_list}.")

    for component, details in specific_changes.items():
        details_text = str(details).strip()
        if details_text and details_text.lower() != "no changes":
            parts.append(f"{component}: {details_text}")

    return " ".join(part for part in parts if part) or "Prompts updated successfully."
