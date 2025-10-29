import asyncio
import json
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.config.settings import get_settings
from hirednow_self_serve.errors.resources import ResourceNotFoundError
from hirednow_self_serve.models import (
    ChatRefinementPayload,
    PreviewGenerationPayload,
    PreviewUpdatePayload,
    PromptComponentUpdatePayload,
    RefinementMessage,
)
from hirednow_self_serve.repositories.preview_repository import PreviewRepository
from hirednow_self_serve.utils.candidate_instructions import generate_candidate_instructions
from hirednow_self_serve.utils.llm_client import create_chat_completion

preview_repository = PreviewRepository()

logger = get_logger(__name__)


async def generate_single_preview(scenario_details: str, temperature: float, preview_id: str) -> Dict:
    """
    Generate a single scenario preview with specific temperature.

    Parameters
    ----------
    scenario_details : str
        Base scenario description from user.
    temperature : float
        GPT temperature for controlling randomness (0.5, 0.7, or 0.9).
    preview_id : str
        Unique identifier for this preview.

    Returns
    -------
    Dict
        Dictionary containing:
        - success: Whether generation succeeded
        - preview: Generated preview data (if successful)
        - error: Error message (if failed)
    """

    PREVIEW_GENERATION_PROMPT = f"""
You are an expert at creating diverse simulation scenario previews.

Based on this scenario context: "{scenario_details}"

Generate ONE complete, realistic simulation scenario preview.

Return ONLY valid JSON in this exact format:
{{
    "title": "Proper Scenario title",
    "description": "Complete scenario description suitable for previewing the simulation challenge.",
    "skills_tested": ["skill1", "skill2", "skill3",...]
}}

Requirements:
- Title should be clear and professional
- Description should set up a realistic situation with a clear challenge
- Include considerable amount of skill but make sure those are relevant to the scenario
- Make it practical and actionable
- No markdown formatting, just raw JSON

Example for context "customer service training":
{{
    "title": "Handling an Upset Customer",
    "description": "A customer approaches your counter visibly frustrated because they were charged an overdraft fee they believe is unfair. They're raising their voice and demanding an immediate refund while other customers are waiting in line. You need to de-escalate the situation, address their concern professionally, and maintain policy compliance.",
    "skills_tested": ["Conflict resolution", "Empathy & active listening", "Policy adherence"]
}}"
"""

    try:
        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert scenario preview generator for professional simulations. Always respond with valid JSON only. Use standard ASCII punctuation.",
                },
                {"role": "user", "content": PREVIEW_GENERATION_PROMPT},
            ],
            temperature=temperature,
        )

        preview_text = response.choices[0].message.content.strip()

        # Clean JSON formatting
        if preview_text.startswith("```json"):
            preview_text = preview_text[7:]
        if preview_text.startswith("```"):
            preview_text = preview_text[3:]
        if preview_text.endswith("```"):
            preview_text = preview_text[:-3]

        preview_data = json.loads(preview_text.strip())

        # Add preview_id
        preview_data["preview_id"] = preview_id

        return {"success": True, "preview": preview_data, "error": None}

    except json.JSONDecodeError as e:
        return {
            "success": False,
            "preview": None,
            "error": f"JSON parsing error: {str(e)}",
        }
    except Exception as e:
        return {"success": False, "preview": None, "error": str(e)}


async def generate_previews_parallel(scenario_details: str) -> Dict:
    """
    Generate scenario previews in parallel using the configured temperatures.

    Parameters
    ----------
    scenario_details : str
        Base scenario description to generate previews from.

    Returns
    -------
    Dict
        Dictionary containing:
        - success: Whether all previews were generated successfully
        - previews: List of generated preview objects
        - errors: List of any errors encountered
    """
    preview_config = build_preview_config()
    if not preview_config:
        error_message = "Preview configuration is empty. Check preview settings."
        logger.error(error_message)
        return {"success": False, "previews": [], "errors": [error_message], "preview_config": []}

    previews = []
    errors = []
    temperature_lookup = {preview_id: temperature for preview_id, temperature in preview_config}

    tasks = [generate_single_preview(scenario_details, temperature, preview_id) for preview_id, temperature in preview_config]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for (preview_id, _temperature), result in zip(preview_config, results):
        if isinstance(result, Exception):
            errors.append(f"{preview_id}: {str(result)}")
            continue
        if result["success"]:
            previews.append(result["preview"])
        else:
            errors.append(result["error"])

    if not previews:
        return {"success": False, "previews": [], "errors": errors, "preview_config": preview_config}
    instruction_results = await asyncio.gather(
        *(generate_candidate_instructions(scenario_details, preview) for preview in previews),
        return_exceptions=True,
    )

    for preview, instructions in zip(previews, instruction_results):
        if isinstance(instructions, Exception):
            logger.exception("Candidate instruction generation failed; using placeholder", preview_id=preview["preview_id"])
            preview["candidate_instructions"] = (
                "Candidate instructions unavailable due to an internal error. "
                "Review the scenario description directly before configuring the ML experience."
            )
        else:
            preview["candidate_instructions"] = instructions

    if len(previews) < len(preview_config):
        return {
            "success": False,
            "previews": previews,
            "errors": errors or ["Partial success"],
            "preview_config": preview_config,
        }

    storage_summary = await save_previews_for_scenario(
        scenario_details,
        [
            (
                preview["preview_id"],
                preview,
                temperature_lookup.get(preview["preview_id"], 0.0),
                preview.get("candidate_instructions", ""),
            )
            for preview in previews
        ],
    )

    if storage_summary.get("failed_preview_ids"):
        logger.warning("Failed to persist previews: %s", storage_summary["failed_preview_ids"])

    return {
        "success": True,
        "previews": previews,
        "errors": errors,
        "preview_config": preview_config,
        "storage_summary": storage_summary,
    }


def build_preview_config(count: int | None = None) -> list[tuple[str, float]]:
    """
    Build the preview generation configuration with unique IDs per preview.

    Parameters
    ----------
    count : int | None, default=None
        Total previews to generate. When None, uses the configured default.

    Returns
    -------
    list[tuple[str, float]]
        Preview configuration as (preview_id, temperature) tuples.
    """

    settings = get_settings()
    total = count if count is not None else settings.num_previews_to_generate
    if total <= 0:
        return []

    temperatures = settings.preview_temperatures[:total]
    if not temperatures:
        return []

    if len(temperatures) < total:
        temperatures = temperatures + [temperatures[-1]] * (total - len(temperatures))

    return [(str(uuid4()), temp) for temp in temperatures]


async def save_previews_for_scenario(
    scenario_details: str,
    preview_records: List[Tuple[str, Dict[str, Any], float, str]],
) -> Dict[str, List[str]]:
    """
    Persist generated previews for reuse in subsequent simulation requests.

    Parameters
    ----------
    scenario_details : str
        Original scenario description supplied by the user.
    preview_records : List[Tuple[str, Dict[str, Any], float, str]]
        Sequence of (preview_id, preview_payload, temperature, candidate_instructions) tuples.

    Returns
    -------
    Dict[str, List[str]]
        Summary containing the preview IDs that were persisted and any failures.
    """
    payloads = [
        PreviewGenerationPayload(
            preview_id=preview_id,
            preview_payload=payload,
            temperature=float(temperature),
            candidate_instructions=candidate_instructions,
        )
        for preview_id, payload, temperature, candidate_instructions in preview_records
    ]

    summary = await preview_repository.save_previews(scenario_details, payloads)
    return summary.to_dict()


async def get_preview_by_id(preview_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve a stored preview along with its scenario context.

    Parameters
    ----------
    preview_id : str
        Unique ID returned from the preview generation step.

    Returns
    -------
    Optional[Dict[str, Any]]
        Dictionary containing scenario details, preview payload, and metadata.
        Returns None when no preview is found.
    """
    record = await preview_repository.get_preview_by_id(preview_id)
    return record.to_dict() if record else None


async def update_preview_payload(preview_id: str, preview_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Update a stored preview payload."""

    payload = PreviewUpdatePayload(preview_id=preview_id, preview_payload=preview_payload)
    result = await preview_repository.update_preview_payload(payload)
    return result.to_dict()


async def update_prompt_components(
    preview_id: str,
    *,
    actor_prompt: str,
    critic_prompt: str,
    source_type: str,
    selected_preview: Optional[Dict[str, Any]] = None,
    candidate_instructions: Optional[str] = None,
    user_feedback: Optional[str] = None,
    changes_summary: Optional[str] = None,
    components_modified: Optional[List[str]] = None,
    reset_pipeline_fields: bool = False,
) -> Dict[str, Any]:
    """Update prompt-related fields for a preview record."""

    payload = PromptComponentUpdatePayload(
        preview_id=preview_id,
        actor_prompt=actor_prompt,
        critic_prompt=critic_prompt,
        source_type=source_type,
        selected_preview=selected_preview,
        candidate_instructions=candidate_instructions,
        user_feedback=user_feedback,
        changes_summary=changes_summary,
        components_modified=components_modified,
        reset_pipeline_fields=reset_pipeline_fields,
    )
    result = await preview_repository.update_prompt_components(payload)
    return result.to_dict()


async def save_chat_refinement(
    simulation_id: str,
    refined_components: Dict[str, Any],
    user_feedback: str,
    changes_made: Dict[str, Any],
    duration_seconds: float,
) -> Dict[str, Any]:
    """Save chat refinement as a new version and record chat history."""
    assistant_message = _build_assistant_response(changes_made)
    messages = [
        RefinementMessage(type="user", content=user_feedback or ""),
        RefinementMessage(type="assistant", content=assistant_message),
    ]

    payload = ChatRefinementPayload(
        simulation_id=simulation_id,
        refined_components=refined_components,
        user_feedback=user_feedback,
        changes_made=changes_made,
        duration_seconds=duration_seconds,
        messages=messages,
    )

    result = await preview_repository.save_chat_refinement(payload)
    return result.to_dict()


async def record_refinement_messages(
    preview_id: str,
    version: int,
    messages: List[Dict[str, str]],
) -> None:
    """Persist refinement chat messages independent of pipeline updates."""
    if not messages:
        return

    repo_messages: List[RefinementMessage] = []
    for message in messages:
        message_type = message.get("type")
        content = message.get("content", "")
        if message_type not in {"user", "assistant"}:
            logger.warning("Skipping refinement message with unknown type", message_type=message_type)
            continue
        repo_messages.append(RefinementMessage(type=message_type, content=content))

    await preview_repository.record_refinement_messages(preview_id, version, repo_messages)


async def fetch_refinement_conversation(preview_id: str) -> Dict[str, Any]:
    """
    Retrieve the stored refinement conversation for a preview.

    Parameters
    ----------
    preview_id : str
        Identifier for the preview.
    """
    preview = await preview_repository.get_preview_by_id(preview_id)
    if not preview:
        raise ResourceNotFoundError("Preview not found", resource_type="preview", resource_id=preview_id)

    stored_messages = await preview_repository.get_refinement_messages(preview_id)

    version_candidates = [message.get("preview_version") for message in stored_messages if isinstance(message.get("preview_version"), int)]
    available_versions = sorted(set(version_candidates))

    messages = [
        {
            "preview_version": message.get("preview_version"),
            "type": message.get("type"),
            "content": message.get("content", ""),
            "created_at": message.get("created_at"),
        }
        for message in stored_messages
    ]

    return {
        "preview_id": preview_id,
        "version": None,
        "available_versions": available_versions,
        "messages": messages,
    }


def _build_assistant_response(changes_made: Dict[str, Any]) -> str:
    """Construct a concise assistant response from change metadata."""
    if not changes_made:
        return "Refinement applied successfully."

    summary = changes_made.get("change_summary") or "Refinement applied successfully."
    components = changes_made.get("components_modified") or []
    specific_changes = changes_made.get("specific_changes") or {}

    parts: List[str] = [summary.strip()]

    if components:
        readable_components = ", ".join(str(component).strip() for component in components if str(component).strip())
        if readable_components:
            parts.append(f"Updated components: {readable_components}.")

    for component, detail in specific_changes.items():
        detail_text = str(detail).strip()
        if detail_text and detail_text.lower() != "no changes":
            parts.append(f"{component}: {detail_text}")

    response = " ".join(part for part in parts if part)
    return response if response else "Refinement applied successfully."
