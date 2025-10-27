"""Simulation endpoints for the Auto Simulation Creation API."""

import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.core.pipeline import SimulationPipeline
from hirednow_self_serve.generators.content import generate_previews_parallel
from hirednow_self_serve.refiners.chat import execute_chat_refinement
from hirednow_self_serve.repositories.simulation import get_simulation_for_chat, save_chat_refinement, save_pipeline_result

logger = get_logger(__name__)


class PreviewGenerationRequest(BaseModel):
    """Request model for preview generation"""

    scenario_details: str = Field(
        ...,
        description="Full scenario description for generating previews",
    )


class ScenarioPreview(BaseModel):
    """Individual scenario preview"""

    preview_id: str
    title: str
    description: str
    skills_tested: List[str]


class PreviewGenerationResponse(BaseModel):
    """Response model for preview generation"""

    previews: List[ScenarioPreview]
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata about preview generation")


class SelectedPreview(BaseModel):
    """Selected preview model"""

    preview_id: str
    title: str
    description: str
    skills_tested: List[str]


class SimulationRequest(BaseModel):
    """JSON payload for text-based simulation requests."""

    scenario_details: str = Field(
        ...,
        description="Full scenario description used to drive the simulation pipeline.",
    )
    selected_preview: Optional[SelectedPreview] = Field(
        default=None,
        description="Optional selected preview from preview generation step",
    )


class SimulationResponse(BaseModel):
    """Structured response returned by the API."""

    simulation_id: str = Field(..., description="Unique identifier for the simulation.")
    actor_prompt: str = Field(..., description="Final actor prompt produced by the pipeline.")
    critic_prompt: str = Field(..., description="Final critic prompt produced by the pipeline.")
    test_data: List[Dict[str, Any]] = Field(..., description="Conversation pairs used to validate the simulation.")
    final_evaluation_score: Dict[str, Any] = Field(..., description="Quality metrics from the final evaluation step.")
    iterations_completed: int = Field(..., description="Number of refinement iterations completed by the pipeline.")
    ready_for_production: bool = Field(..., description="Whether both actor and critic prompts are production ready.")
    metadata: Dict[str, Any] = Field(..., description="Additional metadata from the pipeline execution.")


class ChatRefinementRequest(BaseModel):
    """Simple chat refinement request"""

    user_feedback: str = Field(..., description="User's refinement request")


class ChatRefinementResponse(BaseModel):
    """Simple chat refinement response"""

    updated_simulation: Dict[str, Any]
    changes_made: Dict[str, Any]


# ROUTER SETUP
router = APIRouter()
_pipeline = SimulationPipeline()


# API ENDPOINTS
@router.post(
    "/previews",
    response_model=PreviewGenerationResponse,
    summary="Generate three scenario previews from base scenario",
)
async def generate_scenario_previews(
    payload: PreviewGenerationRequest,
) -> PreviewGenerationResponse:
    """
    Generate 3 diverse scenario previews from a base scenario description.

    Uses parallel execution with different temperature settings (0.5, 0.7, 0.9)
    to generate diverse scenario variations.

    Parameters
    ----------
    payload : PreviewGenerationRequest
        Request containing the base scenario details.

    Returns
    -------
    PreviewGenerationResponse
        Response containing 3 scenario previews and generation metadata.

    Raises
    ------
    HTTPException
        If preview generation fails or produces no results.
    """

    logger.info("Preview generation request received")
    start_time = time.perf_counter()

    try:
        # Generate previews
        result = await generate_previews_parallel(payload.scenario_details)

        duration = time.perf_counter() - start_time
        logger.info(f"[Latency] Preview generation took {duration:.2f} seconds")

        # Check if generation was successful
        if not result["success"] or len(result["previews"]) == 0:
            raise HTTPException(
                status_code=500,
                detail=f"Preview generation failed: {result.get('errors', ['Unknown error'])}",
            )

        # Return response
        return PreviewGenerationResponse(
            previews=[ScenarioPreview(**preview) for preview in result["previews"]],
            metadata={
                "generation_timestamp": datetime.now().isoformat(),
                "base_context": payload.scenario_details,
                "total_duration_seconds": round(duration, 2),
                "previews_generated": len(result["previews"]),
                "temperatures_used": [0.5, 0.7, 0.9],
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error during preview generation")
        raise HTTPException(status_code=500, detail=f"Preview generation failed: {str(e)}")


@router.post(
    "/previews/{preview_id}/generate",
    response_model=SimulationResponse,
    summary="Create a simulation from scenario detail with optional preview",
)
async def create_simulation_from_text(preview_id: str, payload: SimulationRequest) -> SimulationResponse:
    """
    Run the simulation pipeline using scenario details.

    The preview_id path parameter is used for API organization. The actual preview data
    is passed in the request body (selected_preview field). Use preview_id='none' when
    generating directly without a preview.

    Parameters
    ----------
    preview_id : str
        Preview identifier for API organization (use 'none' when generating without preview).
    payload : SimulationRequest
        Request containing scenario details and optional selected preview.

    Returns
    -------
    SimulationResponse
        Complete simulation including actor/critic prompts, test data, and quality metrics.

    Raises
    ------
    HTTPException
        If pipeline execution fails or database save encounters errors.
    """
    logger.info("Simulation request received")
    start_time = time.perf_counter()

    selected_preview_dict = payload.selected_preview.model_dump() if payload.selected_preview else None

    results = await _pipeline.create_simulation(payload.scenario_details, selected_preview_dict)

    duration = time.perf_counter() - start_time
    logger.info(f"[Latency] Simulation generation took {duration:.2f} seconds")
    results["pipeline_duration_seconds"] = duration

    if not results.get("pipeline_success"):
        raise HTTPException(status_code=500, detail=results.get("errors", []))

    final_sim = results["final_simulation"]

    # SAVE TO DATABASE
    db_result = await save_pipeline_result(final_sim)

    if not db_result["success"]:
        logger.error(f"Failed to save to database: {db_result['error']}")
        # Don't fail the request, but log the error
    else:
        logger.info(f"Saved to database: {db_result['simulation_id']} v{db_result['version']}")

    return SimulationResponse(
        simulation_id=final_sim.get("simulation_id", ""),
        actor_prompt=final_sim.get("actor_prompt", ""),
        critic_prompt=final_sim.get("critic_prompt", ""),
        test_data=final_sim.get("test_data", []),
        final_evaluation_score=final_sim.get("quality_metrics", {}),
        iterations_completed=final_sim.get("iterations_completed", 0),
        ready_for_production=final_sim.get("ready_for_production", False),
        metadata={
            "creation_timestamp": final_sim.get("creation_timestamp"),
            "total_duration_seconds": duration,
            "selected_preview_used": selected_preview_dict is not None,
            "pipeline_workflow": results,
        },
    )


@router.post(
    "/{simulation_id}/refine",
    response_model=ChatRefinementResponse,
    summary="Refine simulation with user feedback",
)
async def refine_simulation_chat(
    simulation_id: str,
    payload: ChatRefinementRequest,
) -> ChatRefinementResponse:
    """
    Refine a simulation based on user feedback.

    Applies user feedback to improve actor/critic prompts and test data
    in a single LLM call. Creates a new version of the simulation while
    preserving the original simulation_id.

    Parameters
    ----------
    simulation_id : str
        Unique identifier of the simulation to refine.
    payload : ChatRefinementRequest
        Request containing user feedback for refinement.

    Returns
    -------
    ChatRefinementResponse
        Updated simulation components and summary of changes made.

    Raises
    ------
    HTTPException
        - 404 if simulation not found
        - 500 if refinement or database save fails

    Examples
    --------
    Request body: {"user_feedback": "Make actor more confident"}
    """

    logger.info(f"Refining {simulation_id}")
    start_time = time.perf_counter()

    try:
        # 1. Load from DB
        current_simulation = await get_simulation_for_chat(simulation_id)
        if not current_simulation:
            raise HTTPException(404, f"Simulation not found: {simulation_id}")

        # 2. Refine (ONE LLM call)
        result = await execute_chat_refinement(
            simulation_id,
            payload.user_feedback,
            current_simulation,
        )

        if not result["success"]:
            raise HTTPException(500, f"Refinement failed: {result['error']}")

        duration = time.perf_counter() - start_time

        # 3. Save to DB
        updated_sim = result["updated_simulation"]
        db_save_result = await save_chat_refinement(
            simulation_id=simulation_id,
            refined_components={
                "actor_prompt": updated_sim["actor_prompt"],
                "critic_prompt": updated_sim["critic_prompt"],
                "test_data": updated_sim["test_data"],
            },
            user_feedback=payload.user_feedback,
            changes_made=result["changes_made"],
            duration_seconds=duration,
        )
        if not db_save_result["success"]:
            logger.error(f"Failed to save chat refinement: {db_save_result['error']}")
        else:
            logger.info(f"Saved chat refinement: {db_save_result['simulation_id']} v{db_save_result['version']}")

        logger.info(f"Refinement done in {duration:.2f}s")

        # 4. Return result
        return ChatRefinementResponse(
            updated_simulation={
                "simulation_id": simulation_id,
                "actor_prompt": updated_sim["actor_prompt"],
                "critic_prompt": updated_sim["critic_prompt"],
                "test_data": updated_sim["test_data"],
            },
            changes_made=result["changes_made"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Refinement failed")
        raise HTTPException(500, str(e))


async def runtime_error_handler(_: Any, exc: RuntimeError) -> JSONResponse:
    """
    Handle runtime errors with appropriate HTTP responses.

    Parameters
    ----------
    _ : Any
        Unused request parameter.
    exc : RuntimeError
        The runtime error to handle.

    Returns
    -------
    JSONResponse
        HTTP 500 response with error details.
    """
    logger.error(f"Runtime error: {exc}")
    return JSONResponse(status_code=500, content={"detail": str(exc)})
