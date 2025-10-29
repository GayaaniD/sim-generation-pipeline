"""Simulation endpoints for the Auto Simulation Creation API."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Body, Path
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.services.ml_config import (
    create_previews,
    generate_stage_one_by_id,
    optimize_preview_by_id,
    refine_stage_one_by_id,
)
from hirednow_self_serve.services.preview import fetch_refinement_conversation

logger = get_logger(__name__)


class PreviewGenerationRequest(BaseModel):
    """Request model for preview generation"""

    scenario_details: str = Field(
        ...,
        description="Full scenario description for generating previews",
        examples=["Design a simulation where an AI recruiter guides a candidate through a remote onboarding process."],
    )


class ScenarioPreview(BaseModel):
    """Individual scenario preview"""

    preview_id: str = Field(..., examples=["7f78a7e6-dd99-45ac-952e-36024dc8f324"])
    title: str = Field(..., examples=["Remote Onboarding Walkthrough"])
    description: str = Field(
        ...,
        examples=[
            "Candidate must explain the onboarding steps to a new hire while addressing common remote work concerns.",
        ],
    )
    skills_tested: List[str] = Field(
        ...,
        examples=[["Process documentation", "Change management", "Stakeholder communication"]],
    )
    candidate_instructions: str = Field(
        ...,
        description="Concise reviewer guidance for the scenario and ML configuration walkthrough.",
        examples=[
            (
                "Walk the AI through onboarding a remote employee, ensuring it references equipment logistics, policy reviews, "
                "and culture onboarding touchpoints."
            ),
        ],
    )


class PreviewGenerationResponse(BaseModel):
    """Response model for preview generation"""

    previews: List[ScenarioPreview] = Field(
        ...,
        examples=[
            [
                {
                    "preview_id": "7f78a7e6-dd99-45ac-952e-36024dc8f324",
                    "title": "Remote Onboarding Walkthrough",
                    "description": "Candidate explains remote onboarding steps and handles tool access questions.",
                    "skills_tested": ["Process documentation", "Change management", "Stakeholder communication"],
                    "candidate_instructions": (
                        "Describe the onboarding plan for a remote hire and highlight how you will measure success."
                    ),
                }
            ],
        ],
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about preview generation",
        examples=[{"total_tokens": 18456, "generation_latency_ms": 1275}],
    )


class SimulationResponse(BaseModel):
    """Structured response returned by the API."""

    simulation_id: str = Field(
        ...,
        description="Unique identifier for the simulation.",
        examples=["sim-20240918-remote-onboarding"],
    )
    actor_prompt: str = Field(
        ...,
        description="Final actor prompt produced by the pipeline.",
        examples=[
            (
                "You are an AI recruiter guiding a candidate through remote onboarding. Provide clear, step-by-step instructions "
                "covering equipment delivery, account setup, and introductory meetings."
            ),
        ],
    )
    critic_prompt: str = Field(
        ...,
        description="Final critic prompt produced by the pipeline.",
        examples=[
            (
                "Review the AI recruiter's guidance for accuracy, ensure remote policies are covered, and flag any missing steps "
                "related to security or compliance."
            ),
        ],
    )
    test_data: List[Dict[str, Any]] = Field(
        ...,
        description="Conversation pairs used to validate the simulation.",
        examples=[
            [
                {
                    "input": "How do I welcome a remote hire on their first day?",
                    "expected_output": (
                        "Send a welcome message, schedule a video stand-up, and confirm their equipment has arrived with tracking."
                    ),
                }
            ],
        ],
    )
    final_evaluation_score: Dict[str, Any] = Field(
        ...,
        description="Quality metrics from the final evaluation step.",
        examples=[{"completeness": 0.93, "safety": 0.98, "commentary": "All onboarding milestones covered."}],
    )
    iterations_completed: int = Field(
        ...,
        description="Number of refinement iterations completed by the pipeline.",
        examples=[3],
    )
    ready_for_production: bool = Field(
        ...,
        description="Whether both actor and critic prompts are production ready.",
        examples=[True],
    )
    metadata: Dict[str, Any] = Field(
        ...,
        description="Additional metadata from the pipeline execution.",
        examples=[{"preview_id": "7f78a7e6-dd99-45ac-952e-36024dc8f324", "evaluation_version": "v2.4.1"}],
    )


class PromptGenerationResponse(BaseModel):
    """Response model for stage 1 prompt generation."""

    preview_id: str = Field(..., examples=["7f78a7e6-dd99-45ac-952e-36024dc8f324"])
    actor_prompt: str = Field(..., description="Generated actor prompt for stage 1.")
    critic_prompt: str = Field(..., description="Generated critic prompt for stage 1.")
    selected_preview: ScenarioPreview = Field(..., description="Preview context used for prompt generation.")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Timing and version metadata for stage 1 prompts.",
        examples=[{"duration_seconds": 1.23, "generation_method": "one_shot_single"}],
    )


class PromptRefinementRequest(BaseModel):
    """Prompt refinement request"""

    user_feedback: str = Field(
        ...,
        description="User's refinement request",
        examples=["Please emphasize cross-team collaboration and add a step about sharing onboarding feedback."],
    )


class PromptRefinementResponse(BaseModel):
    """Prompt refinement response"""

    preview_id: str = Field(..., examples=["7f78a7e6-dd99-45ac-952e-36024dc8f324"])
    actor_prompt: str = Field(..., description="Refined actor prompt after applying feedback.")
    critic_prompt: str = Field(..., description="Refined critic prompt after applying feedback.")
    candidate_instructions: str = Field(
        ...,
        description="Updated candidate instructions accompanying the refined prompts.",
        examples=[
            (
                "Review the refined onboarding walkthrough and confirm it emphasizes cross-team collaboration, "
                "shares structured feedback loops, and guides the candidate through the remote tooling setup."
            ),
        ],
    )
    changes_made: Dict[str, Any] = Field(
        ...,
        examples=[
            {
                "components_modified": ["actor_prompt"],
                "change_summary": "Clarified collaboration expectations in actor prompt.",
            }
        ],
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional information about the refinement run",
        examples=[{"duration_seconds": 0.85, "version": 3}],
    )


class RefinementConversationMessage(BaseModel):
    """Single refinement conversation message."""

    preview_version: Optional[int] = Field(None, description="Preview version associated with this message.")
    type: Literal["user", "assistant"] = Field(..., description="Role of the speaker.")
    content: str = Field(..., description="Message content stored during refinement.")
    created_at: Optional[datetime] = Field(None, description="Timestamp when the message was recorded.")


class RefinementConversationResponse(BaseModel):
    """Response structure for refinement conversation retrieval."""

    preview_id: str = Field(..., description="Preview identifier whose conversation was requested.")
    version: Optional[int] = Field(
        None,
        description="Preview version represented in the returned conversation.",
    )
    available_versions: List[int] = Field(
        default_factory=list,
        description="Sorted list of preview versions that have stored conversation history.",
    )
    messages: List[RefinementConversationMessage] = Field(default_factory=list, description="Ordered conversation log.")


# ROUTER SETUP
router = APIRouter(tags=["build"])


# API ENDPOINTS
@router.post(
    "/",
    response_model=PreviewGenerationResponse,
    summary="Generate three scenario previews from base scenario",
)
async def generate_scenario_previews(
    payload: PreviewGenerationRequest,
) -> PreviewGenerationResponse:
    """Generate previews by delegating to the service layer."""

    service_result = await create_previews(payload.scenario_details)

    return PreviewGenerationResponse(
        previews=[ScenarioPreview(**preview) for preview in service_result["previews"]],
        metadata=service_result["metadata"],
    )


@router.post(
    "/{preview_id}/generate",
    response_model=PromptGenerationResponse,
    summary="Run stage 1 prompt generation for a stored preview",
)
async def generate_stage_one_prompts_endpoint(
    preview_id: str = Path(
        ...,
        description="Identifier for the stored preview configuration.",
        example="7f78a7e6-dd99-45ac-952e-36024dc8f324",
    ),
) -> PromptGenerationResponse:
    """Run stage 1 of the pipeline and return generated prompts."""

    service_result = await generate_stage_one_by_id(preview_id)

    return PromptGenerationResponse(
        preview_id=service_result["preview_id"],
        actor_prompt=service_result["actor_prompt"],
        critic_prompt=service_result["critic_prompt"],
        selected_preview=ScenarioPreview(**service_result["selected_preview"]),
        metadata=service_result["metadata"],
    )


@router.post(
    "/{preview_id}/refine",
    response_model=PromptRefinementResponse,
    summary="Refine stage 1 prompts with user feedback",
)
async def refine_stage_one_prompts_endpoint(
    preview_id: str = Path(
        ...,
        description="Identifier for the preview to refine.",
        example="7f78a7e6-dd99-45ac-952e-36024dc8f324",
    ),
    payload: PromptRefinementRequest = Body(
        ...,
        description="Refinement instructions provided by the user.",
    ),
) -> PromptRefinementResponse:
    """Refine stage 1 prompts through the service layer."""

    service_result = await refine_stage_one_by_id(preview_id, payload.user_feedback)

    return PromptRefinementResponse(
        preview_id=service_result["preview_id"],
        actor_prompt=service_result["actor_prompt"],
        critic_prompt=service_result["critic_prompt"],
        candidate_instructions=service_result["candidate_instructions"],
        changes_made=service_result["changes_made"],
        metadata=service_result["metadata"],
    )


@router.post(
    "/{preview_id}/optimize",
    response_model=SimulationResponse,
    summary="Execute stages 2-4 to produce a full simulation",
)
async def optimize_simulation_endpoint(
    preview_id: str = Path(
        ...,
        description="Identifier for the stored preview configuration.",
        example="7f78a7e6-dd99-45ac-952e-36024dc8f324",
    ),
) -> SimulationResponse:
    """Optimize stage to generate test data, evaluate, and refine prompts."""

    service_result = await optimize_preview_by_id(preview_id)

    return SimulationResponse(**service_result)


@router.get(
    "/{preview_id}/refine/history",
    response_model=RefinementConversationResponse,
    summary="Retrieve stored refinement conversation for a preview",
)
async def get_refinement_conversation_endpoint(
    preview_id: str = Path(
        ...,
        description="Identifier for the stored preview configuration.",
        example="7f78a7e6-dd99-45ac-952e-36024dc8f324",
    ),
) -> RefinementConversationResponse:
    """Fetch full refinement chat history captured during prompt iteration."""

    conversation = await fetch_refinement_conversation(preview_id)
    return RefinementConversationResponse(**conversation)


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
