"""Simulation endpoints for the Auto Simulation Creation API."""
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from pipeline import SimulationPipeline

class SimulationRequest(BaseModel):
    """JSON payload for text-based simulation requests."""

    scenario_details: str = Field(
        ...,
        description="Full scenario description used to drive the simulation pipeline.",
    )
    scenario_name: Optional[str] = Field(
        default=None,
        description="Optional friendly identifier for the generated simulation.",
    )

class SimulationResponse(BaseModel):
    """Structured response returned by the API."""

    simulation_id: str = Field(..., description="Unique identifier for the simulation.")
    actor_prompt: str = Field(..., description="Final actor prompt produced by the pipeline.")
    critic_prompt: str = Field(..., description="Final critic prompt produced by the pipeline.")
    test_data: List[Dict[str, Any]] = Field(
        ..., description="Conversation pairs used to validate the simulation."
    )
    final_evaluation_socre: Dict[str, Any] = Field(
        ..., description="Quality metrics from the final evaluation step."
    )
    iterations_completed: int = Field(
        ..., description="Number of refinement iterations completed by the pipeline."
    )
    ready_for_production: bool = Field(
        ..., description="Whether both actor and critic prompts are production ready."
    )
    metadata: Dict[str, Any] = Field(
        ..., description="Additional metadata from the pipeline execution."
    )


router = APIRouter(prefix="/generate-sim", tags=["Generate Simulations"])
_pipeline = SimulationPipeline()

async def _run_pipeline(scenario_details: str, scenario_name: Optional[str]) -> Dict[str, Any]:
    """Execute the simulation pipeline in a worker thread."""

    return await run_in_threadpool(
        _pipeline.create_simulation, scenario_details, scenario_name
    )

def _build_response(results: Dict[str, Any]) -> SimulationResponse:
    if not results.get("pipeline_success", False):
        raise HTTPException(status_code=500, detail=results.get("errors", []))

    final_sim = results.get("final_simulation") or {}

    if not final_sim:
        raise HTTPException(
            status_code=500, detail="Pipeline completed without returning a final simulation."
        )

    response_payload = SimulationResponse(
        simulation_id=final_sim.get("simulation_id", results.get("scenario_name", "")),
        actor_prompt=final_sim.get("actor_prompt", ""),
        critic_prompt=final_sim.get("critic_prompt", ""),
        test_data=final_sim.get("test_data", []),
        final_evaluation_socre=final_sim.get("quality_metrics", {}),
        iterations_completed=final_sim.get("iterations_completed", 0),
        ready_for_production=final_sim.get("ready_for_production", False),
        metadata={
            "creation_timestamp": final_sim.get("creation_timestamp"),
            "pipeline_workflow": results,
        },
    )

    return response_payload

@router.post(
    "",
    response_model=SimulationResponse,
    summary="Create a simulation from scenario detail given as text",
)

async def create_simulation_from_text(payload: SimulationRequest) -> SimulationResponse:
    """Run the simulation pipeline using scenario details provided as plain text."""

    results = await _run_pipeline(payload.scenario_details, payload.scenario_name)
    return _build_response(results)

async def runtime_error_handler(_: Any, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})
