"""Pipeline persistence data structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(slots=True)
class PipelinePersistencePayload:
    """Payload required to persist pipeline results onto previews."""

    simulation_id: str
    scenario: str
    selected_preview: Optional[Dict[str, Any]]
    actor_prompt: str
    critic_prompt: str
    test_data: Optional[Any]
    quality_metrics: Optional[Dict[str, Any]]
    ready_for_production: Optional[bool]
    iterations_completed: Optional[int]
    pipeline_duration_seconds: Optional[float]


@dataclass(slots=True)
class PipelineSaveResult:
    """Outcome of saving pipeline results."""

    success: bool
    simulation_id: Optional[str] = None
    version: Optional[int] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "simulation_id": self.simulation_id,
            "version": self.version,
            "error": self.error,
        }
