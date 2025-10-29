"""Preview domain models used across services and repositories."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence


@dataclass(slots=True)
class PreviewGenerationPayload:
    """Payload representing a preview ready to be persisted."""

    preview_id: str
    preview_payload: Dict[str, Any]
    temperature: float
    candidate_instructions: str = ""


@dataclass(slots=True)
class PreviewStorageSummary:
    """Summary returned after persisting previews."""

    saved_preview_ids: List[str] = field(default_factory=list)
    failed_preview_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, List[str]]:
        return {
            "saved_preview_ids": list(self.saved_preview_ids),
            "failed_preview_ids": list(self.failed_preview_ids),
        }


@dataclass(slots=True)
class PreviewRecord:
    """Canonical representation of a preview row stored in the database."""

    preview_id: str
    scenario_details: str
    preview_payload: Dict[str, Any]
    temperature: float
    candidate_instructions: str = ""
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    version: Optional[int] = None
    selected_preview: Optional[Dict[str, Any]] = None
    actor_prompt: Optional[str] = None
    critic_prompt: Optional[str] = None
    test_data: Optional[Any] = None
    source_type: Optional[str] = None
    quality_metrics: Optional[Dict[str, Any]] = None
    ready_for_production: Optional[bool] = None
    pipeline_iterations_completed: Optional[int] = None
    pipeline_execution_time: Optional[float] = None
    user_feedback: Optional[str] = None
    changes_summary: Optional[str] = None
    components_modified: Optional[List[str]] = None
    parent_version: Optional[int] = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "PreviewRecord":
        def _coerce_dict(value: Any) -> Optional[Dict[str, Any]]:
            if value is None:
                return None
            if isinstance(value, Mapping):
                return dict(value)
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    return None
                if isinstance(parsed, Mapping):
                    return dict(parsed)
            return None

        def _coerce_list(value: Any) -> Optional[List[Any]]:
            if value is None:
                return None
            if isinstance(value, list):
                return value
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    return None
                if isinstance(parsed, list):
                    return parsed
                return None
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                return list(value)
            return None

        preview_payload = _coerce_dict(row.get("preview_payload")) or {}
        candidate_instructions = row.get("candidate_instructions") or ""
        preview_payload.setdefault("candidate_instructions", candidate_instructions)

        selected_preview = _coerce_dict(row.get("selected_preview"))
        test_data = _coerce_list(row.get("test_data"))
        quality_metrics = _coerce_dict(row.get("quality_metrics"))
        components_modified = _coerce_list(row.get("components_modified"))

        return cls(
            preview_id=str(row["preview_id"]),
            scenario_details=row.get("scenario_details", ""),
            preview_payload=preview_payload,
            temperature=float(row.get("temperature", 0.0)) if row.get("temperature") is not None else 0.0,
            candidate_instructions=candidate_instructions,
            created_at=row.get("created_at"),
            updated_at=row.get("updated_at"),
            version=row.get("version"),
            selected_preview=selected_preview,
            actor_prompt=row.get("actor_prompt"),
            critic_prompt=row.get("critic_prompt"),
            test_data=test_data,
            source_type=row.get("source_type"),
            quality_metrics=quality_metrics,
            ready_for_production=row.get("ready_for_production"),
            pipeline_iterations_completed=row.get("pipeline_iterations_completed"),
            pipeline_execution_time=(float(row["pipeline_execution_time"]) if row.get("pipeline_execution_time") is not None else None),
            user_feedback=row.get("user_feedback"),
            changes_summary=row.get("changes_summary"),
            components_modified=components_modified,
            parent_version=row.get("parent_version"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preview_id": self.preview_id,
            "scenario_details": self.scenario_details,
            "preview_payload": dict(self.preview_payload),
            "temperature": self.temperature,
            "candidate_instructions": self.candidate_instructions,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "version": self.version,
            "selected_preview": self.selected_preview,
            "actor_prompt": self.actor_prompt,
            "critic_prompt": self.critic_prompt,
            "test_data": self.test_data,
            "source_type": self.source_type,
            "quality_metrics": self.quality_metrics,
            "ready_for_production": self.ready_for_production,
            "pipeline_iterations_completed": self.pipeline_iterations_completed,
            "pipeline_execution_time": self.pipeline_execution_time,
            "user_feedback": self.user_feedback,
            "changes_summary": self.changes_summary,
            "components_modified": self.components_modified,
            "parent_version": self.parent_version,
        }


@dataclass(slots=True)
class PreviewUpdatePayload:
    """Payload used when updating a preview payload."""

    preview_id: str
    preview_payload: Dict[str, Any]


@dataclass(slots=True)
class PreviewUpdateResult:
    """Result metadata from updating a preview payload."""

    success: bool
    preview: Optional[PreviewRecord]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "preview": self.preview.to_dict() if self.preview else None,
            "error": self.error,
        }


@dataclass(slots=True)
class RefinementMessage:
    """Interaction message stored during preview refinement."""

    type: str
    content: str


@dataclass(slots=True)
class ChatRefinementPayload:
    """Payload required to persist a chat refinement run."""

    simulation_id: str
    refined_components: Dict[str, Any]
    user_feedback: str
    changes_made: Dict[str, Any]
    duration_seconds: float
    messages: Sequence[RefinementMessage]


@dataclass(slots=True)
class ChatRefinementResult:
    """Persistence result for chat refinement operations."""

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


@dataclass(slots=True)
class PromptComponentUpdatePayload:
    """Payload for updating stored prompt components on a preview."""

    preview_id: str
    actor_prompt: str
    critic_prompt: str
    source_type: str
    selected_preview: Optional[Dict[str, Any]] = None
    candidate_instructions: Optional[str] = None
    user_feedback: Optional[str] = None
    changes_summary: Optional[str] = None
    components_modified: Optional[Sequence[str]] = None
    reset_pipeline_fields: bool = False
