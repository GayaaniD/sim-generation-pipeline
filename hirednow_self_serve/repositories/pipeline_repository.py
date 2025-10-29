from __future__ import annotations

import json
from typing import Optional
from uuid import UUID

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.db.database import DatabasePool
from hirednow_self_serve.models import PipelinePersistencePayload, PipelineSaveResult

logger = get_logger(__name__)


class PipelineRepository:
    """Persistence helper for pipeline outputs."""

    def __init__(self, pool_getter=DatabasePool.get_pool):
        self._pool_getter = pool_getter

    async def save_pipeline_result(self, payload: PipelinePersistencePayload) -> PipelineSaveResult:
        simulation_id = payload.simulation_id

        if not simulation_id:
            logger.error("Missing simulation_id in pipeline payload")
            return PipelineSaveResult(success=False, error="Missing simulation_id")

        try:
            preview_uuid = UUID(str(simulation_id))
        except ValueError:
            logger.error("Invalid simulation_id supplied to save_pipeline_result", simulation_id=simulation_id)
            return PipelineSaveResult(success=False, error="Invalid simulation_id")

        pool = await self._pool_getter()

        preview_payload = json.dumps(payload.selected_preview) if payload.selected_preview is not None else None
        test_data_payload = json.dumps(payload.test_data) if payload.test_data is not None else None
        quality_payload = json.dumps(payload.quality_metrics) if payload.quality_metrics is not None else None

        try:
            async with pool.acquire() as connection:
                async with connection.transaction():
                    current_row = await connection.fetchrow(
                        """
                        SELECT version
                        FROM ml_config_preview
                        WHERE preview_id = $1
                        FOR UPDATE
                        """,
                        preview_uuid,
                    )

                    if not current_row:
                        logger.error("Preview not found for pipeline result", simulation_id=simulation_id)
                        return PipelineSaveResult(success=False, error=f"Preview not found: {simulation_id}")

                    current_version = current_row["version"] or 0
                    new_version = current_version + 1
                    parent_version: Optional[int] = current_version if current_version > 0 else None

                    row = await connection.fetchrow(
                        """
                        UPDATE ml_config_preview
                        SET version = $2,
                            parent_version = $3,
                            scenario_details = $4,
                            selected_preview = $5,
                            actor_prompt = $6,
                            critic_prompt = $7,
                            test_data = $8,
                            quality_metrics = $9,
                            ready_for_production = $10,
                            pipeline_iterations_completed = $11,
                            pipeline_execution_time = $12,
                            source_type = 'pipeline',
                            user_feedback = NULL,
                            changes_summary = NULL,
                            components_modified = NULL,
                            is_latest_version = TRUE,
                            updated_at = NOW()
                        WHERE preview_id = $1
                        RETURNING version;
                        """,
                        preview_uuid,
                        new_version,
                        parent_version,
                        payload.scenario,
                        preview_payload,
                        payload.actor_prompt,
                        payload.critic_prompt,
                        test_data_payload,
                        quality_payload,
                        payload.ready_for_production,
                        payload.iterations_completed,
                        payload.pipeline_duration_seconds,
                    )
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed to save pipeline result", simulation_id=simulation_id)
            return PipelineSaveResult(success=False, error=str(exc))

        if not row:
            logger.error("Failed to update ml_config_preview with pipeline result", simulation_id=simulation_id)
            return PipelineSaveResult(success=False, error="Failed to persist pipeline result")

        version = row["version"]
        logger.info("Pipeline result saved", simulation_id=simulation_id, version=version)
        return PipelineSaveResult(success=True, simulation_id=str(simulation_id), version=version)
