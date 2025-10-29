from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.db.database import DatabasePool
from hirednow_self_serve.models import (
    ChatRefinementPayload,
    ChatRefinementResult,
    PreviewGenerationPayload,
    PreviewRecord,
    PreviewStorageSummary,
    PreviewUpdatePayload,
    PreviewUpdateResult,
    PromptComponentUpdatePayload,
    RefinementMessage,
)

logger = get_logger(__name__)


class PreviewRepository:
    """Data access helper for preview entities."""

    def __init__(self, pool_getter=DatabasePool.get_pool):
        self._pool_getter = pool_getter

    async def save_previews(
        self,
        scenario_details: str,
        preview_records: Sequence[PreviewGenerationPayload],
    ) -> PreviewStorageSummary:
        saved_ids: list[str] = []
        failed_ids: list[str] = []

        if not preview_records:
            return PreviewStorageSummary(saved_ids, failed_ids)

        pool = await self._pool_getter()

        insert_query = """
            INSERT INTO ml_config_preview (
                preview_id,
                scenario_details,
                preview_payload,
                temperature,
                candidate_instructions
            )
            VALUES ($1, $2, $3::jsonb, $4, $5)
            ON CONFLICT (preview_id) DO UPDATE
            SET scenario_details = EXCLUDED.scenario_details,
                preview_payload = EXCLUDED.preview_payload,
                temperature = EXCLUDED.temperature,
                candidate_instructions = EXCLUDED.candidate_instructions,
                updated_at = NOW()
        """

        async with pool.acquire() as connection:
            async with connection.transaction():
                for record in preview_records:
                    try:
                        await connection.execute(
                            insert_query,
                            UUID(record.preview_id),
                            scenario_details,
                            json.dumps(record.preview_payload),
                            float(record.temperature),
                            record.candidate_instructions,
                        )
                        saved_ids.append(record.preview_id)
                    except Exception as exc:  # pragma: no cover - defensive logging
                        logger.exception("Failed to persist preview %s", record.preview_id, exc_info=exc)
                        failed_ids.append(record.preview_id)

        return PreviewStorageSummary(saved_ids, failed_ids)

    async def get_preview_by_id(self, preview_id: str) -> Optional[PreviewRecord]:
        try:
            preview_uuid = UUID(preview_id)
        except ValueError:
            logger.error("Invalid preview_id when fetching preview", preview_id=preview_id)
            return None

        pool = await self._pool_getter()

        query = """
            SELECT preview_id,
                   scenario_details,
                   preview_payload,
                   temperature,
                   candidate_instructions,
                   created_at,
                   updated_at,
                   version,
                   selected_preview,
                   actor_prompt,
                   critic_prompt,
                   test_data,
                   source_type,
                   quality_metrics,
                   ready_for_production,
                   pipeline_iterations_completed,
                   pipeline_execution_time,
                   user_feedback,
                   changes_summary,
                   components_modified,
                   parent_version
            FROM ml_config_preview
            WHERE preview_id = $1
        """

        try:
            async with pool.acquire() as connection:
                row = await connection.fetchrow(query, preview_uuid)
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed to load preview %s", preview_id, exc_info=exc)
            return None

        if not row:
            return None

        return PreviewRecord.from_row(row)

    async def update_preview_payload(self, payload: PreviewUpdatePayload) -> PreviewUpdateResult:
        try:
            preview_uuid = UUID(payload.preview_id)
        except ValueError:
            logger.error("Invalid preview_id when updating preview", preview_id=payload.preview_id)
            return PreviewUpdateResult(success=False, preview=None, error="Invalid preview_id")

        pool = await self._pool_getter()

        previous_version: Optional[int] = None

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
                        logger.warning("Preview not found when attempting update", preview_id=payload.preview_id)
                        return PreviewUpdateResult(success=False, preview=None, error="Preview not found")

                    current_version = current_row["version"] or 0
                    new_version = current_version + 1
                    previous_version = current_version if current_version > 0 else None

                    row = await connection.fetchrow(
                        """
                        UPDATE ml_config_preview
                        SET preview_payload = $2::jsonb,
                            version = $3,
                            parent_version = $4,
                            source_type = 'preview',
                            updated_at = NOW()
                        WHERE preview_id = $1
                        RETURNING preview_id,
                                  scenario_details,
                                  preview_payload,
                                  temperature,
                                  candidate_instructions,
                                  created_at,
                                  updated_at,
                                  version,
                                  selected_preview,
                                  actor_prompt,
                                  critic_prompt,
                                  test_data,
                                  source_type,
                                  quality_metrics,
                                  ready_for_production,
                                  pipeline_iterations_completed,
                                  pipeline_execution_time,
                                  user_feedback,
                                  changes_summary,
                                  components_modified,
                                  parent_version
                        """,
                        preview_uuid,
                        json.dumps(payload.preview_payload),
                        new_version,
                        previous_version,
                    )
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed to update preview %s", payload.preview_id, exc_info=exc)
            return PreviewUpdateResult(success=False, preview=None, error=str(exc))

        if not row:
            logger.warning("Preview not found when attempting update", preview_id=payload.preview_id)
            return PreviewUpdateResult(success=False, preview=None, error="Preview not found")

        record = PreviewRecord.from_row(row)
        return PreviewUpdateResult(success=True, preview=record)

    async def update_prompt_components(self, payload: PromptComponentUpdatePayload) -> PreviewUpdateResult:
        try:
            preview_uuid = UUID(payload.preview_id)
        except ValueError:
            logger.error("Invalid preview_id when updating prompts", preview_id=payload.preview_id)
            return PreviewUpdateResult(success=False, preview=None, error="Invalid preview_id")

        pool = await self._pool_getter()

        try:
            async with pool.acquire() as connection:
                async with connection.transaction():
                    current_row = await connection.fetchrow(
                        """
                        SELECT version, selected_preview
                        FROM ml_config_preview
                        WHERE preview_id = $1
                        FOR UPDATE
                        """,
                        preview_uuid,
                    )

                    if not current_row:
                        logger.warning("Preview not found when updating prompts", preview_id=payload.preview_id)
                        return PreviewUpdateResult(success=False, preview=None, error="Preview not found")

                    current_version = current_row["version"] or 0
                    new_version = current_version + 1
                    parent_version = current_version if current_version > 0 else None

                    if payload.selected_preview is None:
                        existing_selected = current_row.get("selected_preview")
                        if isinstance(existing_selected, str):
                            selected_preview_json = existing_selected
                        elif existing_selected is None:
                            selected_preview_json = None
                        else:
                            selected_preview_json = json.dumps(existing_selected)
                    else:
                        selected_preview_json = json.dumps(payload.selected_preview)

                    components_modified_values: Optional[List[str]] = None
                    if payload.components_modified is not None:
                        components_modified_values = list(payload.components_modified)

                    row = await connection.fetchrow(
                        """
                        UPDATE ml_config_preview
                        SET selected_preview = $2::jsonb,
                            actor_prompt = $3,
                            critic_prompt = $4,
                            candidate_instructions = COALESCE($5, candidate_instructions),
                            user_feedback = $6,
                            changes_summary = $7,
                            components_modified = $8,
                            source_type = $9,
                            version = $10,
                            parent_version = $11,
                            test_data = CASE WHEN $12 THEN NULL ELSE test_data END,
                            quality_metrics = CASE WHEN $12 THEN NULL ELSE quality_metrics END,
                            ready_for_production = CASE WHEN $12 THEN NULL ELSE ready_for_production END,
                            pipeline_iterations_completed = CASE WHEN $12 THEN NULL ELSE pipeline_iterations_completed END,
                            pipeline_execution_time = CASE WHEN $12 THEN NULL ELSE pipeline_execution_time END,
                            is_latest_version = TRUE,
                            updated_at = NOW()
                        WHERE preview_id = $1
                        RETURNING preview_id,
                                  scenario_details,
                                  preview_payload,
                                  temperature,
                                  candidate_instructions,
                                  created_at,
                                  updated_at,
                                  version,
                                  selected_preview,
                                  actor_prompt,
                                  critic_prompt,
                                  test_data,
                                  source_type,
                                  quality_metrics,
                                  ready_for_production,
                                  pipeline_iterations_completed,
                                  pipeline_execution_time,
                                  user_feedback,
                                  changes_summary,
                                  components_modified,
                                  parent_version
                        """,
                        preview_uuid,
                        selected_preview_json,
                        payload.actor_prompt,
                        payload.critic_prompt,
                        payload.candidate_instructions,
                        payload.user_feedback,
                        payload.changes_summary,
                        components_modified_values,
                        payload.source_type,
                        new_version,
                        parent_version,
                        payload.reset_pipeline_fields,
                    )
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed to update prompts", preview_id=payload.preview_id)
            return PreviewUpdateResult(success=False, preview=None, error=str(exc))

        if not row:
            logger.warning("Preview not found when attempting prompt update", preview_id=payload.preview_id)
            return PreviewUpdateResult(success=False, preview=None, error="Preview not found")

        record = PreviewRecord.from_row(row)
        return PreviewUpdateResult(success=True, preview=record)

    async def save_chat_refinement(self, payload: ChatRefinementPayload) -> ChatRefinementResult:
        try:
            preview_uuid = UUID(payload.simulation_id)
        except ValueError:
            logger.error("Invalid simulation_id for chat refinement", simulation_id=payload.simulation_id)
            return ChatRefinementResult(success=False, error="Invalid simulation_id")

        pool = await self._pool_getter()

        actor_prompt = payload.refined_components.get("actor_prompt", "")
        critic_prompt = payload.refined_components.get("critic_prompt", "")
        test_data_payload = json.dumps(payload.refined_components.get("test_data", []))
        components_modified = payload.changes_made.get("components_modified", []) or []
        change_summary = payload.changes_made.get("change_summary", "")
        user_feedback_msg = payload.user_feedback or ""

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
                        logger.error("Simulation not found for refinement", simulation_id=payload.simulation_id)
                        return ChatRefinementResult(success=False, error=f"Simulation not found: {payload.simulation_id}")

                    current_version = current_row["version"] or 0
                    previous_version = current_version
                    new_version = current_version + 1
                    parent_version = current_version if current_version > 0 else None

                    row = await connection.fetchrow(
                        """
                        UPDATE ml_config_preview
                        SET version = $2,
                            parent_version = $3,
                            actor_prompt = $4,
                            critic_prompt = $5,
                            test_data = $6,
                            user_feedback = $7,
                            changes_summary = $8,
                            components_modified = $9,
                            source_type = 'chat_refinement',
                            is_latest_version = TRUE,
                            updated_at = NOW()
                        WHERE preview_id = $1
                        RETURNING version;
                        """,
                        preview_uuid,
                        new_version,
                        parent_version,
                        actor_prompt,
                        critic_prompt,
                        test_data_payload,
                        user_feedback_msg,
                        change_summary,
                        components_modified,
                    )

                    await self._insert_refinement_messages(connection, preview_uuid, new_version, payload.messages)

        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed to save chat refinement", simulation_id=payload.simulation_id)
            return ChatRefinementResult(success=False, error=str(exc))

        if not row:
            logger.error("Failed to persist chat refinement", simulation_id=payload.simulation_id)
            return ChatRefinementResult(success=False, error="Failed to persist chat refinement")

        duration_display = payload.duration_seconds if payload.duration_seconds is not None else 0.0
        logger.info(
            "Chat refinement saved",
            simulation_id=payload.simulation_id,
            previous_version=previous_version,
            new_version=row["version"],
            duration_seconds=f"{duration_display:.2f}",
        )
        return ChatRefinementResult(success=True, simulation_id=payload.simulation_id, version=row["version"])

    async def record_refinement_messages(
        self,
        preview_id: str,
        version: int,
        messages: Sequence[RefinementMessage],
    ) -> None:
        if not messages:
            return

        try:
            preview_uuid = UUID(preview_id)
        except ValueError:
            logger.error("Invalid preview_id for refinement message logging", preview_id=preview_id)
            return

        pool = await self._pool_getter()

        try:
            async with pool.acquire() as connection:
                async with connection.transaction():
                    await self._insert_refinement_messages(connection, preview_uuid, version, messages)
        except Exception:  # pragma: no cover - defensive logging
            logger.exception("Failed to record refinement messages", preview_id=preview_id)

    async def _insert_refinement_messages(
        self,
        connection,
        preview_uuid: UUID,
        version: int,
        messages: Sequence[RefinementMessage],
    ) -> None:
        records: list[tuple[UUID, int, str, str]] = []

        for message in messages:
            if message.type not in {"user", "assistant"}:
                logger.warning("Skipping refinement message with unknown type", message_type=message.type)
                continue
            records.append((preview_uuid, version, message.type, message.content))

        if not records:
            return

        insert_query = """
            INSERT INTO user_refinement (preview_id, preview_version, message_type, message_content)
            VALUES ($1, $2, $3, $4)
        """

        await connection.executemany(insert_query, records)

    async def get_refinement_messages(self, preview_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve stored refinement dialogue for a preview.

        Parameters
        ----------
        preview_id : str
            Identifier of the preview whose refinement conversation should be returned.
        """
        try:
            preview_uuid = UUID(preview_id)
        except ValueError:
            logger.error("Invalid preview_id when fetching refinement messages", preview_id=preview_id)
            return []

        pool = await self._pool_getter()

        base_query = """
            SELECT preview_version,
                   message_type,
                   message_content,
                   created_at
            FROM user_refinement
            WHERE preview_id = $1
        """

        query = f"{base_query} ORDER BY created_at ASC, id ASC"
        params = (preview_uuid,)

        try:
            async with pool.acquire() as connection:
                rows = await connection.fetch(query, *params)
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Failed to load refinement messages", preview_id=preview_id, exc_info=exc)
            return []

        messages: List[Dict[str, Any]] = []
        for row in rows:
            row_data = dict(row)
            messages.append(
                {
                    "preview_version": row_data.get("preview_version"),
                    "type": row_data.get("message_type"),
                    "content": row_data.get("message_content", ""),
                    "created_at": row_data.get("created_at"),
                }
            )

        return messages
