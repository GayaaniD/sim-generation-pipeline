"""
Database operations for simulation storage and retrieval.
Single unified table with version control for pipeline and chat refinements.
"""

import json
from typing import Dict, Optional

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.db.database import DatabasePool

logger = get_logger(__name__)


async def save_pipeline_result(pipeline_result: Dict) -> Dict:
    """
    Save pipeline-generated simulation as version 1.

    Parameters
    ----------
    pipeline_result : Dict
        Complete pipeline output from pipeline.py final_simulation containing:
        - simulation_id: Unique identifier
        - scenario: Scenario description
        - selected_preview: Preview data or None
        - actor_prompt: Actor prompt text
        - critic_prompt: Critic prompt text
        - test_data: List of conversation pairs
        - quality_metrics: Quality evaluation results
        - ready_for_production: Production readiness flag
        - iterations_completed: Number of refinement iterations
        - creation_timestamp: ISO timestamp

    Returns
    -------
    Dict
        Dictionary containing:
        - success: Whether save succeeded
        - simulation_id: The simulation identifier
        - version: Version number (always 1 for pipeline results)
        - error: Error message if save failed
    """
    simulation_id = pipeline_result.get("simulation_id")

    if not simulation_id:
        logger.error("Missing simulation_id in pipeline result")
        return {"success": False, "error": "Missing simulation_id"}

    pool = await DatabasePool.get_pool()
    if pool is None:
        return {"success": False, "error": "Database pool not available"}

    scenario = pipeline_result.get("scenario", "")
    selected_preview = pipeline_result.get("selected_preview")
    actor_prompt = pipeline_result.get("actor_prompt", "")
    critic_prompt = pipeline_result.get("critic_prompt", "")
    test_data = pipeline_result.get("test_data", [])
    quality_metrics = pipeline_result.get("quality_metrics", {})
    ready_for_production = pipeline_result.get("ready_for_production", False)
    iterations_completed = pipeline_result.get("iterations_completed", 0)
    pipeline_execution_time = pipeline_result.get("pipeline_duration_seconds")

    preview_payload = json.dumps(selected_preview) if selected_preview else None
    test_data_payload = json.dumps(test_data)
    quality_payload = json.dumps(quality_metrics)

    try:
        async with pool.acquire() as connection:
            async with connection.transaction():
                row = await connection.fetchrow(
                    """
                    INSERT INTO sim_pipeline_results (simulation_id,
                                                      version,
                                                      source_type,
                                                      scenario_details,
                                                      selected_preview,
                                                      actor_prompt,
                                                      critic_prompt,
                                                      test_data,
                                                      quality_metrics,
                                                      ready_for_production,
                                                      pipeline_iterations_completed,
                                                      is_latest_version,
                                                      parent_version,
                                                      pipeline_execution_time)
                    VALUES ($1, 1, 'pipeline',
                            $2, $3,
                            $4, $5, $6,
                            $7, $8,
                            $9, TRUE,
                            NULL, $10)
                    ON CONFLICT (simulation_id, version) DO UPDATE
                        SET updated_at = NOW()
                    RETURNING version;
                    """,
                    simulation_id,
                    scenario,
                    preview_payload,
                    actor_prompt,
                    critic_prompt,
                    test_data_payload,
                    quality_payload,
                    ready_for_production,
                    iterations_completed,
                    pipeline_execution_time,
                )

        if not row:
            logger.error(f"No version returned for pipeline result {simulation_id}")
            return {"success": False, "error": "Failed to persist pipeline result"}

        version = row["version"]
        logger.info(f"Pipeline result saved: {simulation_id} v{version}")
        return {"success": True, "simulation_id": simulation_id, "version": version}

    except Exception as exc:
        logger.exception(f"Failed to save pipeline result for {simulation_id}")
        return {"success": False, "error": str(exc)}


async def get_simulation_for_chat(simulation_id: str) -> Optional[Dict]:
    """
    Get only the components needed for chat refinement.

    Lighter weight than get_simulation() - doesn't return metadata.
    Returns the latest version of the simulation.

    Parameters
    ----------
    simulation_id : str
        Unique simulation identifier.

    Returns
    -------
    Optional[Dict]
        Dictionary with chat-relevant fields if found, None otherwise:
        - simulation_id: The simulation identifier
        - version: Current version number
        - scenario: Scenario description
        - selected_preview: Preview data
        - actor_prompt: Actor prompt text
        - critic_prompt: Critic prompt text
        - test_data: Conversation pairs
        - source_type: Origin ("pipeline" or "chat_refinement")
    """
    pool = await DatabasePool.get_pool()
    if pool is None:
        return None

    try:
        async with pool.acquire() as connection:
            row = await connection.fetchrow(
                """
                SELECT simulation_id,
                       version,
                       scenario_details,
                       selected_preview,
                       actor_prompt,
                       critic_prompt,
                       test_data,
                       source_type
                FROM sim_pipeline_results
                WHERE simulation_id = $1
                  AND is_latest_version = TRUE;
                """,
                simulation_id,
            )

        if row:
            sim_dict = dict(row)
            sim_dict["scenario"] = sim_dict.pop("scenario_details")
            logger.info(f"Loaded for chat: {simulation_id} v{sim_dict['version']}")
            return sim_dict

        logger.warning(f"Simulation not found: {simulation_id}")
        return None

    except Exception:
        logger.exception(f"Failed to get simulation for chat: {simulation_id}")
        return None


async def save_chat_refinement(
    simulation_id: str,
    refined_components: Dict,
    user_feedback: str,
    changes_made: Dict,
    duration_seconds: float,
) -> Dict:
    """
    Save chat refinement as a new version.

    Args:
        simulation_id: Simulation being refined
        refined_components: {
            "actor_prompt": str,
            "critic_prompt": str,
            "test_data": list
        }
        user_feedback: User's refinement request
        changes_made: {
            "components_modified": ["actor_prompt", "test_data"],
            "change_summary": "Brief description of changes",
            "specific_changes": {...}
        }
        duration_seconds: Refinement duration

    Returns:
        {"success": bool, "simulation_id": str, "version": int, "error": str}
    """
    pool = await DatabasePool.get_pool()
    if pool is None:
        return {"success": False, "error": "Database pool not available"}

    try:
        async with pool.acquire() as connection:
            async with connection.transaction():
                current_row = await connection.fetchrow(
                    """
                    SELECT version, scenario_details, selected_preview::text
                    FROM sim_pipeline_results
                    WHERE simulation_id = $1
                      AND is_latest_version = TRUE;
                    """,
                    simulation_id,
                )

                if not current_row:
                    logger.error(f"Simulation not found: {simulation_id}")
                    return {"success": False, "error": f"Simulation not found: {simulation_id}"}

                current_version = current_row["version"]
                scenario_details = current_row["scenario_details"]
                selected_preview = current_row["selected_preview"]
                new_version = current_version + 1

                await connection.execute(
                    """
                    UPDATE sim_pipeline_results
                    SET is_latest_version = FALSE
                    WHERE simulation_id = $1
                      AND version = $2;
                    """,
                    simulation_id,
                    current_version,
                )

                preview_value = selected_preview
                if isinstance(selected_preview, dict):
                    preview_value = json.dumps(selected_preview)
                elif selected_preview is None:
                    preview_value = None

                await connection.execute(
                    """
                    INSERT INTO sim_pipeline_results (simulation_id,
                                                      version,
                                                      source_type,
                                                      scenario_details,
                                                      selected_preview,
                                                      actor_prompt,
                                                      critic_prompt,
                                                      test_data,
                                                      user_feedback,
                                                      changes_summary,
                                                      components_modified,
                                                      is_latest_version,
                                                      parent_version)
                    VALUES ($1, $2, 'chat_refinement',
                            $3, $4,
                            $5, $6, $7,
                            $8, $9, $10,
                            TRUE, $11);
                    """,
                    simulation_id,
                    new_version,
                    scenario_details,
                    preview_value,
                    refined_components.get("actor_prompt", ""),
                    refined_components.get("critic_prompt", ""),
                    json.dumps(refined_components.get("test_data", [])),
                    user_feedback,
                    changes_made.get("change_summary", ""),
                    changes_made.get("components_modified", []),
                    current_version,
                )

        duration_display = duration_seconds if duration_seconds is not None else 0.0
        logger.info(f"Chat refinement saved: {simulation_id} v{current_version} → v{new_version} in {duration_display:.2f}s")
        return {"success": True, "simulation_id": simulation_id, "version": new_version}

    except Exception as exc:
        logger.exception(f"Failed to save chat refinement for {simulation_id}")
        return {"success": False, "error": str(exc)}
