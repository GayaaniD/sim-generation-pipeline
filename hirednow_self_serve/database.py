"""
Database operations for simulation storage and retrieval
Single unified table with version control for pipeline and chat refinements
"""

import json
from typing import Dict, Optional

from sqlalchemy import text

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.db_handler import get_database_engine

logger = get_logger(__name__)

# DATABASE CONNECTION
_engine = None


def _get_engine():
    """Get the singleton database engine"""
    global _engine
    if _engine is None:
        _engine = get_database_engine()
    return _engine


def _get_connection():
    """Get a database connection from the pool"""
    try:
        engine = _get_engine()
        return engine.connect()
    except Exception as e:
        logger.error(f"Failed to get database connection: {e}")
        return None


# SAVE PIPELINE RESULT (Version 1)
def save_pipeline_result(pipeline_result: Dict) -> Dict:
    """
    Save pipeline-generated simulation as version 1.

    Args:
        pipeline_result: Complete pipeline output from pipeline.py final_simulation:
            {
                "simulation_id": str,
                "scenario": str,
                "selected_preview": dict or None,
                "actor_prompt": str,
                "critic_prompt": str,
                "test_data": list,
                "quality_metrics": dict,
                "ready_for_production": bool,
                "iterations_completed": int,
                "creation_timestamp": str
            }

    Returns:
        {"success": bool, "simulation_id": str, "version": int, "error": str}
    """
    simulation_id = pipeline_result.get("simulation_id")

    if not simulation_id:
        logger.error("Missing simulation_id in pipeline result")
        return {"success": False, "error": "Missing simulation_id"}

    conn = _get_connection()
    if conn is None:
        return {"success": False, "error": "Database connection failed"}

    try:
        query = text("""
                     INSERT INTO sim_pipeline_results (simulation_id, version, source_type,
                                                       scenario_details, selected_preview,
                                                       actor_prompt, critic_prompt, test_data,
                                                       quality_metrics, ready_for_production,
                                                       pipeline_iterations_completed,
                                                       is_latest_version, parent_version, pipeline_execution_time)
                     VALUES (:simulation_id, 1, 'pipeline',
                             :scenario, :preview,
                             :actor, :critic, :test_data,
                             :quality, :ready, :iterations,
                             TRUE, NULL, :pipeline_execution_time)
                     ON CONFLICT (simulation_id, version) DO UPDATE
                         SET updated_at = NOW()
                     RETURNING version
                     """)

        result = conn.execute(
            query,
            {
                "simulation_id": simulation_id,
                "scenario": pipeline_result.get("scenario", ""),
                "preview": json.dumps(pipeline_result.get("selected_preview")) if pipeline_result.get("selected_preview") else None,
                "actor": pipeline_result.get("actor_prompt", ""),
                "critic": pipeline_result.get("critic_prompt", ""),
                "test_data": json.dumps(pipeline_result.get("test_data", [])),
                "quality": json.dumps(pipeline_result.get("quality_metrics", {})),
                "ready": pipeline_result.get("ready_for_production", False),
                "iterations": pipeline_result.get("iterations_completed", 0),
                "pipeline_execution_time": pipeline_result.get("pipeline_duration_seconds", None),
            },
        )

        version = result.fetchone()[0]
        conn.commit()
        conn.close()

        logger.info(f"Pipeline result saved: {simulation_id} v{version}")
        return {"success": True, "simulation_id": simulation_id, "version": version}

    except Exception as e:
        conn.rollback()
        conn.close()
        logger.exception(f"Failed to save pipeline result for {simulation_id}")
        return {"success": False, "error": str(e)}


# GET SIMULATION (Latest or Specific Version)
def get_simulation_for_chat(simulation_id: str) -> Optional[Dict]:
    """
    Get only the components needed for chat refinement.
    Lighter weight than get_simulation() - doesn't return metadata.

    Args:
        simulation_id: Unique simulation identifier

    Returns:
        Dict with only chat-relevant fields:
            - simulation_id
            - version
            - scenario
            - selected_preview
            - actor_prompt
            - critic_prompt
            - test_data
            - source_type
    """
    conn = _get_connection()
    if conn is None:
        return None

    try:
        # Only select fields needed for chat refinement
        query = text("""
                     SELECT simulation_id,
                            version,
                            scenario_details,
                            selected_preview,
                            actor_prompt,
                            critic_prompt,
                            test_data,
                            source_type
                     FROM sim_pipeline_results
                     WHERE simulation_id = :sim_id
                       AND is_latest_version = TRUE
                     """)

        result = conn.execute(query, {"sim_id": simulation_id})
        row = result.fetchone()
        conn.close()

        if row:
            sim_dict = dict(row._mapping)

            # Rename for chat_refiner compatibility
            sim_dict["scenario"] = sim_dict.pop("scenario_details")

            logger.info(f"Loaded for chat: {simulation_id} v{sim_dict['version']}")
            return sim_dict

        logger.warning(f"Simulation not found: {simulation_id}")
        return None

    except Exception as e:
        if conn:
            conn.close()
        logger.exception(f"Failed to get simulation for chat: {simulation_id}")
        return None


# SAVE CHAT REFINEMENT (New Version)
def save_chat_refinement(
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
    conn = _get_connection()
    if conn is None:
        return {"success": False, "error": "Database connection failed"}

    try:
        # Get current latest version
        query = text("""
                     SELECT version, scenario_details, selected_preview::text
                     FROM sim_pipeline_results
                     WHERE simulation_id = :sim_id
                       AND is_latest_version = TRUE
                     """)
        result = conn.execute(query, {"sim_id": simulation_id})
        row = result.fetchone()

        if not row:
            conn.close()
            logger.error(f"Simulation not found: {simulation_id}")
            return {"success": False, "error": f"Simulation not found: {simulation_id}"}

        current_version = row[0]
        scenario_details = row[1]
        selected_preview = row[2]
        new_version = current_version + 1

        # Mark old version as not latest
        update_query = text("""
                            UPDATE sim_pipeline_results
                            SET is_latest_version = FALSE
                            WHERE simulation_id = :sim_id
                              AND version = :version
                            """)
        conn.execute(update_query, {"sim_id": simulation_id, "version": current_version})

        # Insert new version
        insert_query = text("""
                            INSERT INTO sim_pipeline_results (simulation_id, version, source_type,
                                                              scenario_details, selected_preview,
                                                              actor_prompt, critic_prompt, test_data,
                                                              user_feedback, changes_summary, components_modified,
                                                              is_latest_version, parent_version)
                            VALUES (:sim_id, :version, 'chat_refinement',
                                    :scenario, :preview,
                                    :actor, :critic, :test_data,
                                    :feedback, :summary, :components,
                                    TRUE, :parent)
                            """)

        preview_value = selected_preview
        if isinstance(selected_preview, dict):
            preview_value = json.dumps(selected_preview)
        elif selected_preview is None:
            preview_value = None

        conn.execute(
            insert_query,
            {
                "sim_id": simulation_id,
                "version": new_version,
                "scenario": scenario_details,
                "preview": preview_value,
                "actor": refined_components.get("actor_prompt", ""),
                "critic": refined_components.get("critic_prompt", ""),
                "test_data": json.dumps(refined_components.get("test_data", [])),
                "feedback": user_feedback,
                "summary": changes_made.get("change_summary", ""),
                "components": changes_made.get("components_modified", []),
                "parent": current_version,
            },
        )

        conn.commit()
        conn.close()

        logger.info(f"Chat refinement saved: {simulation_id} v{current_version} → v{new_version}")
        return {"success": True, "simulation_id": simulation_id, "version": new_version}

    except Exception as e:
        conn.rollback()
        conn.close()
        logger.exception(f"Failed to save chat refinement for {simulation_id}")
        return {"success": False, "error": str(e)}
