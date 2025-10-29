"""
End-to-End Simulation Generation Pipeline
Takes a scenario as input and produces a complete, validated simulation as output.
"""

import asyncio
import json
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

from hirednow_self_serve.benchmarks.conversations import GOLDEN_CONV_EXAMPLE
from hirednow_self_serve.benchmarks.prompts import GOLDEN_PROMPT_EXAMPLES
from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.models import PipelinePersistencePayload
from hirednow_self_serve.refiners.iterative import execute_refinement_process
from hirednow_self_serve.repositories.pipeline_repository import PipelineRepository
from hirednow_self_serve.services.evaluate import (
    determine_refinement_need,
    evaluate_actor_prompt,
    evaluate_character_consistency,
    evaluate_critic_prompt,
    evaluate_test_data_quality,
    generate_quality_summary,
)
from hirednow_self_serve.services.generate import generate_prompt, generate_test_data

logger = get_logger(__name__)
pipeline_repository = PipelineRepository()

# Cached golden examples used throughout the pipeline
PROMPT_EXAMPLE = GOLDEN_PROMPT_EXAMPLES[1]
CONVERSATION_EXAMPLE = GOLDEN_CONV_EXAMPLE[1]
GOLDEN_PROMPT = GOLDEN_PROMPT_EXAMPLES[0]
GOLDEN_CONVERSATION = GOLDEN_CONV_EXAMPLE[0]


async def generate_preview(
    preview_id: str,
    scenario_details: str,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """
    Main pipeline function: Create a complete simulation from scenario details.

    Executes the full 4-stage pipeline:
    1. Prompt Generation - Generate actor and critic prompts
    2. Test Data Generation - Create conversation pairs
    3. Evaluation - Assess quality metrics
    4. Refinement - Iteratively improve outputs

    Parameters
    ----------
    preview_id : str
        Unique identifier for the preview.
    scenario_details : str
        The business scenario description to create a simulation from.
    selected_preview : Optional[Dict], default=None
        Optional preview data to guide simulation generation.

    Returns
    -------
    Dict
        Pipeline results including intermediate stages and the final simulation.
    """

    if selected_preview:
        scenario_name = selected_preview.get("title", "unnamed")
    else:
        scenario_name = f"simulation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    logger.info(f"Starting E2E pipeline for scenario: {scenario_name}")

    pipeline_results = {
        "scenario_name": scenario_name,
        "scenario_details": scenario_details,
        "selected_preview": selected_preview,
        "timestamp": datetime.now().isoformat(),
        "pipeline_success": True,
        "errors": [],
    }

    # Initialize timing variables
    stage1_time = 0.0
    stage2_time = 0.0
    stage3_time = 0.0
    stage4_time = 0.0

    total_start = time.perf_counter()

    try:
        prompt_result, stage1_time = await run_stage_one_prompts(scenario_details, selected_preview)
        test_data_result, stage2_time = await run_stage_two_test_data(scenario_details, prompt_result, selected_preview)
        evaluation_results, stage3_time = await run_stage_three_evaluation(
            scenario_details,
            prompt_result,
            test_data_result,
            selected_preview,
        )
        refinement_result, stage4_time = await run_stage_four_refinement(
            scenario_details,
            prompt_result,
            test_data_result,
            evaluation_results,
            selected_preview,
            3,
        )

        # Create final simulation package
        final_simulation = {
            "preview_id": preview_id,
            "simulation_id": preview_id,
            "scenario": scenario_details,
            "selected_preview": selected_preview,
            "actor_prompt": refinement_result["final_prompts"]["actor_prompt"],
            "critic_prompt": refinement_result["final_prompts"]["critic_prompt"],
            "test_data": refinement_result["final_test_data"]["test_data"],
            "quality_metrics": refinement_result["final_evaluation"]["overall_quality_summary"],
            "ready_for_production": refinement_result["final_evaluation"]["overall_quality_summary"]["overall_pipeline_status"][
                "both_components_ready"
            ],
            "iterations_completed": refinement_result["iterations_completed"],
            "creation_timestamp": datetime.now().isoformat(),
        }

        # Store all results
        pipeline_results.update(
            {
                "stage_1_prompts": prompt_result,
                "stage_2_test_data": test_data_result,
                "stage_3_evaluation": evaluation_results,
                "stage_4_refinement": refinement_result,
                "final_simulation": final_simulation,
            }
        )

        # Save results
        await asyncio.to_thread(_save_results, scenario_name, pipeline_results)

        logger.info(f"Pipeline completed successfully for {scenario_name}")

    except Exception as exc:  # pragma: no cover - defensive logging/aggregation
        logger.error(f"Pipeline failed: {exc}")
        pipeline_results["pipeline_success"] = False
        pipeline_results["errors"].append(str(exc))

    total_time = time.perf_counter() - total_start
    pipeline_results["pipeline_duration_seconds"] = total_time

    final_simulation = pipeline_results.get("final_simulation")
    if final_simulation:
        # Ensure duration and identifiers are consistent for downstream consumers
        final_simulation["pipeline_duration_seconds"] = total_time
        final_simulation["preview_id"] = preview_id
        pipeline_results["final_simulation"] = final_simulation

        if pipeline_results["pipeline_success"]:
            persistence_result = await _save_pipeline_result(final_simulation)
            pipeline_results["persistence_result"] = persistence_result

    logger.info(
        f"[Pipeline Timing] stage1={stage1_time:.2f}s | stage2={stage2_time:.2f}s | "
        f"evaluation={stage3_time:.2f}s | refinement={stage4_time:.2f}s | total={total_time:.2f}s"
    )
    return pipeline_results


async def run_stage_one_prompts(
    scenario_details: str,
    selected_preview: Optional[Dict],
) -> Tuple[Dict, float]:
    """
    Stage 1: Prompt Generation.
    """
    logger.info("Stage 1: Generating prompts...")
    stage_start = time.perf_counter()
    prompt_result = await generate_prompt(scenario_details, PROMPT_EXAMPLE, selected_preview)
    stage_time = time.perf_counter() - stage_start

    if not prompt_result["success"]:
        raise RuntimeError(f"Prompt generation failed: {prompt_result['error']}")

    logger.info("Prompts generated successfully")
    return prompt_result, stage_time


async def run_stage_two_test_data(
    scenario_details: str,
    prompt_result: Dict,
    selected_preview: Optional[Dict],
) -> Tuple[Dict, float]:
    """
    Stage 2: Test Data Generation.
    """
    logger.info("Stage 2: Generating test data...")
    stage_start = time.perf_counter()
    test_data_result = await generate_test_data(
        scenario_details,
        prompt_result["actor_prompt"],
        CONVERSATION_EXAMPLE,
        selected_preview,
    )
    stage_time = time.perf_counter() - stage_start

    if not test_data_result["success"]:
        raise RuntimeError(f"Test data generation failed: {test_data_result['error']}")

    logger.info(f"Test data generated successfully ({test_data_result['num_pairs']} pairs)")
    return test_data_result, stage_time


async def run_stage_three_evaluation(
    scenario_details: str,
    prompt_result: Dict,
    test_data_result: Dict,
    selected_preview: Optional[Dict],
) -> Tuple[Dict, float]:
    """
    Stage 3: Evaluation of generated content.
    """
    logger.info("Stage 3: Evaluating generated content...")
    stage_start = time.perf_counter()

    (
        actor_eval,
        critic_eval,
        char_eval,
        test_eval,
    ) = await asyncio.gather(
        evaluate_actor_prompt(
            prompt_result["actor_prompt"],
            scenario_details,
            GOLDEN_PROMPT,
            selected_preview,
        ),
        evaluate_critic_prompt(
            prompt_result["critic_prompt"],
            prompt_result["actor_prompt"],
            scenario_details,
            GOLDEN_PROMPT,
            selected_preview,
        ),
        evaluate_character_consistency(
            test_data_result["conversation_pairs"],
            prompt_result["actor_prompt"],
            scenario_details,
        ),
        evaluate_test_data_quality(
            test_data_result["conversation_pairs"],
            prompt_result["actor_prompt"],
            scenario_details,
            GOLDEN_CONVERSATION,
            selected_preview,
        ),
    )

    evaluation_errors = []
    for eval_name, eval_result in {
        "Actor": actor_eval,
        "Critic": critic_eval,
        "Character": char_eval,
        "Test": test_eval,
    }.items():
        if not eval_result["success"]:
            evaluation_errors.append(f"{eval_name} evaluation failed: {eval_result['error']}")

    if evaluation_errors:
        raise RuntimeError("; ".join(evaluation_errors))

    evaluation_results = {
        "evaluation_success": True,
        "actor_prompt_evaluation": actor_eval["evaluation"],
        "critic_prompt_evaluation": critic_eval["evaluation"],
        "character_consistency_evaluation": char_eval["evaluation"],
        "test_data_evaluation": test_eval["evaluation"],
        "critical_issues": [],
        "errors": [],
    }

    if char_eval["evaluation"]["overall_character_score"] < 5.0:
        evaluation_results["critical_issues"].append("CRITICAL: Character consistency failure")
        logger.warning("WARNING: Critical character consistency failure detected!")

    evaluation_results["overall_quality_summary"] = generate_quality_summary(evaluation_results)
    evaluation_results["refinement_required"] = determine_refinement_need(evaluation_results)

    stage_time = time.perf_counter() - stage_start
    logger.info("Evaluation completed successfully")
    return evaluation_results, stage_time


async def run_stage_four_refinement(
    scenario_details: str,
    prompt_result: Dict,
    test_data_result: Dict,
    evaluation_results: Dict,
    selected_preview: Optional[Dict],
    max_iterations: int,
) -> Tuple[Dict, float]:
    """
    Stage 4: Refinement process.
    """
    logger.info("Stage 4: Refinement process...")
    stage_start = time.perf_counter()

    prompts_dict = {
        "actor_prompt": prompt_result["actor_prompt"],
        "critic_prompt": prompt_result["critic_prompt"],
    }

    test_data_dict = {
        "test_data": test_data_result["conversation_pairs"],
        "num_test_pairs": test_data_result["num_pairs"],
    }

    refinement_result = await execute_refinement_process(
        prompts_dict,
        test_data_dict,
        evaluation_results,
        scenario_details,
        GOLDEN_PROMPT,
        GOLDEN_CONVERSATION,
        evaluate_func=_evaluate_for_refinement,
        max_iterations=max_iterations,
        selected_preview=selected_preview,
    )

    stage_time = time.perf_counter() - stage_start
    logger.info(f"Refinement completed ({refinement_result['iterations_completed']} iterations)")
    return refinement_result, stage_time


async def run_pipeline_stages_two_to_four(
    preview_id: str,
    scenario_details: str,
    prompt_result: Dict,
    selected_preview: Optional[Dict],
    *,
    max_refinement_iterations: int = 3,
) -> Dict[str, Any]:
    """Execute pipeline stages 2-4 starting from existing prompts."""

    logger.info(
        "Starting partial pipeline from Stage 2",
        preview_id=preview_id,
        has_selected_preview=selected_preview is not None,
    )

    pipeline_results: Dict[str, Any] = {
        "preview_id": preview_id,
        "scenario_details": scenario_details,
        "selected_preview": selected_preview,
        "stage_1_prompts": prompt_result,
        "pipeline_success": True,
        "errors": [],
    }

    stage2_time = 0.0
    stage3_time = 0.0
    stage4_time = 0.0

    total_start = time.perf_counter()

    try:
        test_data_result, stage2_time = await run_stage_two_test_data(
            scenario_details,
            prompt_result,
            selected_preview,
        )
        evaluation_results, stage3_time = await run_stage_three_evaluation(
            scenario_details,
            prompt_result,
            test_data_result,
            selected_preview,
        )
        refinement_result, stage4_time = await run_stage_four_refinement(
            scenario_details,
            prompt_result,
            test_data_result,
            evaluation_results,
            selected_preview,
            max_refinement_iterations,
        )

        final_simulation = {
            "preview_id": preview_id,
            "simulation_id": preview_id,
            "scenario": scenario_details,
            "selected_preview": selected_preview,
            "actor_prompt": refinement_result["final_prompts"]["actor_prompt"],
            "critic_prompt": refinement_result["final_prompts"]["critic_prompt"],
            "test_data": refinement_result["final_test_data"]["test_data"],
            "quality_metrics": refinement_result["final_evaluation"]["overall_quality_summary"],
            "ready_for_production": refinement_result["final_evaluation"]["overall_quality_summary"]["overall_pipeline_status"][
                "both_components_ready"
            ],
            "iterations_completed": refinement_result["iterations_completed"],
            "creation_timestamp": datetime.now().isoformat(),
        }

        pipeline_results.update(
            {
                "stage_2_test_data": test_data_result,
                "stage_3_evaluation": evaluation_results,
                "stage_4_refinement": refinement_result,
                "final_simulation": final_simulation,
            }
        )

    except Exception as exc:  # pragma: no cover - defensive logging/aggregation
        logger.error("Partial pipeline failed", preview_id=preview_id, error=str(exc))
        pipeline_results["pipeline_success"] = False
        pipeline_results.setdefault("errors", []).append(str(exc))

    total_time = time.perf_counter() - total_start
    pipeline_results["pipeline_duration_seconds"] = total_time

    pipeline_results["stage_timings"] = {
        "stage2_seconds": round(stage2_time, 2),
        "stage3_seconds": round(stage3_time, 2),
        "stage4_seconds": round(stage4_time, 2),
        "total_seconds": round(total_time, 2),
    }

    final_simulation = pipeline_results.get("final_simulation")
    if pipeline_results["pipeline_success"] and final_simulation:
        final_simulation["pipeline_duration_seconds"] = total_time
        persistence_result = await _save_pipeline_result(final_simulation)
        pipeline_results["persistence_result"] = persistence_result

    logger.info(
        "[Partial Pipeline Timing] stage2=%0.2fs | evaluation=%0.2fs | refinement=%0.2fs | total=%0.2fs",
        stage2_time,
        stage3_time,
        stage4_time,
        total_time,
    )
    return pipeline_results


async def _save_pipeline_result(pipeline_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Persist a completed pipeline run directly onto the preview record.

    Returns
    -------
    Dict[str, Any]
        {
            "success": bool,
            "simulation_id": str,
            "version": int,
            "error": Optional[str],
        }
    """
    payload = PipelinePersistencePayload(
        simulation_id=pipeline_result.get("simulation_id"),
        scenario=pipeline_result.get("scenario", ""),
        selected_preview=pipeline_result.get("selected_preview"),
        actor_prompt=pipeline_result.get("actor_prompt", ""),
        critic_prompt=pipeline_result.get("critic_prompt", ""),
        test_data=pipeline_result.get("test_data"),
        quality_metrics=pipeline_result.get("quality_metrics"),
        ready_for_production=pipeline_result.get("ready_for_production"),
        iterations_completed=pipeline_result.get("iterations_completed"),
        pipeline_duration_seconds=pipeline_result.get("pipeline_duration_seconds"),
    )
    result = await pipeline_repository.save_pipeline_result(payload)
    return result.to_dict()


async def _evaluate_for_refinement(
    prompts: Dict,
    test_data: Dict,
    scenario_details: str,
    golden_example: Dict,
    golden_conversation: Dict,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """
    Simplified evaluation function for refinement iterations.

    Performs the same evaluation as the main pipeline but optimized for
    use during iterative refinement.
    """
    (
        actor_eval,
        critic_eval,
        char_eval,
        test_eval,
    ) = await asyncio.gather(
        evaluate_actor_prompt(prompts["actor_prompt"], scenario_details, golden_example, selected_preview),
        evaluate_critic_prompt(
            prompts["critic_prompt"],
            prompts["actor_prompt"],
            scenario_details,
            golden_example,
            selected_preview,
        ),
        evaluate_character_consistency(test_data["test_data"], prompts["actor_prompt"], scenario_details),
        evaluate_test_data_quality(
            test_data["test_data"],
            prompts["actor_prompt"],
            scenario_details,
            golden_conversation,
            selected_preview,
        ),
    )

    evaluation_results = {
        "evaluation_success": True,
        "actor_prompt_evaluation": actor_eval["evaluation"] if actor_eval["success"] else None,
        "critic_prompt_evaluation": critic_eval["evaluation"] if critic_eval["success"] else None,
        "character_consistency_evaluation": char_eval["evaluation"] if char_eval["success"] else None,
        "test_data_evaluation": test_eval["evaluation"] if test_eval["success"] else None,
        "critical_issues": [],
        "errors": [],
    }

    if char_eval["success"] and char_eval["evaluation"]["overall_character_score"] < 5.0:
        evaluation_results["critical_issues"].append("CRITICAL: Character consistency failure")

    evaluation_results["overall_quality_summary"] = generate_quality_summary(evaluation_results)
    evaluation_results["refinement_required"] = determine_refinement_need(evaluation_results)
    return evaluation_results


def _save_results(scenario_name: str, results: Dict) -> None:
    """
    Optional local result saving (debug only).

    Saves results to outputs/simulations/{scenario_name}_results.json.
    Errors during saving are logged but do not raise exceptions.
    """
    try:
        output_path = f"outputs/simulations/{scenario_name}_results.json"
        with open(output_path, "w", encoding="utf-8") as file_handle:
            json.dump(results, file_handle, indent=2, ensure_ascii=False)
        logger.info(f"Saved local results to {output_path}")
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.error(f"Failed to save results: {exc}")
