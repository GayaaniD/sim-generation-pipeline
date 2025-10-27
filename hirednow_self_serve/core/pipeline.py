"""
End-to-End Simulation Generation Pipeline
Takes a scenario as input and produces a complete, validated simulation as output.
"""

import asyncio
import json
import time
from datetime import datetime
from typing import Dict, Optional

from hirednow_self_serve.benchmarks.conversations import GOLDEN_CONV_EXAMPLE
from hirednow_self_serve.benchmarks.prompts import GOLDEN_PROMPT_EXAMPLES
from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.evaluators.quality import (
    determine_refinement_need,
    evaluate_actor_prompt,
    evaluate_character_consistency,
    evaluate_critic_prompt,
    evaluate_test_data_quality,
    generate_quality_summary,
)
from hirednow_self_serve.generators.content import generatePrompt, generateTestData
from hirednow_self_serve.refiners.iterative import execute_refinement_process

logger = get_logger(__name__)


class SimulationPipeline:
    """
    End-to-End Simulation Generation Pipeline

    Input: Business scenario description (with optional preview)
    Output: Complete, validated simulation with prompts and test data
    """

    def __init__(self, config: Dict = None):
        """
        Initialize the simulation pipeline.

        Parameters
        ----------
        config : Dict, optional
            Pipeline configuration options. Defaults include:
            - max_refinement_iterations: 3
            - save_results: False
        """
        self.config = config or {"max_refinement_iterations": 3, "save_results": False}
        self.prompt_example = GOLDEN_PROMPT_EXAMPLES[1]
        self.conversation_example = GOLDEN_CONV_EXAMPLE[1]
        self.golden_prompt = GOLDEN_PROMPT_EXAMPLES[0]
        self.golden_conversation = GOLDEN_CONV_EXAMPLE[0]

    async def create_simulation(self, scenario_details: str, selected_preview: Optional[Dict] = None) -> Dict:
        """
        Main pipeline method: Create complete simulation from scenario details.

        Executes the full 4-stage pipeline:
        1. Prompt Generation - Generate actor and critic prompts
        2. Test Data Generation - Create conversation pairs
        3. Evaluation - Assess quality metrics
        4. Refinement - Iteratively improve outputs

        Parameters
        ----------
        scenario_details : str
            The business scenario description to create a simulation from.
        selected_preview : Optional[Dict], default=None
            Optional preview data to guide simulation generation.

        Returns
        -------
        Dict
            Pipeline results containing:
            - scenario_name: Identifier for the simulation
            - pipeline_success: Whether the pipeline completed successfully
            - stage_1_prompts: Generated prompts
            - stage_2_test_data: Generated test data
            - stage_3_evaluation: Quality evaluation results
            - stage_4_refinement: Refinement iterations and results
            - final_simulation: Complete simulation package
            - errors: List of errors encountered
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

        try:
            total_start = time.perf_counter()

            # Stage 1: Prompt Generation (with optional preview)
            logger.info("Stage 1: Generating prompts...")
            stage1_start = time.perf_counter()
            prompt_result = await generatePrompt(scenario_details, self.prompt_example, selected_preview)
            stage1_time = time.perf_counter() - stage1_start

            if not prompt_result["success"]:
                raise RuntimeError(f"Prompt generation failed: {prompt_result['error']}")

            logger.info("Prompts generated successfully")

            # Stage 2: Test Data Generation (with optional preview)
            logger.info("Stage 2: Generating test data...")
            stage2_start = time.perf_counter()
            test_data_result = await generateTestData(
                scenario_details,
                prompt_result["actor_prompt"],
                self.conversation_example,
                selected_preview,
            )
            stage2_time = time.perf_counter() - stage2_start

            if not test_data_result["success"]:
                raise RuntimeError(f"Test data generation failed: {test_data_result['error']}")

            logger.info(f"Test data generated successfully ({test_data_result['num_pairs']} pairs)")

            # Stage 3: Evaluation
            logger.info("Stage 3: Evaluating generated content...")
            stage3_start = time.perf_counter()

            actor_eval = await evaluate_actor_prompt(
                prompt_result["actor_prompt"],
                scenario_details,
                self.golden_prompt,
                selected_preview,
            )

            critic_eval = await evaluate_critic_prompt(
                prompt_result["critic_prompt"],
                prompt_result["actor_prompt"],
                scenario_details,
                self.golden_prompt,
                selected_preview,
            )

            char_eval = await evaluate_character_consistency(
                test_data_result["conversation_pairs"],
                prompt_result["actor_prompt"],
                scenario_details,
            )

            test_eval = await evaluate_test_data_quality(
                test_data_result["conversation_pairs"],
                prompt_result["actor_prompt"],
                scenario_details,
                self.golden_conversation,
                selected_preview,
            )

            # Collect evaluation results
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

            # Detect critical issues
            if char_eval["evaluation"]["overall_character_score"] < 5.0:
                evaluation_results["critical_issues"].append("CRITICAL: Character consistency failure")
                logger.warning("WARNING: Critical character consistency failure detected!")

            # Generate quality summary
            evaluation_results["overall_quality_summary"] = generate_quality_summary(evaluation_results)
            evaluation_results["refinement_required"] = determine_refinement_need(evaluation_results)
            logger.info("Evaluation completed successfully")

            stage3_time = time.perf_counter() - stage3_start

            # Stage 4: Refinement
            logger.info("Stage 4: Refinement process...")
            stage4_start = time.perf_counter()

            # Prepare data for refinement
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
                self.golden_prompt,
                self.golden_conversation,
                evaluate_func=self._evaluate_for_refinement,
                max_iterations=self.config["max_refinement_iterations"],
                selected_preview=selected_preview,
            )

            stage4_time = time.perf_counter() - stage4_start
            logger.info(f"Refinement completed ({refinement_result['iterations_completed']} iterations)")

            # Create final simulation package
            final_simulation = {
                "simulation_id": scenario_name,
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

            # Save results if configured
            if self.config.get("save_results", False):
                await asyncio.to_thread(self._save_results, scenario_name, pipeline_results)

            logger.info(f"Pipeline completed successfully for {scenario_name}")

        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            pipeline_results["pipeline_success"] = False
            pipeline_results["errors"].append(str(e))

        total_time = time.perf_counter() - total_start
        logger.info(
            f"[Pipeline Timing] stage1={stage1_time:.2f}s | stage2={stage2_time:.2f}s | "
            f"evaluation={stage3_time:.2f}s | refinement={stage4_time:.2f}s | total={total_time:.2f}s"
        )
        return pipeline_results

    async def _evaluate_for_refinement(
        self,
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

        Parameters
        ----------
        prompts : Dict
            Dictionary containing actor_prompt and critic_prompt.
        test_data : Dict
            Dictionary containing test_data array and num_test_pairs.
        scenario_details : str
            The original scenario description.
        golden_example : Dict
            Golden prompt example for comparison.
        golden_conversation : Dict
            Golden conversation example for comparison.
        selected_preview : Optional[Dict], default=None
            Optional preview data used for generation.

        Returns
        -------
        Dict
            Evaluation results including:
            - evaluation_success: Whether evaluation completed
            - actor_prompt_evaluation: Actor prompt quality metrics
            - critic_prompt_evaluation: Critic prompt quality metrics
            - character_consistency_evaluation: Character consistency scores
            - test_data_evaluation: Test data quality metrics
            - critical_issues: List of critical problems
            - overall_quality_summary: Aggregated quality summary
            - refinement_required: Whether additional refinement is needed
        """
        # Direct evaluation calls (same as main pipeline)
        actor_eval = await evaluate_actor_prompt(prompts["actor_prompt"], scenario_details, golden_example, selected_preview)
        critic_eval = await evaluate_critic_prompt(
            prompts["critic_prompt"],
            prompts["actor_prompt"],
            scenario_details,
            golden_example,
            selected_preview,
        )
        char_eval = await evaluate_character_consistency(test_data["test_data"], prompts["actor_prompt"], scenario_details)
        test_eval = await evaluate_test_data_quality(
            test_data["test_data"],
            prompts["actor_prompt"],
            scenario_details,
            golden_conversation,
            selected_preview,
        )

        # Build evaluation results
        evaluation_results = {
            "evaluation_success": True,
            "actor_prompt_evaluation": actor_eval["evaluation"] if actor_eval["success"] else None,
            "critic_prompt_evaluation": critic_eval["evaluation"] if critic_eval["success"] else None,
            "character_consistency_evaluation": char_eval["evaluation"] if char_eval["success"] else None,
            "test_data_evaluation": test_eval["evaluation"] if test_eval["success"] else None,
            "critical_issues": [],
            "errors": [],
        }

        # Check for critical issues
        if char_eval["success"] and char_eval["evaluation"]["overall_character_score"] < 5.0:
            evaluation_results["critical_issues"].append("CRITICAL: Character consistency failure")

        # Generate summary
        evaluation_results["overall_quality_summary"] = generate_quality_summary(evaluation_results)
        evaluation_results["refinement_required"] = determine_refinement_need(evaluation_results)
        return evaluation_results

    def _save_results(self, scenario_name: str, results: Dict):
        """
        Optional local result saving (debug only).

        Parameters
        ----------
        scenario_name : str
            Name of the scenario for file naming.
        results : Dict
            Complete pipeline results to save.

        Notes
        -----
        Saves results to outputs/simulations/{scenario_name}_results.json.
        Errors during saving are logged but do not raise exceptions.
        """
        try:
            output_path = f"outputs/simulations/{scenario_name}_results.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved local results to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
