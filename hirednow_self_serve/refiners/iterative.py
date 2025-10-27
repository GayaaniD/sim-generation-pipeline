"""
Iterative refinement system for simulation prompts and test data.

Provides functions to extract refinement feedback from evaluations
and iteratively improve simulation components through multiple rounds
of refinement and re-evaluation.
"""

import json
import logging
from typing import Dict, List, Optional

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.utils.llm_client import create_chat_completion

logger = get_logger(__name__)


# REFINEMENT SYSTEM FOR SIMULATION PROMPTS AND TEST DATA
def extract_refinement_feedback(evaluation_results: Dict) -> Dict:
    """
    Extract structured feedback for each component needing refinement.

    Analyzes evaluation results to identify which components (actor prompt,
    critic prompt, test data) need refinement and extracts specific issues
    and improvement suggestions for each.

    Parameters
    ----------
    evaluation_results : Dict
        Complete evaluation results from quality assessment.

    Returns
    -------
    Dict
        Dictionary containing:
        - actor_prompt_needs_refinement: Boolean flag
        - critic_prompt_needs_refinement: Boolean flag
        - test_data_needs_refinement: Boolean flag
        - actor_feedback: Detailed feedback for actor prompt
        - critic_feedback: Detailed feedback for critic prompt
        - test_data_feedback: Detailed feedback for test data
    """
    refinement_feedback = {
        "actor_prompt_needs_refinement": False,
        "critic_prompt_needs_refinement": False,
        "test_data_needs_refinement": False,
        "actor_feedback": {},
        "critic_feedback": {},
        "test_data_feedback": {},
    }

    # Define quality thresholds
    REFINEMENT_THRESHOLD = 8.0
    CRITICAL_THRESHOLD = 5.0

    # Check Actor Prompt
    if evaluation_results.get("actor_prompt_evaluation"):
        actor_score = evaluation_results["actor_prompt_evaluation"]["overall_score"]
        if actor_score < REFINEMENT_THRESHOLD:
            refinement_feedback["actor_prompt_needs_refinement"] = True
            feedback = evaluation_results["actor_prompt_evaluation"]
            refinement_feedback["actor_feedback"] = {
                "current_score": actor_score,
                "target_score": REFINEMENT_THRESHOLD,
                "priority": "HIGH" if actor_score < CRITICAL_THRESHOLD else "MEDIUM",
                "all_issues": [],
                "improvement_suggestions": [],
            }
            # Collect all issues and suggestions from evaluation
            for dimension, details in feedback.items():
                if isinstance(details, dict) and "issues" in details:
                    refinement_feedback["actor_feedback"]["all_issues"].extend(details["issues"])
                    refinement_feedback["actor_feedback"]["improvement_suggestions"].extend(details.get("improvement_suggestions", []))

    # Check Critic Prompt
    if evaluation_results.get("critic_prompt_evaluation"):
        critic_score = evaluation_results["critic_prompt_evaluation"]["overall_score"]
        if critic_score < REFINEMENT_THRESHOLD:
            refinement_feedback["critic_prompt_needs_refinement"] = True
            feedback = evaluation_results["critic_prompt_evaluation"]
            refinement_feedback["critic_feedback"] = {
                "current_score": critic_score,
                "target_score": REFINEMENT_THRESHOLD,
                "priority": "HIGH" if critic_score < CRITICAL_THRESHOLD else "MEDIUM",
                "all_issues": [],
                "improvement_suggestions": [],
            }
            # Collect all issues and suggestions
            for dimension, details in feedback.items():
                if isinstance(details, dict) and "issues" in details:
                    refinement_feedback["critic_feedback"]["all_issues"].extend(details["issues"])
                    refinement_feedback["critic_feedback"]["improvement_suggestions"].extend(details.get("improvement_suggestions", []))

    # Check Test Data + Character Consistency
    test_data_score = evaluation_results.get("test_data_evaluation", {}).get("overall_test_data_score", 10)
    char_consistency_score = evaluation_results.get("character_consistency_evaluation", {}).get("overall_character_score", 10)

    if test_data_score < REFINEMENT_THRESHOLD or char_consistency_score < REFINEMENT_THRESHOLD:
        refinement_feedback["test_data_needs_refinement"] = True
        refinement_feedback["test_data_feedback"] = {
            "test_data_score": test_data_score,
            "character_consistency_score": char_consistency_score,
            "target_score": REFINEMENT_THRESHOLD,
            "priority": "CRITICAL" if char_consistency_score < CRITICAL_THRESHOLD else "HIGH",
            "all_issues": [],
            "improvement_suggestions": [],
            "critical_failures": evaluation_results.get("character_consistency_evaluation", {}).get("critical_failures", []),
        }

        # Collect test data issues
        test_eval = evaluation_results.get("test_data_evaluation", {})
        if isinstance(test_eval, dict):
            for dimension, details in test_eval.items():
                if isinstance(details, dict) and "issues" in details:
                    refinement_feedback["test_data_feedback"]["all_issues"].extend(details["issues"])
                    refinement_feedback["test_data_feedback"]["improvement_suggestions"].extend(details.get("improvement_suggestions", []))
    return refinement_feedback


## Refinement functions for Actor / Critic / Test Data ##


async def refine_actor_prompt(
    actor_prompt: str,
    scenario_details: str,
    feedback: Dict,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """
    Refine Actor Prompt based on evaluation feedback and preview requirements.

    Parameters
    ----------
    actor_prompt : str
        Current actor prompt to refine.
    scenario_details : str
        The scenario description for context.
    feedback : Dict
        Structured feedback from evaluation containing issues and suggestions.
    selected_preview : Optional[Dict], default=None
        Selected preview to ensure content alignment.

    Returns
    -------
    Dict
        Dictionary containing:
        - success: Whether refinement succeeded
        - refined_prompt: Improved actor prompt
        - error: Error message if refinement failed
    """

    try:
        # Build preview context if available
        preview_context = ""
        if selected_preview:
            preview_context = f"""
            SELECTED PREVIEW REQUIREMENTS (MUST MAINTAIN):
            Title: {selected_preview.get("title", "")}
            Description: {selected_preview.get("description", "")}
            Skills to Demonstrate: {", ".join(selected_preview.get("skills_tested", []))}

            CRITICAL: The refined prompt must prepare the character to demonstrate ALL these skills in the context of this specific scenario.
            """

        ACTOR_REFINEMENT_PROMPT = f"""
        You are an expert at refining AI simulation actor prompts based on evaluation feedback.

        CURRENT ACTOR PROMPT TO REFINE:
        {actor_prompt}

        SCENARIO DETAILS:
        {scenario_details}
        {preview_context}

        EVALUATION FEEDBACK (Score: {feedback["current_score"]}/10, Target: {feedback["target_score"]}/10):
        Priority: {feedback["priority"]}

        IDENTIFIED ISSUES:
        {chr(10).join(f"• {issue}" for issue in feedback["all_issues"])}

        IMPROVEMENT SUGGESTIONS:
        {feedback["improvement_suggestions"]}

        REFINEMENT TASK:
        Your job is to REFINE the existing actor prompt by:

        1. **Fix ALL identified issues** - Address each problem systematically
        2. **Implement ALL improvement suggestions** - Apply each recommendation
        3. **Maintain core character identity** - Don't change the fundamental character
        4. **Enhance detail and depth** - Add missing information where needed
        5. **Improve clarity and structure** - Make instructions more specific
        6. **Keep professional tone** - Maintain business-appropriate language
        {
            f'''
        7. **Ensure preview alignment** - Character must fit the preview scenario
        8. **Cover all preview skills** - Include guidance for demonstrating each skill:
        {chr(10).join(f"   • {skill}" for skill in selected_preview.get('skills_tested', []))}
        '''
            if selected_preview
            else ""
        }

        CRITICAL RULES:
        - Keep what works well in the current prompt
        - Only fix what the feedback identifies as problems
        - Add what the feedback suggests is missing
        - Don't remove important existing content
        - Maintain the character's core identity

        Return ONLY the refined actor prompt text, no commentary or formatting.
        """

        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert prompt refinement specialist. Fix identified issues while maintaining the core character and scenario alignment.",
                },
                {"role": "user", "content": ACTOR_REFINEMENT_PROMPT},
            ],
            temperature=0.3,
        )
        refined_prompt = response.choices[0].message.content.strip()
        logger.info("Actor prompt refined successfully.")
        return {"success": True, "refined_prompt": refined_prompt, "error": None}
    except Exception as e:
        logger.exception("Actor refinement failed.")
        return {"success": False, "refined_prompt": actor_prompt, "error": str(e)}


async def refine_critic_prompt(
    critic_prompt: str,
    actor_prompt: str,
    scenario_details: str,
    feedback: Dict,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """Refine Critic Prompt based on feedback"""

    try:
        preview_context = ""
        if selected_preview:
            preview_context = f"""
            SELECTED PREVIEW SKILLS (MUST EVALUATE):
            {", ".join(selected_preview.get("skills_tested", []))}

            CRITICAL: The refined critic must include evaluation criteria for ALL these skills.
            """

        CRITIC_REFINEMENT_PROMPT = f"""
        You are an expert at refining AI simulation critic prompts based on evaluation feedback.

        CURRENT CRITIC PROMPT TO REFINE:
        {critic_prompt}

        CORRESPONDING ACTOR PROMPT (for context):
        {actor_prompt}

        SCENARIO DETAILS:
        {scenario_details}
        {preview_context}

        EVALUATION FEEDBACK (Score: {feedback["current_score"]}/10, Target: {feedback["target_score"]}/10):
        Priority: {feedback["priority"]}

        IDENTIFIED ISSUES:
        {chr(10).join(f"• {issue}" for issue in feedback["all_issues"])}

        IMPROVEMENT SUGGESTIONS:
        {chr(10).join(f"• {suggestion}" for suggestion in feedback["improvement_suggestions"])}

        REFINEMENT TASK:
        Refine the critic prompt by:

        1. **Fix ALL identified issues** - Address each evaluation problem
        2. **Implement ALL improvement suggestions** - Apply recommendations
        3. **Add missing evaluation criteria** - Include what's lacking
        4. **Improve assessment clarity** - Make evaluation guidelines specific
        5. **Maintain alignment with actor** - Evaluate what actor is supposed to do
        {
            f'''
        6. **Add evaluation criteria for preview skills** - Must assess:
        {chr(10).join(f"   • {skill}" for skill in selected_preview.get('skills_tested', []))}
        '''
            if selected_preview
            else ""
        }

        Return ONLY the refined critic prompt text, no commentary.
        """

        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert prompt refinement specialist. Fix evaluation framework issues while ensuring comprehensive skill assessment.",
                },
                {"role": "user", "content": CRITIC_REFINEMENT_PROMPT},
            ],
            temperature=0.3,
        )
        refined_prompt = response.choices[0].message.content.strip()
        logger.info("Critic prompt refined successfully.")
        return {"success": True, "refined_prompt": refined_prompt, "error": None}
    except Exception as e:
        logger.exception("Critic refinement failed.")
        return {"success": False, "refined_prompt": critic_prompt, "error": str(e)}


async def refine_test_data(
    test_data: List[Dict],
    actor_prompt: str,
    scenario_details: str,
    feedback: Dict,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """Refine Test Data based on feedback"""

    try:
        preview_context = ""
        if selected_preview:
            preview_context = f"""
            SELECTED PREVIEW SKILLS (MUST TEST):
            {", ".join(selected_preview.get("skills_tested", []))}

            CRITICAL: Conversations must create situations that REQUIRE demonstrating these skills.
            """

        TEST_DATA_REFINEMENT_PROMPT = f"""
        You are an expert at refining AI simulation test conversations based on evaluation feedback.

        CURRENT TEST CONVERSATION TO REFINE:
        {test_data}

        ACTOR PROMPT (character context):
        {actor_prompt}

        SCENARIO DETAILS:
        {scenario_details}
        {preview_context}

        EVALUATION FEEDBACK:
        Test Data Score: {feedback["test_data_score"]}/10
        Character Consistency Score: {feedback["character_consistency_score"]}/10
        Target Score: {feedback["target_score"]}/10
        Priority: {feedback["priority"]}

        CRITICAL CHARACTER FAILURES:
        {
            chr(10).join(
                f"• Turn {f.get('turn_number', '?')}: {f.get('issue_description', 'issue')}" for f in feedback.get("critical_failures", [])
            )
        }

        IDENTIFIED ISSUES:
        {chr(10).join(f"• {issue}" for issue in feedback["all_issues"])}

        IMPROVEMENT SUGGESTIONS:
        {chr(10).join(f"• {suggestion}" for suggestion in feedback["improvement_suggestions"])}

        REFINEMENT TASK:
        Refine the test conversations by:

        1. **Fix ALL character consistency failures** - AI must speak AS the character
        2. **Address ALL identified issues** - Fix each problem systematically
        3. **Implement ALL improvement suggestions** - Apply recommendations
        4. **Maintain  10 or more than 10 conversation pairs**
        5. **Improve dialogue realism** - Make conversations natural and professional
        6. **Ensure proper role assignment** - User = other party, AI = actor character
        {
            f'''
        7. **Test ALL preview skills** - Create situations requiring:
        {chr(10).join(f"   • {skill}" for skill in selected_preview.get('skills_tested', []))}
        '''
            if selected_preview
            else ""
        }

        CRITICAL: AI character must consistently speak FROM the actor's perspective, not as the other party.

        Return ONLY the JSON array of 10 conversation pairs, no commentary:
        [
        {{"User": "...", "AI": "..."}},
        ...
        ]
        """

        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert conversation refinement specialist. Fix issues while maintaining character consistency and skill testing. Always return valid JSON only with ASCII punctuation.",
                },
                {"role": "user", "content": TEST_DATA_REFINEMENT_PROMPT},
            ],
            temperature=0.4,
        )
        refined_conversation_text = response.choices[0].message.content.strip()

        # Clean JSON
        if refined_conversation_text.startswith("```json"):
            refined_conversation_text = refined_conversation_text[7:]
        if refined_conversation_text.startswith("```"):
            refined_conversation_text = refined_conversation_text[3:]
        if refined_conversation_text.endswith("```"):
            refined_conversation_text = refined_conversation_text[:-3]

        refined_conversation = json.loads(refined_conversation_text.strip())
        logger.info("Test data refined successfully.")
        return {
            "success": True,
            "refined_conversation": refined_conversation,
            "error": None,
        }
    except Exception as e:
        logger.exception("Test data refinement failed.")
        return {"success": False, "refined_conversation": test_data, "error": str(e)}


async def execute_refinement_process(
    prompts: Dict,
    test_data: Dict,
    evaluation_results: Dict,
    scenario_details: str,
    golden_example: Dict,
    golden_conversation: Dict,
    evaluate_func,
    max_iterations: int = 3,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """Execute iterative refinement process based on evaluation results"""

    logger.info("Stage 4: Refinement process started.")
    refinement_results = {
        "refinement_executed": False,
        "iterations_completed": 0,
        "final_prompts": prompts.copy(),
        "final_test_data": test_data.copy(),
        "final_evaluation": evaluation_results.copy(),
        "refinement_history": [],
        "errors": [],
    }

    current_prompts = prompts.copy()
    current_test_data = test_data.copy()
    current_evaluation = evaluation_results.copy()

    for iteration in range(max_iterations):
        logger.info(f"--- Refinement Iteration {iteration + 1}/{max_iterations} ---")
        feedback = extract_refinement_feedback(current_evaluation)  # Extract refinement feedback

        if not any(
            [
                feedback["actor_prompt_needs_refinement"],
                feedback["critic_prompt_needs_refinement"],
                feedback["test_data_needs_refinement"],
            ]
        ):
            logger.info("All components meet quality thresholds; refinement complete.")
            break

        iteration_log = {
            "iteration": iteration + 1,
            "components_refined": [],
            "improvements": {},
        }
        refinement_results["refinement_executed"] = True

        # Refine Actor Prompt if needed
        if feedback["actor_prompt_needs_refinement"]:
            logger.info(f"Refining Actor Prompt (Score: {feedback['actor_feedback']['current_score']}/10)")
            actor_refinement = await refine_actor_prompt(
                current_prompts["actor_prompt"],
                scenario_details,
                feedback["actor_feedback"],
                selected_preview,
            )
            if actor_refinement["success"]:
                current_prompts["actor_prompt"] = actor_refinement["refined_prompt"]
                iteration_log["components_refined"].append("actor_prompt")
                logger.info("Actor prompt refined successfully")
            else:
                refinement_results["errors"].append(f"Actor refinement failed: {actor_refinement['error']}")
                logging.info(f"Actor refinement error: {actor_refinement['error']}")

        # Refine Critic Prompt if needed
        if feedback["critic_prompt_needs_refinement"]:
            logger.info(f"Refining Critic Prompt (Score: {feedback['critic_feedback']['current_score']}/10)")
            critic_refinement = await refine_critic_prompt(
                current_prompts["critic_prompt"],
                current_prompts["actor_prompt"],
                scenario_details,
                feedback["critic_feedback"],
                selected_preview,
            )
            if critic_refinement["success"]:
                current_prompts["critic_prompt"] = critic_refinement["refined_prompt"]
                iteration_log["components_refined"].append("critic_prompt")
                logger.info("Critic prompt refined successfully")
            else:
                refinement_results["errors"].append(f"Critic refinement failed: {critic_refinement['error']}")
                logging.info(f"Critic refinement error: {critic_refinement['error']}")

        # Refine Test Data if needed
        if feedback["test_data_needs_refinement"]:
            logger.info(
                f"Refining Test Data (Character: {feedback['test_data_feedback']['character_consistency_score']}/10, "
                f"Data: {feedback['test_data_feedback']['test_data_score']}/10)"
            )
            test_data_refinement = await refine_test_data(
                current_test_data["test_data"],
                current_prompts["actor_prompt"],
                scenario_details,
                feedback["test_data_feedback"],
                selected_preview,
            )
            if test_data_refinement["success"]:
                current_test_data["test_data"] = test_data_refinement["refined_conversation"]
                current_test_data["num_test_pairs"] = len(test_data_refinement["refined_conversation"])
                iteration_log["components_refined"].append("test_data")
                logging.info("Test data refined successfully")
            else:
                refinement_results["errors"].append(f"Test data refinement failed: {test_data_refinement['error']}")
                logging.info(f"Test data refinement error: {test_data_refinement['error']}")

        # Re-evaluate after refinement
        logger.info("Re-evaluating after refinement...")
        current_evaluation = await evaluate_func(
            current_prompts,
            current_test_data,
            scenario_details,
            golden_example,
            golden_conversation,
            selected_preview,
        )
        logger.info(f"New Evaluation Results: {current_evaluation.get('overall_quality_summary', {})}")

        if current_evaluation["evaluation_success"]:
            new_summary = current_evaluation["overall_quality_summary"]
            iteration_log["improvements"] = {
                "actor_score": new_summary.get("actor_prompt_score", 0),
                "critic_score": new_summary.get("critic_prompt_score", 0),
                "character_consistency": new_summary.get("character_consistency_score", 0),
                "test_data_score": new_summary.get("test_data_score", 0),
                "sim_design_quality": new_summary["sim_design_quality"]["score"],
                "sim_validation_quality": new_summary["sim_validation_quality"]["score"],
            }
            logger.info(
                f"New Scores — Design: {new_summary['sim_design_quality']['score']}/10, "
                f"Validation: {new_summary['sim_validation_quality']['score']}/10"
            )

        refinement_results["refinement_history"].append(iteration_log)
        refinement_results["iterations_completed"] = iteration + 1

    # Set final results
    refinement_results["final_prompts"] = current_prompts
    refinement_results["final_test_data"] = current_test_data
    refinement_results["final_evaluation"] = current_evaluation

    final_summary = current_evaluation.get("overall_quality_summary", {})

    # Final status check
    if refinement_results["iterations_completed"] >= max_iterations and not (
        final_summary.get("sim_design_quality", {}).get("ready_for_use", False)
        and final_summary.get("sim_validation_quality", {}).get("ready_for_use", False)
    ):
        logger.warning(f"Maximum iterations ({max_iterations}) reached but quality thresholds not fully met.")
    else:
        logger.info(f"Refinement successful after {refinement_results['iterations_completed']} iteration(s).")

    return refinement_results
