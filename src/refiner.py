import logging
import json
from openai import OpenAI
from dotenv import load_dotenv
from typing import Dict, List

load_dotenv()
client = OpenAI()

logger = logging.getLogger(__name__)

# REFINEMENT SYSTEM FOR SIMULATION PROMPTS AND TEST DATA
def extract_refinement_feedback(evaluation_results: Dict) -> Dict:
    """ Extract structured feedback for each component needing refinement """
    refinement_feedback = {
        "actor_prompt_needs_refinement": False,
        "critic_prompt_needs_refinement": False,
        "test_data_needs_refinement": False,
        "actor_feedback": {},
        "critic_feedback": {},
        "test_data_feedback": {}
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
                "improvement_suggestions": []
            }
            # Collect all issues and suggestions from evaluation
            for dimension, details in feedback.items():
                if isinstance(details, dict) and "issues" in details:
                    refinement_feedback["actor_feedback"]["all_issues"].extend(details["issues"])
                    refinement_feedback["actor_feedback"]["improvement_suggestions"].extend(
                        details.get("improvement_suggestions", [])
                    )
    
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
                "improvement_suggestions": []
            }
            # Collect all issues and suggestions
            for dimension, details in feedback.items():
                if isinstance(details, dict) and "issues" in details:
                    refinement_feedback["critic_feedback"]["all_issues"].extend(details["issues"])
                    refinement_feedback["critic_feedback"]["improvement_suggestions"].extend(
                        details.get("improvement_suggestions", [])
                    )
    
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
            "critical_failures": evaluation_results.get("character_consistency_evaluation", {}).get("critical_failures", [])
        }
        
        # Collect test data issues
        test_eval = evaluation_results.get("test_data_evaluation", {})
        if isinstance(test_eval, dict):
            for dimension, details in test_eval.items():
                if isinstance(details, dict) and "issues" in details:
                    refinement_feedback["test_data_feedback"]["all_issues"].extend(details["issues"])
                    refinement_feedback["test_data_feedback"]["improvement_suggestions"].extend(
                        details.get("improvement_suggestions", [])
                    )
    return refinement_feedback

## Refinement functions for Actor / Critic / Test Data ##

def refine_actor_prompt(actor_prompt: str, scenario_details: str, feedback: Dict, golden_example: Dict) -> Dict:
    """ Refine Actor Prompt based on evaluation feedback """

    try:
        ACTOR_REFINEMENT_PROMPT = f"""
        You are an expert at refining AI simulation actor prompts based on evaluation feedback.
        
        CURRENT ACTOR PROMPT TO REFINE:
        {actor_prompt}
        
        SCENARIO DETAILS:
        {scenario_details}
        
        GOLDEN EXAMPLE FOR REFERENCE:
        SCENARIO: {golden_example.get('scenario', 'N/A')}
        ACTOR PROMPT: {golden_example.get('actor_prompt', 'N/A')}
        
        EVALUATION FEEDBACK:
        Current Score: {feedback['current_score']}/10 (Target: {feedback['target_score']}/10)
        Priority: {feedback['priority']}
        
        IDENTIFIED ISSUES:
        {feedback['all_issues']}
        
        IMPROVEMENT SUGGESTIONS:
        {feedback['improvement_suggestions']}
        
        REFINEMENT INSTRUCTIONS:
        1. Address ALL identified issues systematically
        2. Implement ALL improvement suggestions where applicable
        3. Enhance character definition completeness and depth
        4. Improve scenario integration and coverage
        5. Clarify instructions and behavioral guidelines
        6. Match or exceed golden example quality standards
        7. Ensure adequate length and descriptiveness
        8. Maintain professional tone and clarity
        
        CRITICAL: Generate a refined actor prompt that addresses all feedback while maintaining the core character identity and scenario context.
        
        Return ONLY the refined actor prompt text, no additional commentary or formatting.
        """

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert prompt refinement specialist. Generate improved actor prompts that address all evaluation feedback while maintaining quality and clarity."},
                {"role": "user", "content": ACTOR_REFINEMENT_PROMPT}
            ],
            temperature=0.3
        )
        refined_prompt = response.choices[0].message.content.strip()
        logger.info("Actor prompt refined successfully.")
        return {
            "success": True,
            "refined_prompt": refined_prompt,
            "error": None
        }
    except Exception as e:
        logger.exception("Actor refinement failed.")
        return {
            "success": False,
            "refined_prompt": actor_prompt, 
            "error": str(e)
        }

def refine_critic_prompt(critic_prompt: str, actor_prompt: str, scenario_details: str, feedback: Dict, golden_example: Dict) -> Dict:
    """ Refine Critic Prompt based on evaluation feedback """
    
    try:
        CRITIC_REFINEMENT_PROMPT = f"""
        You are an expert at refining AI simulation critic prompts based on evaluation feedback.
        
        CURRENT CRITIC PROMPT TO REFINE:
        {critic_prompt}
        
        CORRESPONDING ACTOR PROMPT:
        {actor_prompt}
        
        SCENARIO DETAILS:
        {scenario_details}
        
        GOLDEN EXAMPLE FOR REFERENCE:
        SCENARIO: {golden_example.get('scenario', 'N/A')}
        CRITIC PROMPT: {golden_example.get('critic_prompt', 'N/A')}
        
        EVALUATION FEEDBACK:
        Current Score: {feedback['current_score']}/10 (Target: {feedback['target_score']}/10)
        Priority: {feedback['priority']}
        
        IDENTIFIED ISSUES:
        {feedback['all_issues']}
        
        IMPROVEMENT SUGGESTIONS:
        {feedback['improvement_suggestions']}
        
        REFINEMENT INSTRUCTIONS:
        1. Address ALL identified issues systematically
        2. Implement ALL improvement suggestions where applicable
        3. Enhance evaluation framework completeness
        4. Improve role understanding and scenario context coverage
        5. Strengthen refinement guidance quality
        6. Add specific evaluation criteria and examples
        7. Ensure comprehensive assessment methodology
        8. Match or exceed golden example standards
        
        CRITICAL: Generate a refined critic prompt that addresses all feedback while maintaining alignment with the actor prompt and scenario context.
        
        Return ONLY the refined critic prompt text, no additional commentary or formatting.
        """

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert prompt refinement specialist. Generate improved critic prompts that address all evaluation feedback while maintaining assessment quality."},
                {"role": "user", "content": CRITIC_REFINEMENT_PROMPT}
            ],
            temperature=0.3
        )
        refined_prompt = response.choices[0].message.content.strip()
        logger.info("Critic prompt refined successfully.")
        return {
            "success": True,
            "refined_prompt": refined_prompt,
            "error": None
        }  
    except Exception as e:
        logger.exception("Critic refinement failed.")
        return {
            "success": False,
            "refined_prompt": critic_prompt,
            "error": str(e)
        }

def refine_test_data(test_data: List[Dict], actor_prompt: str, scenario_details: str, feedback: Dict, golden_conversation: Dict) -> Dict:
    """ Refine Test Data based on evaluation feedback """
    
    try:
        TEST_DATA_REFINEMENT_PROMPT = f"""
        You are an expert at refining AI simulation test conversations based on evaluation feedback.
        
        CURRENT TEST CONVERSATION TO REFINE:
        {test_data}
        
        ACTOR PROMPT FOR CONTEXT:
        {actor_prompt}
        
        SCENARIO DETAILS:
        {scenario_details}
        
        GOLDEN CONVERSATION EXAMPLE FOR REFERENCE:
        SCENARIO: {golden_conversation.get('scenario', 'N/A')}
        CONVERSATION: {golden_conversation.get('conversation', [])}
        
        EVALUATION FEEDBACK:
        Test Data Score: {feedback['test_data_score']}/10
        Character Consistency Score: {feedback['character_consistency_score']}/10
        Target Score: {feedback['target_score']}/10
        Priority: {feedback['priority']}
        
        IDENTIFIED ISSUES:
        {feedback['all_issues']}
        
        IMPROVEMENT SUGGESTIONS:
        {feedback['improvement_suggestions']}
        
        CRITICAL CHARACTER CONSISTENCY FAILURES:
        {feedback['critical_failures']}
        
        REFINEMENT INSTRUCTIONS:
        1. FIX ALL critical character consistency failures
        2. Ensure AI messages are from the actor character's perspective throughout
        3. Address ALL identified issues systematically
        4. Implement ALL improvement suggestions where applicable
        5. Improve role assignment accuracy and perspective maintenance
        6. Enhance conversation structure and flow
        7. Strengthen content quality and scenario coverage
        8. Ensure exactly 10 conversation pairs (20 turns)
        9. Maintain professional dialogue and business context
        10. Match or exceed golden example quality standards
        
        CRITICAL: The AI character must consistently speak AS the character defined in the actor prompt, not as the other party.
        
        Return the refined conversation as a JSON array of exactly 10 conversation pairs in this format:
        [
        {{"User": "message from other party", "AI": "response from actor character"}},
        {{"User": "message from other party", "AI": "response from actor character"}},
        ...
        ]
        
        Return ONLY the JSON array, no additional commentary or formatting.
        """
    
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert conversation refinement specialist. Generate improved test conversations that address all evaluation feedback while maintaining character consistency and professional quality. Always respond with valid JSON only. Use standard ASCII punctuation: straight quotes (\") and regular apostrophes (') only. Do not use curly quotes, em dashes, or other Unicode characters."},
                {"role": "user", "content": TEST_DATA_REFINEMENT_PROMPT}
            ],
            temperature=0.4
        )
        refined_conversation_text = response.choices[0].message.content.strip()
        # Clean and parse JSON
        if refined_conversation_text.startswith('```json'):
            refined_conversation_text = refined_conversation_text[7:]
        if refined_conversation_text.startswith('```'):
            refined_conversation_text = refined_conversation_text[3:]
        if refined_conversation_text.endswith('```'):
            refined_conversation_text = refined_conversation_text[:-3]
        
        refined_conversation = json.loads(refined_conversation_text.strip())
        logger.info("Test data refined successfully.")
        return {
            "success": True,
            "refined_conversation": refined_conversation,
            "error": None
        }
    except Exception as e:
        logger.exception("Test data refinement failed.")
        return {
            "success": False,
            "refined_conversation": test_data, 
            "error": str(e)
        }

def execute_refinement_process(prompts: Dict, test_data: Dict, evaluation_results: Dict, scenario_details: str, golden_example: Dict, golden_conversation: Dict, evaluate_func, max_iterations: int = 3) -> Dict:
    """ Execute iterative refinement process based on evaluation results """
    
    logger.info("Stage 4: Refinement process started.")
    refinement_results = {
        "refinement_executed": False,
        "iterations_completed": 0,
        "final_prompts": prompts.copy(),
        "final_test_data": test_data.copy(),
        "final_evaluation": evaluation_results.copy(),
        "refinement_history": [],
        "errors": []
    }
    
    current_prompts = prompts.copy()
    current_test_data = test_data.copy()
    current_evaluation = evaluation_results.copy()
    
    for iteration in range(max_iterations):
        logger.info(f"--- Refinement Iteration {iteration + 1}/{max_iterations} ---")
        feedback = extract_refinement_feedback(current_evaluation) # Extract refinement feedback
        
        if not any([feedback["actor_prompt_needs_refinement"],
                    feedback["critic_prompt_needs_refinement"],
                    feedback["test_data_needs_refinement"]]):
            logger.info("All components meet quality thresholds; refinement complete.")
            break
    
        iteration_log = {"iteration": iteration + 1,"components_refined": [],"improvements": {}}
        refinement_results["refinement_executed"] = True
        
        # Refine Actor Prompt if needed
        if feedback["actor_prompt_needs_refinement"]:
            logger.info(f"Refining Actor Prompt (Score: {feedback['actor_feedback']['current_score']}/10)")
            actor_refinement = refine_actor_prompt(
                current_prompts["actor_prompt"],
                scenario_details,
                feedback["actor_feedback"],
                golden_example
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
            critic_refinement = refine_critic_prompt(
                current_prompts["critic_prompt"],
                current_prompts["actor_prompt"], 
                scenario_details,
                feedback["critic_feedback"],
                golden_example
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
            test_data_refinement = refine_test_data(
                current_test_data["test_data"],
                current_prompts["actor_prompt"],  
                scenario_details,
                feedback["test_data_feedback"],
                golden_conversation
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
        current_evaluation = evaluate_func(
            current_prompts,
            current_test_data,
            scenario_details,
            golden_example,
            golden_conversation
        )
        
        if current_evaluation["evaluation_success"]:
            new_summary = current_evaluation["overall_quality_summary"]
            iteration_log["improvements"] = {
                "actor_score": new_summary.get("actor_prompt_score", 0),
                "critic_score": new_summary.get("critic_prompt_score", 0),
                "character_consistency": new_summary.get("character_consistency_score", 0),
                "test_data_score": new_summary.get("test_data_score", 0),
                "sim_design_quality": new_summary["sim_design_quality"]["score"],
                "sim_validation_quality": new_summary["sim_validation_quality"]["score"]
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
        final_summary.get("sim_design_quality", {}).get("ready_for_use", False) and
        final_summary.get("sim_validation_quality", {}).get("ready_for_use", False)
    ):
        logger.warning(f"Maximum iterations ({max_iterations}) reached but quality thresholds not fully met.")
    else:
        logger.info(f"Refinement successful after {refinement_results['iterations_completed']} iteration(s).")

    return refinement_results
