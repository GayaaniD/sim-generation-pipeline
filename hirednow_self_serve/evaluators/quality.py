"""
Quality evaluation module for simulation prompts and test data.

Provides functions to evaluate actor prompts, critic prompts,
character consistency, and test data quality using LLM-based evaluation.
"""

import json
from typing import Dict, List, Optional

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.utils.helpers import extract_character_info
from hirednow_self_serve.utils.llm_client import create_chat_completion

logger = get_logger(__name__)


async def evaluate_actor_prompt(
    actor_prompt: str,
    scenario_details: str,
    golden_example: Dict,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """
    Evaluate Actor Prompt Quality using golden examples and preview alignment.

    Assesses both structural quality (comparing to golden examples) and
    content relevance (matching to selected preview requirements).

    Parameters
    ----------
    actor_prompt : str
        The actor prompt to evaluate.
    scenario_details : str
        The scenario description for context.
    golden_example : Dict
        Golden example containing reference scenario and prompts.
    selected_preview : Optional[Dict], default=None
        Selected preview for content relevance checking.

    Returns
    -------
    Dict
        Dictionary containing:
        - success: Whether evaluation completed successfully
        - evaluation: Quality scores and feedback for various dimensions
        - error: Error message if evaluation failed
    """

    golden_pattern = ""
    if golden_example:
        golden_pattern = f"""
        GOLDEN EXAMPLE FOR REFERENCE (Structure/Quality Benchmark):
        SCENARIO: {golden_example.get("scenario", "N/A")}
        ACTOR PROMPT: {golden_example.get("actor_prompt", "N/A")}
        QUALITY CHARACTERISTICS: Notice the level of detail, character depth, specific instructions, and professional context.
        """

    # NEW: Preview-specific evaluation criteria
    preview_criteria = ""
    if selected_preview:
        preview_criteria = f"""
        SELECTED PREVIEW REQUIREMENTS (Content Relevance Check):
        Title: {selected_preview.get("title", "")}
        Description: {selected_preview.get("description", "")}
        Skills to Test: {", ".join(selected_preview.get("skills_tested", []))}
        
        CRITICAL: The actor prompt MUST explicitly address this specific scenario and prepare the character to demonstrate EACH of the skills listed above.
        """

    ACTOR_EVALUATION_PROMPT = f"""
    You are an expert evaluator for AI simulation prompts. Evaluate this actor prompt on TWO levels:
    
    LEVEL 1: STRUCTURE & QUALITY (compare to golden example)
    LEVEL 2: CONTENT RELEVANCE (match to selected preview requirements)
    
    SCENARIO: {scenario_details}
    ACTOR PROMPT TO EVALUATE: {actor_prompt}
    {golden_pattern}
    {preview_criteria}
    
    LEVEL 1: STRUCTURE & QUALITY EVALUATION (vs Golden Example)
    
    Compare the actor prompt to the golden example and evaluate (score 1-10 for each):
    
    1. CHARACTER DEFINITION COMPLETENESS (1-10)
    - Compare character detail level to golden examples
    - Is character identity clearly specified like in golden examples?
    - Are professional background and experience adequately detailed?
    
    2. INSTRUCTION CLARITY (1-10)
    - Compare instruction quality to golden examples
    - Are behavioral instructions clear and specific?
    - Are conversation objectives well-defined?
    
    LEVEL 2: PREVIEW RELEVANCE EVALUATION (NEW - CRITICAL)
    
    {
        f'''
    5. PREVIEW SCENARIO ALIGNMENT (1-10) - CRITICAL
    - Does the actor prompt create a character that fits the preview's specific scenario?
    - Is the situation described in the preview addressed in the character definition?
    - Does the character have the background/context needed for the preview scenario?
    
    6. SKILLS COVERAGE (1-10) - CRITICAL
    - Does the actor prompt explicitly prepare the character to demonstrate EACH skill listed in the preview?
    - For each skill in the preview, is there specific guidance on how to demonstrate it?
    - Are the skills integrated naturally into the character's behavioral instructions?
    
    Skills to check:
    {chr(10).join(f"   • {skill}" for skill in selected_preview.get('skills_tested', []))}
    
    For EACH skill above, verify:
    - Is it mentioned or addressed in the actor prompt?
    - Are there specific instructions on HOW to demonstrate this skill?
    - Is it integrated into the character's behavior guidelines?
    '''
        if selected_preview
        else "5-6. PREVIEW ALIGNMENT: N/A (no preview provided)"
    }
    
    Return your evaluation as JSON:
    {{
        "overall_score": 0.0,
        "character_definition_completeness": {{
            "score": 0.0,
            "issues": ["list of specific issues"],
            "strengths": ["list of strengths"],
            "improvement_suggestions": ["specific actions"],
            "golden_example_comparison": "how it compares"
        }},
        "instruction_clarity": {{
            "score": 0.0,
            "issues": [],
            "strengths": [],
            "improvement_suggestions": [],
            "golden_example_comparison": ""
        }},
        {
        f'''
        "preview_scenario_alignment": {{
            "score": 0.0,
            "issues": ["list of specific issues"],
            "strengths": ["Well-aligned aspects"],
            "improvement_suggestions": ["How to better align with preview scenario"],
            "preview_match_analysis": "Detailed analysis of how well the prompt matches the preview"
        }},
        "skills_coverage": {{
            "score": 0.0,
            "skills_addressed": {{
                {chr(10).join(f'"{skill}": {{"addressed": false, "how": "not mentioned", "quality": "missing"}}' for skill in selected_preview.get('skills_tested', []))}
            }},
            "missing_skills": ["skills not covered"],
            "well_covered_skills": ["skills well covered"],
            "improvement_suggestions": ["How to add missing skills"],
            "overall_coverage_percentage": 0.0
        }},
        '''
        if selected_preview
        else ""
    }
        "overall_assessment": "Detailed assessment covering both structure quality AND preview relevance"
    }}
    CRITICAL: Scores must be 1-10 scale, NOT percentage!
    """
    try:
        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert AI simulation prompt evaluator. Evaluate on TWO levels: (1) structure/quality vs golden examples, (2) content relevance vs selected preview requirements. BOTH are critical.",
                },
                {"role": "user", "content": ACTOR_EVALUATION_PROMPT},
            ],
            temperature=0.2,
        )

        evaluation_text = response.choices[0].message.content.strip()
        if evaluation_text.startswith("```json"):
            evaluation_text = evaluation_text[7:]
        if evaluation_text.startswith("```"):
            evaluation_text = evaluation_text[3:]
        if evaluation_text.endswith("```"):
            evaluation_text = evaluation_text[:-3]

        evaluation_result = json.loads(evaluation_text.strip())
        logger.info("Actor prompt evaluated successfully (with preview awareness).")
        return {"success": True, "evaluation": evaluation_result, "error": None}
    except Exception as e:
        logger.exception("Actor prompt evaluation failed.")
        return {"success": False, "evaluation": None, "error": str(e)}


async def evaluate_critic_prompt(
    critic_prompt: str,
    actor_prompt: str,
    scenario_details: str,
    golden_example: Dict = None,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """
    Evaluate Critic Prompt Quality using:
    1. Golden Examples as quality/structure benchmarks
    2. Selected Preview for skills evaluation verification (if provided)
    """

    golden_pattern = ""
    if golden_example:
        golden_pattern = f"""
        GOLDEN EXAMPLE FOR REFERENCE (Structure/Quality Benchmark):
        SCENARIO: {golden_example.get("scenario", "N/A")}
        CRITIC PROMPT: {golden_example.get("critic_prompt", "N/A")}
        QUALITY CHARACTERISTICS: Notice the evaluation criteria depth, refinement guidance quality, and professional assessment standards.
        """

    # Preview-specific evaluation criteria
    preview_criteria = ""
    if selected_preview:
        preview_criteria = f"""
        SELECTED PREVIEW REQUIREMENTS (Skills Evaluation Check):
        Scenario: {selected_preview.get("title", "")}
        Description: {selected_preview.get("description", "")}
        Skills to Evaluate: {", ".join(selected_preview.get("skills_tested", []))}
        
        CRITICAL: The critic prompt MUST include evaluation criteria for EACH skill listed above. The critic should assess how well the actor demonstrates these specific skills.
        """

    CRITIC_EVALUATION_PROMPT = f"""
    You are an expert evaluator for AI simulation critic prompts. Evaluate this critic prompt on TWO levels:
    
    LEVEL 1: STRUCTURE & QUALITY (compare to golden example)
    LEVEL 2: SKILLS EVALUATION COVERAGE (match to selected preview requirements)
    
    SCENARIO: {scenario_details}
    ACTOR PROMPT: {actor_prompt}
    CRITIC PROMPT TO EVALUATE: {critic_prompt}
    {golden_pattern}
    {preview_criteria}
    
    LEVEL 1: STRUCTURE & QUALITY EVALUATION (vs Golden Example)
    
    Compare the critic prompt to the golden example and evaluate (score 1-10 for each):
    
    1. EVALUATION FRAMEWORK COMPLETENESS (1-10)
    - Compare evaluation criteria depth to golden examples
    - Are evaluation criteria comprehensive and specific like in golden examples?
    - Are quality standards clearly defined?
    - Is the assessment methodology well-structured?
    
    2. ROLE UNDERSTANDING (1-10)
    - Compare role comprehension to golden examples
    - Does the critic correctly understand the actor character?
    - Is scenario context properly comprehended?
    - Is the evaluation perspective appropriate?
    
    3. REFINEMENT GUIDANCE QUALITY (1-10)
    - Compare improvement instruction quality to golden examples
    - Are improvement instructions clear and actionable?
    - Are refinement methodologies specific?
    - Are examples of good vs poor responses provided?
    
    4. DESCRIPTIVENESS LEVEL (1-10)
    - Compare detail level to golden examples
    - Is there adequate detail for effective evaluation?
    - Are evaluation standards sufficiently comprehensive?
    
    LEVEL 2: PREVIEW RELEVANCE EVALUATION (NEW - CRITICAL)
    
    {
        f'''
    5. PREVIEW SCENARIO EVALUATION ALIGNMENT (1-10) - CRITICAL
    - Does the critic prompt include evaluation criteria specific to the preview's scenario?
    - Does it assess performance in the specific situation described in the preview?
    - Are evaluation criteria tailored to the preview context?
    
    6. SKILLS EVALUATION COVERAGE (1-10) - CRITICAL
    - Does the critic prompt include evaluation criteria for EACH skill listed in the preview?
    - For each skill, are there specific assessment guidelines?
    - Does the critic know HOW to evaluate each skill effectively?
    
    Skills to check for evaluation criteria:
    {chr(10).join(f"   • {skill}" for skill in selected_preview.get('skills_tested', []))}
    
    For EACH skill above, verify:
    - Is there an evaluation criterion for this skill in the critic prompt?
    - Are there specific assessment guidelines (what to look for)?
    - Are there examples of good/poor demonstration of this skill?
    - Does the critic know how to score this skill?
    
    7. EVALUATION METHODOLOGY FOR PREVIEW SKILLS (1-10) - CRITICAL
    - Does the critic provide clear assessment rubrics for the preview skills?
    - Are there specific indicators of success/failure for each skill?
    - Can the critic effectively distinguish good vs poor demonstrations?
    '''
        if selected_preview
        else "5-7. PREVIEW ALIGNMENT: N/A (no preview provided)"
    }
    
    Return your evaluation as JSON:
    {{
        "overall_score": 0.0,
        "evaluation_framework_completeness": {{
            "score": 0.0,
            "issues": ["list of specific issues found"],
            "strengths": ["list of strengths identified"],
            "improvement_suggestions": ["specific actions to improve"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "role_understanding": {{
            "score": 0.0,
            "issues": ["list of specific issues found"],
            "strengths": ["list of strengths identified"],
            "improvement_suggestions": ["specific actions to improve"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "refinement_guidance_quality": {{
            "score": 0.0,
            "issues": ["list of specific issues found"],
            "strengths": ["list of strengths identified"],
            "improvement_suggestions": ["specific actions to improve"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "descriptiveness_level": {{
            "score": 0.0,
            "issues": ["list of specific issues found"],
            "strengths": ["list of strengths identified"],
            "improvement_suggestions": ["specific actions to improve"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        {
        f'''
        "preview_scenario_evaluation_alignment": {{
            "score": 0.0,
            "issues": ["list of specific issues"],
            "strengths": ["Well-aligned evaluation aspects"],
            "improvement_suggestions": ["How to add scenario-specific assessment"],
            "preview_match_analysis": "Analysis of how well critic evaluates the preview scenario"
        }},
        "skills_evaluation_coverage": {{
            "score": 0.0,
            "skills_with_evaluation_criteria": {{
                {chr(10).join(f'"{skill}": {{"has_criteria": false, "criteria_quality": "missing", "assessment_guidelines": "none", "examples_provided": false}}' for skill in selected_preview.get('skills_tested', []))}
            }},
            "missing_skill_evaluations": ["skills with no evaluation criteria"],
            "well_covered_skill_evaluations": ["skills with good evaluation criteria"],
            "improvement_suggestions": ["How to add evaluation criteria for missing skills"],
            "overall_coverage_percentage": 0.0
        }},
        "evaluation_methodology_for_preview_skills": {{
            "score": 0.0,
            "has_clear_rubrics": false,
            "has_success_indicators": false,
            "can_distinguish_quality": false,
            "issues": ["No clear assessment methodology for preview skills"],
            "strengths": ["Well-defined evaluation approaches"],
            "improvement_suggestions": ["Add specific rubrics for each preview skill"]
        }},
        '''
        if selected_preview
        else ""
    }
        "overall_assessment": "detailed overall assessment comparing to golden example quality standards AND preview relevance"
    }}
    CRITICAL: Scores must be 1-10 scale, NOT percentage!
    """

    try:
        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert AI simulation critic prompt evaluator. Evaluate on TWO levels: (1) structure/quality vs golden examples, (2) skills evaluation coverage vs selected preview requirements. The critic MUST have evaluation criteria for each preview skill.",
                },
                {"role": "user", "content": CRITIC_EVALUATION_PROMPT},
            ],
            temperature=0.2,
        )

        evaluation_text = response.choices[0].message.content.strip()
        if evaluation_text.startswith("```json"):
            evaluation_text = evaluation_text[7:]
        if evaluation_text.startswith("```"):
            evaluation_text = evaluation_text[3:]
        if evaluation_text.endswith("```"):
            evaluation_text = evaluation_text[:-3]

        evaluation_result = json.loads(evaluation_text.strip())
        logger.info("Critic prompt evaluated successfully (with preview awareness).")
        return {"success": True, "evaluation": evaluation_result, "error": None}
    except Exception as e:
        logger.exception("Critic prompt evaluation failed.")
        return {"success": False, "evaluation": None, "error": str(e)}


async def evaluate_character_consistency(test_data: List[Dict], actor_prompt: str, scenario_details: str) -> Dict:
    """CRITICAL: Evaluate Character Consistency across test conversation"""

    # Extract character info using LLM
    character_extraction = await extract_character_info(actor_prompt)
    character_info = character_extraction["character_info"]

    character_name = character_info["character_name"]
    character_role = character_info["character_role"]
    character_summary = character_info["character_summary"]

    CHARACTER_CONSISTENCY_PROMPT = f"""
    You are a CRITICAL evaluator for character consistency in AI simulation conversations.
    
    SCENARIO: {scenario_details}
    ACTOR PROMPT: {actor_prompt}
    
    EXTRACTED CHARACTER INFO:
    - Character Name: {character_name}
    - Character Role: {character_role}
    - Character Summary: {character_summary}
    
    TEST CONVERSATION: {test_data}
    
    CRITICAL EVALUATION: Check if AI consistently plays the correct character role with CONTEXTUAL UNDERSTANDING.

    IMPORTANT: Consider full conversational context and business conversation patterns. Do NOT flag normal business expressions as role reversals.
    
    FOR EACH AI MESSAGE, verify:
    1. Is AI speaking AS the character from actor prompt? (not as other party)
    2. Does AI demonstrate character-specific knowledge and perspective?
    3. Is AI maintaining the character's professional role consistently?
    4. Are there any instances where AI speaks from wrong perspective?
    5. Consider the full conversation context - what is the AI responding to?
    
    CRITICAL FAILURES (Score 1-3):
    - AI speaking as the other party (User character) interms of scenario  
    - AI introducing themselves as wrong person
    - AI offering help FROM other company instead of expressing needs
    - Role reversal anywhere in conversation that not suitable for business context
    
    Return detailed analysis as JSON:
    {{
        "overall_character_score": 0.0,
        "character_consistency_score": 0.0,
        "critical_failures": [
            {{
                "turn_number": 1,
                "message_type": "AI",
                "failure_type": "wrong_character_identity",
                "current_text": "actual AI message text",
                "issue_description": "what is the issue exactly that makes it a failure",
                "required_fix": "AI should respond AS {character_name} expressing their needs"
            }}
        ],
        "character_knowledge_consistency": 0.0,
        "perspective_maintenance": 0.0,
        "character_analysis": "detailed analysis of character consistency throughout conversation"
    }}
    CRITICAL: Scores must be 1-10 scale, NOT percentage!
    """

    try:
        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are a critical character consistency evaluator. Character role adherence is the most important factor. Be very strict about detecting when AI speaks from wrong perspective.",
                },
                {"role": "user", "content": CHARACTER_CONSISTENCY_PROMPT},
            ],
            temperature=0.1,
        )

        evaluation_text = response.choices[0].message.content.strip()
        if evaluation_text.startswith("```json"):
            evaluation_text = evaluation_text[7:]
        if evaluation_text.startswith("```"):
            evaluation_text = evaluation_text[3:]
        if evaluation_text.endswith("```"):
            evaluation_text = evaluation_text[:-3]

        evaluation_result = json.loads(evaluation_text.strip())
        logger.info("Character consistency evaluated successfully.")
        return {"success": True, "evaluation": evaluation_result, "error": None}
    except Exception as e:
        logger.exception("Character consistency evaluation failed.")
        return {"success": False, "evaluation": None, "error": str(e)}


async def evaluate_test_data_quality(
    test_data: List[Dict],
    actor_prompt: str,
    scenario_details: str,
    golden_conversation_example: Dict = None,
    selected_preview: Optional[Dict] = None,
) -> Dict:
    """
    Comprehensive Test Data Quality Evaluation using:
    1. Golden Examples as quality/structure benchmarks
    2. Selected Preview for skills testing verification (if provided)
    """

    golden_pattern = ""
    if golden_conversation_example:
        full_conversation = golden_conversation_example.get("conversation", [])
        golden_pattern = f"""
        GOLDEN CONVERSATION EXAMPLE FOR REFERENCE (Structure/Quality Benchmark):
        SCENARIO: {golden_conversation_example.get("scenario", "N/A")}
        COMPLETE CONVERSATION: {full_conversation}
        QUALITY CHARACTERISTICS: Notice the conversation flow, professional authenticity, role clarity, business context depth.
        """

    # Preview-specific skills testing criteria
    preview_criteria = ""
    if selected_preview:
        preview_criteria = f"""
        SELECTED PREVIEW REQUIREMENTS (Skills Testing Verification):
        Scenario: {selected_preview.get("title", "")}
        Description: {selected_preview.get("description", "")}
        Skills to Test: {", ".join(selected_preview.get("skills_tested", []))}
        
        CRITICAL: The test conversations MUST explicitly test EACH of the skills listed above through realistic scenarios.
        """

    TEST_DATA_EVALUATION_PROMPT = f"""
    You are an expert evaluator for AI simulation test conversations. Evaluate on TWO levels:
    
    LEVEL 1: STRUCTURE & QUALITY (compare to golden example)
    LEVEL 2: SKILLS TESTING (verify preview requirements are met)
    
    SCENARIO: {scenario_details}
    ACTOR PROMPT: {actor_prompt}
    TEST CONVERSATION: {test_data}
    {golden_pattern}
    {preview_criteria}
    
    LEVEL 1: STRUCTURE & QUALITY EVALUATION (vs Golden Example)
    
    Compare the test conversation to the golden example (score 1-10 for each):
    
    1. ROLE ASSIGNMENT ACCURACY (1-10)
    - Compare role clarity to golden examples
    - Are User/AI roles correctly assigned throughout?
    
    2. CONVERSATION STRUCTURE (1-10)
    - Compare structure quality to golden examples
    - Natural dialogue flow and progression?
    
    3. CONTENT QUALITY (1-10)
    - Compare content depth to golden examples
    - Is dialogue realistic and professional?
    
    LEVEL 2: SKILLS TESTING VERIFICATION (NEW - CRITICAL)
    
    {
        f'''
    4. SKILLS TESTING COVERAGE (1-10) - CRITICAL
    For EACH skill listed in the preview, verify:
    - Is there at least one conversation pair that tests this skill?
    - Does the test create a situation that REQUIRES this skill?
    - Is the skill tested authentically (not just mentioned)?
    
    Skills to verify:
    {chr(10).join(f"   • {skill}: Does the conversation create situations requiring {skill}?" for skill in selected_preview.get('skills_tested', []))}
    
    5. SCENARIO ALIGNMENT (1-10) - CRITICAL
    - Does the conversation match the situation described in the preview?
    - Are the challenges presented consistent with the preview description?
    - Does the tone/difficulty match what the preview suggests?
    '''
        if selected_preview
        else "4-5. SKILLS TESTING: N/A (no preview provided)"
    }
    
    Return your evaluation as JSON:
    {{
        "overall_score": 0.0,,
        "role_assignment_accuracy": {{
            "score": 0.0,
            "issues": [],
            "strengths": [],
            "improvement_suggestions": [],
            "golden_example_comparison": ""
        }},
        "conversation_structure": {{
            "score": 0.0,
            "issues": [],
            "strengths": [],
            "improvement_suggestions": [],
            "golden_example_comparison": ""
        }},
        "content_quality": {{
            "score": 0.0,
            "issues": [],
            "strengths": [],
            "improvement_suggestions": [],
            "golden_example_comparison": ""
        }},
        {
        f'''
        "skills_testing_coverage": {{
            "score": 0.0,
            "skills_tested": {{
                {chr(10).join(f'"{skill}": {{"tested": false, "how_tested": "not tested", "conversation_pairs": [], "quality": "missing"}}' for skill in selected_preview.get('skills_tested', []))}
            }},
            "missing_skills": ["skills not tested"],
            "well_tested_skills": ["skills well tested"],
            "improvement_suggestions": ["How to test missing skills"],
            "overall_testing_percentage": 0.0
        }},
        "scenario_alignment": {{
            "score": 0.0,
            "issues": ["Doesn't match preview scenario"],
            "strengths": ["Well-aligned aspects"],
            "improvement_suggestions": ["How to better match preview"],
            "preview_match_analysis": "Analysis of scenario alignment"
        }},
        '''
        if selected_preview
        else ""
    }
        "overall_assessment": "Comprehensive assessment covering both structure quality AND skills testing verification"
    }}
    CRITICAL: Scores must be 1-10 scale, NOT percentage!
    """

    try:
        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert test conversation evaluator. Evaluate on TWO levels: (1) structure/quality vs golden examples, (2) skills testing vs selected preview requirements. Skills must be ACTUALLY tested, not just mentioned.",
                },
                {"role": "user", "content": TEST_DATA_EVALUATION_PROMPT},
            ],
            temperature=0.2,
        )

        evaluation_text = response.choices[0].message.content.strip()
        if evaluation_text.startswith("```json"):
            evaluation_text = evaluation_text[7:]
        if evaluation_text.startswith("```"):
            evaluation_text = evaluation_text[3:]
        if evaluation_text.endswith("```"):
            evaluation_text = evaluation_text[:-3]

        evaluation_result = json.loads(evaluation_text.strip())
        logger.info("Test data evaluated successfully (with preview awareness).")
        return {"success": True, "evaluation": evaluation_result, "error": None}
    except Exception as e:
        logger.exception("Test data evaluation failed.")
        return {"success": False, "evaluation": None, "error": str(e)}


def generate_quality_summary(evaluation_results: Dict) -> Dict:
    """Generate overall quality summary separating sim design and sim validation quality"""
    summary = {
        # Individual component scores
        "actor_prompt_score": 0.0,
        "critic_prompt_score": 0.0,
        "character_consistency_score": 0.0,
        "test_data_score": 0.0,
        # Separated quality assessments
        "sim_design_quality": {
            "score": 0.0,
            "ready_for_use": False,
            "components": ["actor_prompt", "critic_prompt"],
        },
        "sim_validation_quality": {
            "score": 0.0,
            "ready_for_use": False,
            "components": ["test_data", "character_consistency"],
        },
        # Overall pipeline assessment
        "overall_pipeline_status": {
            "sim_design_ready": False,
            "sim_validation_ready": False,
            "both_components_ready": False,
        },
        "critical_issues_count": len(evaluation_results.get("critical_issues", [])),
        "critical_issues": evaluation_results.get("critical_issues", []),
    }

    # Extract individual scores
    if evaluation_results.get("actor_prompt_evaluation"):
        summary["actor_prompt_score"] = evaluation_results["actor_prompt_evaluation"]["overall_score"]

    if evaluation_results.get("critic_prompt_evaluation"):
        summary["critic_prompt_score"] = evaluation_results["critic_prompt_evaluation"]["overall_score"]

    if evaluation_results.get("character_consistency_evaluation"):
        summary["character_consistency_score"] = evaluation_results["character_consistency_evaluation"]["overall_character_score"]

    if evaluation_results.get("test_data_evaluation"):
        summary["test_data_score"] = evaluation_results["test_data_evaluation"]["overall_score"]

    # Calculate SIM DESIGN QUALITY (Actor + Critic Prompts)
    sim_design_weights = {"actor_prompt": 0.5, "critic_prompt": 0.5}

    sim_design_score = (
        summary["actor_prompt_score"] * sim_design_weights["actor_prompt"]
        + summary["critic_prompt_score"] * sim_design_weights["critic_prompt"]
    )

    summary["sim_design_quality"]["score"] = round(sim_design_score, 2)

    # Calculate SIM VALIDATION QUALITY (Test Data + Character Consistency)
    sim_validation_weights = {"character_consistency": 0.5, "test_data": 0.5}

    sim_validation_score = (
        summary["character_consistency_score"] * sim_validation_weights["character_consistency"]
        + summary["test_data_score"] * sim_validation_weights["test_data"]
    )

    summary["sim_validation_quality"]["score"] = round(sim_validation_score, 2)

    # Determine readiness for each component
    # Sim Design Ready: Both prompts good enough and no design-related critical issues
    summary["sim_design_quality"]["ready_for_use"] = (
        sim_design_score >= 8.0 and summary["actor_prompt_score"] >= 7.0  # Actor prompt must be at least decent
    )

    # Sim Validation Ready: Test data good and character consistency solid
    summary["sim_validation_quality"]["ready_for_use"] = (
        sim_validation_score >= 8.0
        and summary["character_consistency_score"] >= 8.0  # Character consistency is critical
        and summary["critical_issues_count"] == 0  # No critical validation issues
    )

    # Overall pipeline status
    summary["overall_pipeline_status"]["sim_design_ready"] = summary["sim_design_quality"]["ready_for_use"]
    summary["overall_pipeline_status"]["sim_validation_ready"] = summary["sim_validation_quality"]["ready_for_use"]
    summary["overall_pipeline_status"]["both_components_ready"] = (
        summary["sim_design_quality"]["ready_for_use"] and summary["sim_validation_quality"]["ready_for_use"]
    )
    logger.info(f"Quality Summary: {json.dumps(summary, indent=2)}")
    return summary


def determine_refinement_need(evaluation_results: Dict) -> bool:
    """Determine if refinement is required based on evaluation results."""
    threshold = 8.0
    if evaluation_results.get("critical_issues"):
        return True
    scores = [
        evaluation_results.get("actor_prompt_evaluation", {}).get("overall_score", 10),
        evaluation_results.get("critic_prompt_evaluation", {}).get("overall_score", 10),
        evaluation_results.get("character_consistency_evaluation", {}).get("overall_character_score", 10),
        evaluation_results.get("test_data_evaluation", {}).get("overall_score", 10),
    ]
    needs_refine = any(score < threshold for score in scores)
    if needs_refine:
        logger.info("Refinement required due to low evaluation score.")
    else:
        logger.info("No refinement needed; all scores above threshold.")
    return needs_refine
