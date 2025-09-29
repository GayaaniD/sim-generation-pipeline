from openai import OpenAI
from dotenv import load_dotenv
from typing import Dict, List
import json
from src.utils import extract_character_info

load_dotenv()
client = OpenAI()

def evaluate_actor_prompt(actor_prompt: str, scenario_details: str, golden_example: Dict) -> Dict:
    """
    Evaluate Actor Prompt Quality using Golden Examples as benchmarks
    """
    
    golden_pattern = ""
    if golden_example:
        golden_pattern = f"""
        GOLDEN EXAMPLE FOR REFERENCE:
        SCENARIO: {golden_example.get('scenario', 'N/A')}
        ACTOR PROMPT: {golden_example.get('actor_prompt', 'N/A')}
        QUALITY CHARACTERISTICS: Notice the level of detail, character depth, specific instructions, and professional context.
        """
    
    ACTOR_EVALUATION_PROMPT = f"""
    You are an expert evaluator for AI simulation prompts. Evaluate this actor prompt comprehensively using golden example as quality benchmark.
    
    SCENARIO: {scenario_details}
    ACTOR PROMPT TO EVALUATE: {actor_prompt}
    {golden_pattern}
    
    Compare the actor prompt to the golden example and evaluate on these dimensions (score 1-10 for each):
    
    1. CHARACTER DEFINITION COMPLETENESS (1-10)
    - Compare character detail level to golden examples
    - Is character identity (name, role, company) clearly specified like in golden examples?
    - Are professional background and experience adequately detailed?
    - Are character attributes (personality, skills, goals) well-defined?
    
    2. SCENARIO INTEGRATION (1-10) 
    - How well are scenario elements incorporated compared to golden examples?
    - Is the character role appropriate for the business scenario?
    - Is context-specific information properly integrated like in golden examples?
    
    3. INSTRUCTION CLARITY (1-10)
    - Compare instruction quality to golden examples
    - Are behavioral instructions clear and specific?
    - Are conversation objectives well-defined?
    - Are interaction guidelines unambiguous?
    
    4. DESCRIPTIVENESS LEVEL (1-10)
    - Compare length and depth to golden examples. If actor prompt is significantly shorter, score lower.
    - Is there adequate detail matching golden example standards?
    - Does it provide sufficient context for realistic roleplay?
    - How does the richness compare to golden examples?
    
    5. SCENARIO COVERAGE COMPLETENESS (1-10) 
    - How completely does the prompt cover the scenario compared to how golden examples cover their scenarios?
    - Are all key scenario elements addressed in character definition like in golden examples?
    - Does the prompt utilize the full scenario context as thoroughly as golden examples do?
    - Are scenario-specific details integrated into character background like golden examples?
    
    6. LENGTH AND DEPTH COMPARISON (1-10)  
    - Compare prompt length to golden examples (count characters/words)
    - Is the prompt appropriately detailed or too brief compared to golden examples?
    - Does it have the same level of depth and richness as golden examples?
    - Should it be expanded to match golden example comprehensiveness?
    
    Return your evaluation as JSON:
    {{
        "character_definition_completeness": {{
            "score": 0.0,
            "issues": ["list of specific issues found"],
            "strengths": ["list of strengths identified"],
            "improvement_suggestions": ["specific actions to improve"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "scenario_integration": {{
            "score": 0.0,
            "issues": ["list of specific issues found"],
            "strengths": ["list of strengths identified"], 
            "improvement_suggestions": ["specific actions to improve"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "instruction_clarity": {{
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
        "scenario_coverage_completeness": {{
            "score": 0.0,
            "issues": ["missing scenario elements compared to golden examples"],
            "strengths": ["well-covered scenario aspects"],
            "improvement_suggestions": ["specific scenario elements to add"],
            "golden_example_comparison": "how thoroughly it covers scenario compared to golden examples"
        }},
        "length_and_depth_comparison": {{
            "score": 0.0,
            "current_length": "character count of current prompt",
            "golden_average_length": "average character count of golden examples",
            "depth_comparison": "detailed vs brief analysis",
            "improvement_suggestions": ["specific areas to expand for better depth"],
            "recommended_expansions": ["specific sections that need more detail like golden examples"]
        }},
        "overall_score": 0.0,
        "overall_assessment": "detailed overall assessment comparing to golden example quality standards"
    }}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert AI simulation prompt evaluator. Provide detailed, objective evaluation with specific scores and actionable feedback. Pay special attention to scenario coverage completeness and content depth compared to golden examples."},
                {"role": "user", "content": ACTOR_EVALUATION_PROMPT}
            ],
            temperature=0.2
        )
        
        evaluation_text = response.choices[0].message.content.strip()
        
        if evaluation_text.startswith('```json'):
            evaluation_text = evaluation_text[7:]
        if evaluation_text.startswith('```'):
            evaluation_text = evaluation_text[3:]
        if evaluation_text.endswith('```'):
            evaluation_text = evaluation_text[:-3]
        evaluation_text = evaluation_text.strip()
        
        evaluation_result = json.loads(evaluation_text)
        
        return {
            "success": True,
            "evaluation": evaluation_result,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "evaluation": None,
            "error": str(e)
        }

def evaluate_critic_prompt(critic_prompt: str, actor_prompt: str, scenario_details: str, golden_example: Dict = None) -> Dict:
    """
    Evaluate Critic Prompt Quality using Golden Examples as benchmarks
    """
    
    golden_pattern = ""
    if golden_example:
        golden_pattern = f"""
        GOLDEN EXAMPLE FOR REFERENCE:
        SCENARIO: {golden_example.get('scenario', 'N/A')}
        CRITIC PROMPT: {golden_example.get('critic_prompt', 'N/A')}
        QUALITY CHARACTERISTICS: Notice the evaluation criteria depth, refinement guidance quality, and professional assessment standards.
        """
    
    CRITIC_EVALUATION_PROMPT = f"""
    You are an expert evaluator for AI simulation critic prompts. Evaluate this critic prompt comprehensively using golden example as quality benchmark.
    
    SCENARIO: {scenario_details}
    ACTOR PROMPT: {actor_prompt}
    CRITIC PROMPT TO EVALUATE: {critic_prompt}
    {golden_pattern}
    
    Compare the critic prompt to the golden example and evaluate on these dimensions (score 1-10 for each):
    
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
    - Does it provide enough guidance for consistent assessment?
    
    5. SCENARIO CONTEXT COVERAGE (1-10)
    - How well does the critic understand the scenario compared to golden examples?
    - Does it account for scenario-specific evaluation criteria like golden examples do?
    - Are evaluation standards appropriate for the specific business context?
    - Does it show deep understanding of scenario requirements?
    
    6. LENGTH AND COMPREHENSIVENESS COMPARISON (1-10)
    - Compare critic prompt length to golden examples
    - Is it appropriately comprehensive or too brief compared to golden examples?
    - Does it have sufficient detail for effective evaluation like golden examples?
    - Should it be expanded to match golden example thoroughness?
    
    Return your evaluation as JSON:
    {{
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
        "scenario_context_coverage": {{
            "score": 0.0,
            "issues": ["missing scenario-specific evaluation criteria"],
            "strengths": ["well-understood scenario aspects"],
            "improvement_suggestions": ["scenario-specific evaluation criteria to add"],
            "golden_example_comparison": "how well it understands scenario context compared to golden examples"
        }},
        "length_and_comprehensiveness_comparison": {{
            "score": 0.0,
            "current_length": "character count of current critic prompt",
            "golden_average_length": "average character count of golden critic examples",
            "comprehensiveness_comparison": "detailed vs brief analysis",
            "improvement_suggestions": ["specific areas to expand for better comprehensiveness"],
            "recommended_expansions": ["specific sections that need more detail like golden examples"]
        }},
        "overall_score": 0.0,
        "overall_assessment": "detailed overall assessment comparing to golden example quality standards"
    }}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert AI simulation critic prompt evaluator. Provide detailed, objective evaluation with specific scores and actionable feedback."},
                {"role": "user", "content": CRITIC_EVALUATION_PROMPT}
            ],
            temperature=0.2
        )
        
        evaluation_text = response.choices[0].message.content.strip()
        
        if evaluation_text.startswith('```json'):
            evaluation_text = evaluation_text[7:]
        if evaluation_text.startswith('```'):
            evaluation_text = evaluation_text[3:]
        if evaluation_text.endswith('```'):
            evaluation_text = evaluation_text[:-3]
        evaluation_text = evaluation_text.strip()
        
        evaluation_result = json.loads(evaluation_text)
        
        return {
            "success": True,
            "evaluation": evaluation_result,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "evaluation": None,
            "error": str(e)
        }

def evaluate_character_consistency(test_data: List[Dict], actor_prompt: str, scenario_details: str) -> Dict:
    """
    CRITICAL: Character Consistency Evaluation - Most Important
    """
    
    # Extract character info using LLM
    character_extraction = extract_character_info(actor_prompt)
    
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
        "overall_character_score": 0.0,
        "character_analysis": "detailed analysis of character consistency throughout conversation"
    }}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a critical character consistency evaluator. Character role adherence is the most important factor. Be very strict about detecting when AI speaks from wrong perspective."},
                {"role": "user", "content": CHARACTER_CONSISTENCY_PROMPT}
            ],
            temperature=0.1
        )
        
        evaluation_text = response.choices[0].message.content.strip()
        
        if evaluation_text.startswith('```json'):
            evaluation_text = evaluation_text[7:]
        if evaluation_text.startswith('```'):
            evaluation_text = evaluation_text[3:]
        if evaluation_text.endswith('```'):
            evaluation_text = evaluation_text[:-3]
        evaluation_text = evaluation_text.strip()
        
        evaluation_result = json.loads(evaluation_text)
        
        return {
            "success": True,
            "evaluation": evaluation_result,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "evaluation": None,
            "error": str(e)
        }

def evaluate_test_data_quality(test_data: List[Dict], actor_prompt: str, scenario_details: str, golden_conversation_example: Dict = None) -> Dict:
    """
    Comprehensive Test Data Quality Evaluation using Golden Examples as benchmarks
    """
    
    golden_pattern = ""
    if golden_conversation_example:
        full_conversation = golden_conversation_example.get('conversation', [])
        golden_pattern = f"""
        GOLDEN CONVERSATION EXAMPLE FOR REFERENCE:
        SCENARIO: {golden_conversation_example.get('scenario', 'N/A')}
        COMPLETE CONVERSATION: {full_conversation}
        QUALITY CHARACTERISTICS: Notice the complete conversation flow, professional authenticity, role clarity, business context depth, topic progression, and how the full scenario is covered across all turns.
        """
    
    TEST_DATA_EVALUATION_PROMPT = f"""
    You are an expert evaluator for AI simulation test conversation data. Evaluate this conversation comprehensively using golden example as quality benchmark.
    
    SCENARIO: {scenario_details}
    ACTOR PROMPT: {actor_prompt}
    TEST CONVERSATION: {test_data}
    {golden_pattern}
    
    Compare the test conversation to the golden example and evaluate on these dimensions (score 1-10 for each):
    
    1. ROLE ASSIGNMENT ACCURACY (1-10)
    - Compare role clarity to golden examples
    - Are User/AI roles correctly assigned throughout?
    - Is perspective maintained consistently like in golden examples?
    - No role confusion or reversal?
    
    2. CONVERSATION STRUCTURE (1-10)
    - Compare structure quality to golden examples
    - Exactly 10 conversation pairs (20 turns)?
    - Natural dialogue flow and progression like golden examples?
    - Proper conversation opening and closing?
    
    3. CONTENT QUALITY (1-10)
    - Compare content depth to golden examples
    - Are all key scenario elements covered?
    - Is dialogue realistic and professional like golden examples?
    - Appropriate depth of business discussion?
    
    4. SCENARIO COVERAGE (1-10)
    - Compare scenario integration to golden examples
    - Does conversation fully utilize scenario context?
    - Are business objectives addressed like in golden examples?
    - Realistic industry-specific content?
    
    5. TECHNICAL QUALITY (1-10)
    - Compare technical standards to golden examples
    - Proper JSON structure and formatting?
    - No Unicode escapes or formatting issues?
    - Professional language and grammar like golden examples?
    
    Return your evaluation as JSON:
    {{
        "role_assignment_accuracy": {{
            "score": 0.0,
            "issues": ["list of role assignment problems"],
            "strengths": ["list of strengths"],
            "improvement_suggestions": ["specific fixes needed"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "conversation_structure": {{
            "score": 0.0,
            "issues": ["list of structural issues"],
            "strengths": ["list of strengths"],
            "improvement_suggestions": ["specific improvements"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "content_quality": {{
            "score": 0.0,
            "issues": ["list of content issues"],
            "strengths": ["list of strengths"],
            "improvement_suggestions": ["specific enhancements"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "scenario_coverage": {{
            "score": 0.0,
            "issues": ["list of coverage gaps"],
            "strengths": ["list of strengths"],
            "improvement_suggestions": ["specific additions needed"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "technical_quality": {{
            "score": 0.0,
            "issues": ["list of technical problems"],
            "strengths": ["list of strengths"],
            "improvement_suggestions": ["specific technical fixes"],
            "golden_example_comparison": "how it compares to golden examples"
        }},
        "overall_test_data_score": 0.0,
        "overall_assessment": "comprehensive assessment comparing to golden example quality standards"
    }}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert test conversation evaluator. Provide detailed, objective evaluation with specific scores and actionable feedback for improvement."},
                {"role": "user", "content": TEST_DATA_EVALUATION_PROMPT}
            ],
            temperature=0.2
        )
        
        evaluation_text = response.choices[0].message.content.strip()
        
        if evaluation_text.startswith('```json'):
            evaluation_text = evaluation_text[7:]
        if evaluation_text.startswith('```'):
            evaluation_text = evaluation_text[3:]
        if evaluation_text.endswith('```'):
            evaluation_text = evaluation_text[:-3]
        evaluation_text = evaluation_text.strip()
        
        evaluation_result = json.loads(evaluation_text)
        
        return {
            "success": True,
            "evaluation": evaluation_result,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "evaluation": None,
            "error": str(e)
        }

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
            "components": ["actor_prompt", "critic_prompt"]
        },
        "sim_validation_quality": {
            "score": 0.0,
            "ready_for_use": False,
            "components": ["test_data", "character_consistency"]
        },
        
        # Overall pipeline assessment
        "overall_pipeline_status": {
            "sim_design_ready": False,
            "sim_validation_ready": False,
            "both_components_ready": False
        },
        
        "critical_issues_count": len(evaluation_results.get("critical_issues", [])),
        "critical_issues": evaluation_results.get("critical_issues", [])
    }
    
    # Extract individual scores
    if evaluation_results.get("actor_prompt_evaluation"):
        summary["actor_prompt_score"] = evaluation_results["actor_prompt_evaluation"]["overall_score"]
    
    if evaluation_results.get("critic_prompt_evaluation"):
        summary["critic_prompt_score"] = evaluation_results["critic_prompt_evaluation"]["overall_score"]
    
    if evaluation_results.get("character_consistency_evaluation"):
        summary["character_consistency_score"] = evaluation_results["character_consistency_evaluation"]["overall_character_score"]
    
    if evaluation_results.get("test_data_evaluation"):
        summary["test_data_score"] = evaluation_results["test_data_evaluation"]["overall_test_data_score"]
    
    # Calculate SIM DESIGN QUALITY (Actor + Critic Prompts)
    sim_design_weights = {
        "actor_prompt": 0.5,    
        "critic_prompt": 0.5    
    }
    
    sim_design_score = (
        summary["actor_prompt_score"] * sim_design_weights["actor_prompt"] +
        summary["critic_prompt_score"] * sim_design_weights["critic_prompt"]
    )
    
    summary["sim_design_quality"]["score"] = round(sim_design_score, 2)
    
    # Calculate SIM VALIDATION QUALITY (Test Data + Character Consistency)
    sim_validation_weights = {
        "character_consistency": 0.5,  
        "test_data": 0.5               
    }
    
    sim_validation_score = (
        summary["character_consistency_score"] * sim_validation_weights["character_consistency"] +
        summary["test_data_score"] * sim_validation_weights["test_data"]
    )
    
    summary["sim_validation_quality"]["score"] = round(sim_validation_score, 2)
    
    # Determine readiness for each component
    # Sim Design Ready: Both prompts good enough and no design-related critical issues
    summary["sim_design_quality"]["ready_for_use"] = (
        sim_design_score >= 8.0 and
        summary["actor_prompt_score"] >= 7.0  # Actor prompt must be at least decent
    )
    
    # Sim Validation Ready: Test data good and character consistency solid
    summary["sim_validation_quality"]["ready_for_use"] = (
        sim_validation_score >= 8.0 and
        summary["character_consistency_score"] >= 8.0 and  # Character consistency is critical
        summary["critical_issues_count"] == 0  # No critical validation issues
    )
    
    # Overall pipeline status
    summary["overall_pipeline_status"]["sim_design_ready"] = summary["sim_design_quality"]["ready_for_use"]
    summary["overall_pipeline_status"]["sim_validation_ready"] = summary["sim_validation_quality"]["ready_for_use"]
    summary["overall_pipeline_status"]["both_components_ready"] = (
        summary["sim_design_quality"]["ready_for_use"] and 
        summary["sim_validation_quality"]["ready_for_use"]
    )

    print("Actor Prompt Score:", summary["actor_prompt_score"])
    print("Critic Prompt Score:", summary["critic_prompt_score"])
    print("Character Consistency Score:", summary["character_consistency_score"])
    print("Test Data Score:", summary["test_data_score"])
    print("Sim Design Quality Score:", summary["sim_design_quality"]["score"], "Ready:", summary["sim_design_quality"]["ready_for_use"])
    print("Sim Validation Quality Score:", summary["sim_validation_quality"]["score"], "Ready:", summary["sim_validation_quality"]["ready_for_use"])
    print("Overall Pipeline Status:", summary["overall_pipeline_status"])
    
    return summary

def determine_refinement_need(evaluation_results: Dict) -> bool:
    """Determine if refinement is required based on evaluation results"""
    
    # Critical failures always require refinement
    if evaluation_results.get("critical_issues"):
        return True
    
    # Check individual scores
    refinement_threshold = 8.0
    
    if evaluation_results.get("actor_prompt_evaluation"):
        if evaluation_results["actor_prompt_evaluation"]["overall_score"] < refinement_threshold:
            return True
    
    if evaluation_results.get("critic_prompt_evaluation"):
        if evaluation_results["critic_prompt_evaluation"]["overall_score"] < refinement_threshold:
            return True
    
    if evaluation_results.get("character_consistency_evaluation"):
        if evaluation_results["character_consistency_evaluation"]["overall_character_score"] < refinement_threshold:
            return True
    
    if evaluation_results.get("test_data_evaluation"):
        if evaluation_results["test_data_evaluation"]["overall_test_data_score"] < refinement_threshold:
            return True
    
    return False
