"""
Content generation module for simulation prompts and test data.

Provides functions to generate scenario previews, actor/critic prompts,
and conversation test data using LLM APIs.
"""

import asyncio
import json
from typing import Dict, Optional

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.utils.llm_client import create_chat_completion

logger = get_logger(__name__)


# PREVIEW GENERATION
async def generate_single_preview(scenario_details: str, temperature: float, preview_id: str) -> Dict:
    """
    Generate a single scenario preview with specific temperature.

    Parameters
    ----------
    scenario_details : str
        Base scenario description from user.
    temperature : float
        GPT temperature for controlling randomness (0.5, 0.7, or 0.9).
    preview_id : str
        Unique identifier for this preview.

    Returns
    -------
    Dict
        Dictionary containing:
        - success: Whether generation succeeded
        - preview: Generated preview data (if successful)
        - error: Error message (if failed)
    """

    PREVIEW_GENERATION_PROMPT = f"""
You are an expert at creating diverse simulation scenario previews.

Based on this scenario context: "{scenario_details}"

Generate ONE complete, realistic simulation scenario preview.

Return ONLY valid JSON in this exact format:
{{
    "title": "Proper Scenario title",
    "description": "Complete scenario description suitable for previewing the simulation challenge.",
    "skills_tested": ["skill1", "skill2", "skill3",...]
}}

Requirements:
- Title should be clear and professional
- Description should set up a realistic situation with a clear challenge
- Include considerable amount of skill but make sure those are relevant to the scenario
- Make it practical and actionable
- No markdown formatting, just raw JSON

Example for context "customer service training":
{{
    "title": "Handling an Upset Customer",
    "description": "A customer approaches your counter visibly frustrated because they were charged an overdraft fee they believe is unfair. They're raising their voice and demanding an immediate refund while other customers are waiting in line. You need to de-escalate the situation, address their concern professionally, and maintain policy compliance.",
    "skills_tested": ["Conflict resolution", "Empathy & active listening", "Policy adherence"]
}}"
"""

    try:
        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert scenario preview generator for professional simulations. Always respond with valid JSON only. Use standard ASCII punctuation.",
                },
                {"role": "user", "content": PREVIEW_GENERATION_PROMPT},
            ],
            temperature=temperature,
        )

        preview_text = response.choices[0].message.content.strip()

        # Clean JSON formatting
        if preview_text.startswith("```json"):
            preview_text = preview_text[7:]
        if preview_text.startswith("```"):
            preview_text = preview_text[3:]
        if preview_text.endswith("```"):
            preview_text = preview_text[:-3]

        preview_data = json.loads(preview_text.strip())

        # Add preview_id
        preview_data["preview_id"] = preview_id

        return {"success": True, "preview": preview_data, "error": None}

    except json.JSONDecodeError as e:
        return {
            "success": False,
            "preview": None,
            "error": f"JSON parsing error: {str(e)}",
        }
    except Exception as e:
        return {"success": False, "preview": None, "error": str(e)}


async def generate_previews_parallel(scenario_details: str) -> Dict:
    """
    Generate 3 diverse scenario previews in parallel using different temperatures.

    Parameters
    ----------
    scenario_details : str
        Base scenario description to generate previews from.

    Returns
    -------
    Dict
        Dictionary containing:
        - success: Whether all previews were generated successfully
        - previews: List of generated preview objects
        - errors: List of any errors encountered
    """
    temperatures = [0.5, 0.7, 0.9]
    preview_ids = ["preview_1", "preview_2", "preview_3"]

    previews = []
    errors = []

    tasks = [generate_single_preview(scenario_details, temp, pid) for temp, pid in zip(temperatures, preview_ids)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for result in results:
        if isinstance(result, Exception):
            errors.append(str(result))
            continue
        if result["success"]:
            previews.append(result["preview"])
        else:
            errors.append(result["error"])

    if not previews:
        return {"success": False, "previews": [], "errors": errors}
    if len(previews) < 3:
        return {"success": False, "previews": previews, "errors": "Partial success"}

    return {"success": True, "previews": previews, "errors": errors}


# Prompt Generation : One-Shot Single Generation (WITH PREVIEW SUPPORT)
async def generatePrompt(scenario_details: str, example: Dict = None, selected_preview: Optional[Dict] = None) -> dict:
    """
    Generate actor and critic prompts with preview-aware instructions.

    Uses a golden example to guide prompt structure and adapts content
    to the specific scenario. When a preview is selected, emphasizes
    the skills and situation described in that preview.

    Parameters
    ----------
    scenario_details : str
        Base scenario description for context.
    example : Dict, optional
        Golden example containing scenario, actor_prompt, and critic_prompt.
    selected_preview : Optional[Dict], default=None
        Selected preview with title, description, and skills_tested.

    Returns
    -------
    dict
        Dictionary containing:
        - method: Generation method used ("one_shot_single")
        - success: Whether generation succeeded
        - actor_prompt: Generated actor prompt text
        - critic_prompt: Generated critic prompt text
        - error: Error message if generation failed
    """

    # Build enhanced scenario if preview is provided
    if selected_preview:
        enhanced_scenario = f"""
        BASE CONTEXT: {scenario_details}

        SELECTED SCENARIO: {selected_preview.get("title", "")}
        {selected_preview.get("description", "")}

        CRITICAL SKILLS TO TEST (MUST be emphasized in prompts):
        {chr(10).join(f"- {skill}" for skill in selected_preview.get("skills_tested", []))}
        """
        working_scenario = enhanced_scenario

        # Preview-aware prompt (different structure)
        ONE_SHOT_SINGLE_PROMPT = """
        You are an expert Prompt generator. Learn from the following example's STYLE and STRUCTURE, but adapt it to the NEW scenario's specifics.

        EXAMPLE (for learning style/structure):
        Scenario: {EXAMPLE_SCENARIO}

        Actor Prompt: {EXAMPLE_ACTOR_PROMPT}

        Critic Prompt: {EXAMPLE_CRITIC_PROMPT}

        NOW, generate prompts for this SPECIFIC NEW SCENARIO:

        {NEW_SCENARIO}

        CRITICAL INSTRUCTIONS:
        1. Follow the example's FORMAT and LEVEL OF DETAIL
        2. BUT make the content 100% specific to the NEW scenario above
        3. The actor prompt MUST focus on the specific situation described in "SELECTED SCENARIO"
        4. The actor prompt MUST explicitly address how to demonstrate EACH of the "CRITICAL SKILLS TO TEST"
        5. The critic prompt MUST evaluate how well the actor demonstrates those EXACT skills
        6. Create a CHARACTER that fits the NEW scenario (not the example)
        7. Include scenario-specific context, constraints, and objectives

        OUTPUT FORMAT:
        ACTOR_PROMPT:
        * [Character identity specific to NEW scenario]
        * [Behavior instructions for the specific situation]
        * [How to demonstrate EACH critical skill listed above]
        * [Scenario-specific constraints and context]
        * [Continue with detailed, scenario-specific points...]

        CRITIC_PROMPT:
        * [Evaluate the specific scenario performance]
        * [Assessment criteria for EACH critical skill]
        * [Scenario-specific evaluation guidelines]
        * [Continue with detailed evaluation points...]
        """
    else:
        # Original prompt (no preview)
        working_scenario = scenario_details
        ONE_SHOT_SINGLE_PROMPT = """
        You are an expert Prompt generator. Learn from the following example and generate quality prompts for a new scenario.

        EXAMPLE:
        Scenario: {EXAMPLE_SCENARIO}

        Actor Prompt: {EXAMPLE_ACTOR_PROMPT}

        Critic Prompt: {EXAMPLE_CRITIC_PROMPT}

        Now, based on the pattern and structure from the example above, generate actor and critic prompts for this NEW scenario:

        NEW SCENARIO:
        {NEW_SCENARIO}

        Generate prompts that follow the same style, structure, and quality as the example, but adapted to the new scenario's specific context, characters, and objectives.

        OUTPUT FORMAT:
        ACTOR_PROMPT:
        * [First instruction point]
        * [Second instruction point]
        * [Continue with additional detailed points...]

        CRITIC_PROMPT:
        * [First instruction point]
        * [Second instruction point]
        * [Continue with additional detailed points...]
        """

    try:
        formatted_prompt = ONE_SHOT_SINGLE_PROMPT.format(
            EXAMPLE_SCENARIO=example.get("scenario", ""),
            EXAMPLE_ACTOR_PROMPT=example.get("actor_prompt", ""),
            EXAMPLE_CRITIC_PROMPT=example.get("critic_prompt", ""),
            NEW_SCENARIO=working_scenario,
        )

        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert Prompt generator. When given a specific scenario with skills to test, you MUST create prompts that directly address that scenario and those skills. Learn structure from examples but adapt content completely to the new scenario.",
                },
                {"role": "user", "content": formatted_prompt},
            ],
            temperature=0.6,
        )

        response_content = response.choices[0].message.content.strip()
        parts = response_content.split("CRITIC_PROMPT:")

        if len(parts) == 2:
            actor_part = parts[0].replace("ACTOR_PROMPT:", "").strip()
            critic_part = parts[1].strip()
            return {
                "method": "one_shot_single",
                "success": True,
                "actor_prompt": actor_part,
                "critic_prompt": critic_part,
                "error": None,
            }
        else:
            return {
                "method": "one_shot_single",
                "success": False,
                "actor_prompt": "",
                "critic_prompt": "",
                "error": "Could not parse response",
            }
    except Exception as e:
        return {
            "method": "one_shot_single",
            "success": False,
            "actor_prompt": "",
            "critic_prompt": "",
            "error": str(e),
        }


# Test Data Generation : Single Example Learning
async def generateTestData(
    scenario_details: str,
    actor_prompt: str,
    example_conversation: Dict,
    selected_preview: Optional[Dict] = None,
) -> dict:
    """
    Generate test conversations with preview-aware instructions.

    Creates conversation pairs between a User and AI character to validate
    the simulation. When a preview is selected, ensures conversations
    test the specific skills mentioned in that preview.

    Parameters
    ----------
    scenario_details : str
        Base scenario description for context.
    actor_prompt : str
        The actor prompt defining the AI character's role.
    example_conversation : Dict
        Golden conversation example containing scenario, actor_prompt, and conversation.
    selected_preview : Optional[Dict], default=None
        Selected preview with title, description, and skills_tested.

    Returns
    -------
    dict
        Dictionary containing:
        - method: Generation method used ("single_example_learning")
        - success: Whether generation succeeded
        - conversation_pairs: List of {"User": str, "AI": str} pairs
        - num_pairs: Number of conversation pairs generated
        - error: Error message if generation failed
    """

    # Build enhanced scenario if preview is provided
    if selected_preview:
        enhanced_scenario = f"""
        BASE CONTEXT: {scenario_details}

        SELECTED SCENARIO: {selected_preview.get("title", "")}
        {selected_preview.get("description", "")}

        CRITICAL SKILLS TO TEST IN CONVERSATIONS:
        {chr(10).join(f"- {skill}" for skill in selected_preview.get("skills_tested", []))}
        """
        working_scenario = enhanced_scenario

        # Preview-aware prompt
        ONE_SHOT_PROMPT = """
        Here is an example of a high-quality test conversation (for learning structure):

        EXAMPLE SCENARIO: {EXAMPLE_SCENARIO}
        EXAMPLE ACTOR: {EXAMPLE_ACTOR}
        EXAMPLE CONVERSATION: {EXAMPLE_CONVERSATION}

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        NOW generate a conversation for this SPECIFIC NEW scenario:

        NEW SCENARIO: {NEW_SCENARIO}
        NEW ACTOR: {NEW_ACTOR}

        CRITICAL ROLE ASSIGNMENT:
        - **AI** = The character described in NEW ACTOR prompt
        - **User** = The other party in the conversation

        CRITICAL INSTRUCTIONS:
        1. Follow the example's CONVERSATION FLOW and STRUCTURE
        2. BUT make 100% of the content specific to the NEW scenario above
        3. The conversation MUST test EACH of the "CRITICAL SKILLS" listed in NEW SCENARIO
        4. Create realistic dialogue that fits the SELECTED SCENARIO situation exactly
        5. The AI character must handle the SPECIFIC challenge described in the scenario
        6. Each conversation pair should demonstrate or test at least one of the critical skills
        7. Make the User's messages realistic for the specific situation (e.g., if scenario says "frustrated customer", User should BE frustrated)
        8. Generate 10 or more than 10 conversation pairs

        SKILL TESTING REQUIREMENTS:
        - Ensure conversations explicitly test the skills listed in "CRITICAL SKILLS TO TEST"
        - Don't just mention the skills - create situations that REQUIRE those skills
        - Example: If "conflict resolution" is a skill, User should present actual conflict

        Match the emotional tone and difficulty level to the new scenario description

        OUTPUT: JSON array with "User" and "AI" keys. No markdown or additional text.
        """
    else:
        # Original prompt (no preview)
        working_scenario = scenario_details
        ONE_SHOT_PROMPT = """
        Here is an example of a high-quality test conversation:

        EXAMPLE SCENARIO: {EXAMPLE_SCENARIO}
        EXAMPLE ACTOR: {EXAMPLE_ACTOR}
        EXAMPLE CONVERSATION: {EXAMPLE_CONVERSATION}

        Now generate a similar conversation for this new scenario:
        NEW SCENARIO: {NEW_SCENARIO}
        NEW ACTOR: {NEW_ACTOR}

        CRITICAL ROLE ASSIGNMENT:
        - **AI** = The character described in the NEW ACTOR prompt
        - **User** = The other party in the conversation

        INSTRUCTIONS:
        1. Study how the example conversation covers scenario details and tests behaviors
        2. The AI character must embody the role defined in NEW ACTOR prompt
        3. AI messages should be from the perspective of the character in NEW ACTOR
        4. User messages should be from the other party's perspective
        5. Generate 10 or more than 10 conversation pairs
        6. Follow similar structural principles (not exact content)
        7. Fully address YOUR new scenario's specific context
        8. Test YOUR new actor's defined behaviors
        9. Keep same structure: JSON array with "User" and "AI" keys

        Do not copy the example's specific content. Return ONLY the JSON array.
        """

    try:
        formatted_prompt = ONE_SHOT_PROMPT.format(
            EXAMPLE_SCENARIO=example_conversation.get("scenario", ""),
            EXAMPLE_ACTOR=example_conversation.get("actor_prompt", ""),
            EXAMPLE_CONVERSATION=example_conversation.get("conversation", ""),
            NEW_SCENARIO=working_scenario,
            NEW_ACTOR=actor_prompt,
        )

        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert at creating test conversations that match specific scenarios and test specific skills. Learn structure from examples but create content 100% specific to the new scenario. Always respond with valid JSON only. Use standard ASCII punctuation.",
                },
                {"role": "user", "content": formatted_prompt},
            ],
            temperature=0.6,
        )

        conversation_text = response.choices[0].message.content.strip()
        if conversation_text.startswith("```json"):
            conversation_text = conversation_text[7:]
        if conversation_text.startswith("```"):
            conversation_text = conversation_text[3:]
        if conversation_text.endswith("```"):
            conversation_text = conversation_text[:-3]

        conversation_pairs = json.loads(conversation_text.strip())
        return {
            "method": "single_example_learning",
            "success": True,
            "conversation_pairs": conversation_pairs,
            "num_pairs": len(conversation_pairs),
            "error": None,
        }
    except Exception as e:
        return {
            "method": "single_example_learning",
            "success": False,
            "conversation_pairs": [],
            "num_pairs": 0,
            "error": str(e),
        }
