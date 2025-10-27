"""
Chat-based simulation refinement using conversational feedback
Simple one-shot refinement with single LLM call
"""

import json
from datetime import datetime
from typing import Dict

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.utils.llm_client import create_chat_completion

logger = get_logger(__name__)


async def execute_chat_refinement(simulation_id: str, user_feedback: str, current_simulation: Dict) -> Dict:
    """
    Execute chat-based refinement with a single LLM call.

    Applies user feedback to refine simulation components in a single
    pass without iterative evaluation. Suitable for targeted user
    requests and quick adjustments.

    Parameters
    ----------
    simulation_id : str
        ID of simulation to refine.
    user_feedback : str
        User's refinement request in natural language.
    current_simulation : Dict
        Current simulation state from database containing scenario,
        actor_prompt, critic_prompt, test_data, and selected_preview.

    Returns
    -------
    Dict
        Dictionary containing:
        - success: Whether refinement succeeded
        - updated_simulation: Refined simulation components
        - changes_made: Detailed description of changes
        - error: Error message if refinement failed
    """

    logger.info(f"Starting chat refinement for {simulation_id}")

    # Extract simulation components
    scenario_details = current_simulation.get("scenario", "")
    selected_preview = current_simulation.get("selected_preview")
    actor_prompt = current_simulation.get("actor_prompt", "")
    critic_prompt = current_simulation.get("critic_prompt", "")
    test_data = current_simulation.get("test_data", [])

    # Build preview context if available
    preview_context = ""
    if selected_preview:
        if isinstance(selected_preview, str):
            selected_preview = json.loads(selected_preview)
        preview_context = f"""
        PREVIEW CONTEXT (for reference):
        Title: {selected_preview.get("title", "")}
        Description: {selected_preview.get("description", "")}
        Skills to Test: {", ".join(selected_preview.get("skills_tested", []))}
        """

    REFINEMENT_PROMPT = f"""
        You are an expert simulation refinement assistant. You will receive a complete simulation and user feedback, then return an improved version.

        CURRENT SIMULATION :
        SCENARIO DETAILS:
        {scenario_details}

        {preview_context}

        ACTOR PROMPT:
        {actor_prompt}

        CRITIC PROMPT:
        {critic_prompt}

        TEST DATA (10 conversation pairs):
        {json.dumps(test_data, indent=2)}


        USER FEEDBACK:
        "{user_feedback}"


        YOUR TASK
        1. **Analyze the user feedback** to understand what they want changed
        2. **Determine which components need modification**: actor_prompt, critic_prompt, test_data, or if user feedback is common one without specificly mentioning any component, need to analyze and decide which components to change and which to keep from your expertise
        3. **Refine the necessary components** based on the feedback
        4. **Keep unchanged components exactly as they are**
        5. **Maintain overall quality and consistency**

        IMPORTANT RULES:
        - Only modify what the user asks for
        - If feedback is vague, make reasonable improvements
        - Maintain character consistency
        - Preserve what's working well
        - If feedback doesn't require changes to a component, return it unchanged

        Return your response as JSON in this EXACT format:

        {{
            "actor_prompt": "the refined or original actor prompt",
            "critic_prompt": "the refined or original critic prompt",
            "test_data": [
                {{"User": "...", "AI": "..."}},
            ],
            "changes_made": {{
                "components_modified": ["list of what you changed: actor_prompt, critic_prompt, test_data", "all/none if nothing changed"],
                "change_summary": "brief description of what you changed and why",
                "specific_changes": {{
                    "actor_prompt": "what changed in actor or 'no changes'",
                    "critic_prompt": "what changed in critic or 'no changes'",
                    "test_data": "what changed in test data or 'no changes'"
                }}
            }}
        }}

        CRITICAL: Return ONLY valid JSON. Use straight quotes (") only, no curly quotes or special characters.
        """

    try:
        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": """You are an expert simulation refinement assistant. 
You analyze user feedback and intelligently update simulation components.
Always return valid JSON only with proper formatting and ASCII punctuation.""",
                },
                {"role": "user", "content": REFINEMENT_PROMPT},
            ],
            temperature=0.4,
        )

        refinement_text = response.choices[0].message.content.strip()
        # Clean JSON
        if refinement_text.startswith("```json"):
            refinement_text = refinement_text[7:]
        if refinement_text.startswith("```"):
            refinement_text = refinement_text[3:]
        if refinement_text.endswith("```"):
            refinement_text = refinement_text[:-3]

        refinement_result = json.loads(refinement_text.strip())

        # Build updated simulation
        updated_simulation = current_simulation.copy()
        updated_simulation["actor_prompt"] = refinement_result["actor_prompt"]
        updated_simulation["critic_prompt"] = refinement_result["critic_prompt"]
        updated_simulation["test_data"] = refinement_result["test_data"]
        updated_simulation["updated_at"] = datetime.now().isoformat()

        changes_made = refinement_result["changes_made"]

        logger.info(f"Chat refinement completed. Modified: {changes_made['components_modified']}")

        return {
            "success": True,
            "updated_simulation": updated_simulation,
            "changes_made": changes_made,
            "error": None,
        }

    except json.JSONDecodeError as e:
        logger.exception("Failed to parse refinement JSON")
        return {
            "success": False,
            "updated_simulation": None,
            "changes_made": {},
            "error": f"JSON parsing error: {str(e)}",
        }
    except Exception as e:
        logger.exception("Chat refinement failed")
        return {
            "success": False,
            "updated_simulation": None,
            "changes_made": {},
            "error": str(e),
        }
