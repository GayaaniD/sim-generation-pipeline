from openai import OpenAI
from dotenv import load_dotenv
from typing import Dict
import json

load_dotenv()

client = OpenAI()

# Prompt Generation : One-Shot Single Generation
def generatePrompt(scenario_details: str,example: Dict = None) -> dict:
    """
    One-Shot Single Generation
    Uses one high-quality example to guide prompt generation for new scenarios
    Generates both prompts in a single API call
    """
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
            NEW_SCENARIO=scenario_details
        )
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert Prompt generator who learns from examples to create high-quality prompts."},
                {"role": "user", "content": formatted_prompt}
            ],
            temperature=0.5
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
                "error": None
            }
        else:
            return {
                "method": "one_shot_single",
                "success": False,
                "actor_prompt": "",
                "critic_prompt": "",
                "error": "Could not parse response"
            }

    except Exception as e:
        return {
            "method": "one_shot_single",
            "success": False,
            "actor_prompt": "",
            "critic_prompt": "",
            "error": str(e)
        }

# Test Data Generation : Single Example Learning
def generateTestData(scenario_details: str, actor_prompt: str, example_conversation: Dict) -> dict:
    """
    Method 4: Single Example Learning
    Uses one high-quality example conversation to generate 10-pair test data
    """
    
    ONE_SHOT_PROMPT = """
    Here is an example of a high-quality test conversation:

    EXAMPLE SCENARIO: {EXAMPLE_SCENARIO}
    EXAMPLE ACTOR: {EXAMPLE_ACTOR}
    EXAMPLE CONVERSATION: {EXAMPLE_CONVERSATION}

    Now generate a similar conversation for this new scenario:
    NEW SCENARIO: {NEW_SCENARIO}
    NEW ACTOR: {NEW_ACTOR}

    CRITICAL ROLE ASSIGNMENT:
    - **AI** = The character described in the NEW ACTOR prompt (this is who the AI model will roleplay as)
    - **User** = The other party in the conversation (the person interacting with the AI character)

    INSTRUCTIONS:
    1. Study how the example conversation covers scenario details and tests behaviors
    2. The AI character must embody the role defined in NEW ACTOR prompt
    3. AI messages should be from the perspective of the character in NEW ACTOR
    4. User messages should be from the other party's perspective
    5. Generate exactly 10 conversation pairs (20 turns total)
    6. Follow similar structural principles (not exact content)
    7. Fully address YOUR new scenario's specific context
    8. Test YOUR new actor's defined behaviors
    9. Keep same structure used of test data in the example that means json array of objects with "User" and "AI" keys

    Do not copy the example's specific content and Must return ONLY the JSON array. No markdown or additional text.
    """
    
    try:
        formatted_prompt = ONE_SHOT_PROMPT.format(
            EXAMPLE_SCENARIO=example_conversation.get("scenario", ""),
            EXAMPLE_ACTOR=example_conversation.get("actor_prompt", ""),
            EXAMPLE_CONVERSATION=example_conversation.get("conversation", ""),
            NEW_SCENARIO=scenario_details,
            NEW_ACTOR=actor_prompt
        )
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert at learning from examples to create test conversations where AI plays the specified character role. Always respond with valid JSON only. Use standard ASCII punctuation: straight quotes (\") and regular apostrophes (') only. Do not use curly quotes, em dashes, or other Unicode characters."},
                {"role": "user", "content": formatted_prompt}
            ],
            temperature=0.6
        )
        
        conversation_text = response.choices[0].message.content.strip()
        # print("Raw Generated Test Data:", conversation_text)
        
        # Clean potential markdown
        if conversation_text.startswith('```json'):
            conversation_text = conversation_text[7:]
        if conversation_text.startswith('```'):
            conversation_text = conversation_text[3:]
        if conversation_text.endswith('```'):
            conversation_text = conversation_text[:-3]
        conversation_text = conversation_text.strip()
        
        conversation_pairs = json.loads(conversation_text)
        # print("Generated Test Data:", conversation_pairs)
        
        return {
            "method": "single_example_learning",
            "success": True,
            "conversation_pairs": conversation_pairs,
            "num_pairs": len(conversation_pairs),
            "error": None
        }
        
    except Exception as e:
        return {
            "method": "single_example_learning",
            "success": False,
            "conversation_pairs": [],
            "num_pairs": 0,
            "error": str(e)
        }
    