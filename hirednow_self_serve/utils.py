import json
from typing import Dict

from dotenv import load_dotenv
from openai import OpenAI

from hirednow_self_serve.config.logging import get_logger

load_dotenv()
client = OpenAI()

logger = get_logger(__name__)


# HELPER FUNCTIONS FOR EXTRACTING CHARACTERS INVOLVED IN THE SCENARIO
def extract_character_info(actor_prompt: str) -> Dict:
    """Extract character name and role from actor prompt using LLM"""

    logger.info("Extracting character information...")

    CHARACTER_EXTRACTION_PROMPT = f"""
    Extract the character name and role from this actor prompt.
    
    ACTOR PROMPT: {actor_prompt}
    
    Identify:
    1. The character's full name (first and last name if available)
    2. The character's professional role/title
    3. The company/organization they work for (if mentioned)
    
    Return the information as JSON:
    {{
        "character_name": "Full Name",
        "character_role": "Professional Title", 
        "company": "Company Name",
        "character_summary": "Brief description of who this character is"
    }}
    
    If any information is not clearly specified, use "Unknown" for that field.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert at extracting character information from prompts. Always respond with valid JSON only.",
                },
                {"role": "user", "content": CHARACTER_EXTRACTION_PROMPT},
            ],
            temperature=0.1,
        )

        extraction_text = response.choices[0].message.content.strip()
        if extraction_text.startswith("```json"):
            extraction_text = extraction_text[7:]
        if extraction_text.startswith("```"):
            extraction_text = extraction_text[3:]
        if extraction_text.endswith("```"):
            extraction_text = extraction_text[:-3]

        character_info = json.loads(extraction_text.strip())
        logger.info(f"Extracted character info: {character_info}")
        return {"success": True, "character_info": character_info, "error": None}
    except Exception as e:
        logger.error(f"Character extraction failed: {e}")
        return {
            "success": False,
            "character_info": {
                "character_name": "Character",
                "character_role": "Professional",
                "company": "Unknown",
                "character_summary": "AI Character",
            },
            "error": str(e),
        }
