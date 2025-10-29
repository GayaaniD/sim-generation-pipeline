"""Utilities for refining stored scenario previews via LLM assistance."""

import json
from typing import Any, Dict

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.utils.llm_client import create_chat_completion

logger = get_logger(__name__)


async def execute_preview_refinement(
    preview_id: str,
    scenario_details: str,
    current_preview: Dict[str, Any],
    user_feedback: str,
) -> Dict[str, Any]:
    """Apply user feedback to refine a preview in place."""

    logger.info("Starting preview refinement", preview_id=preview_id)

    title = current_preview.get("title", "")
    description = current_preview.get("description", "")
    skills = current_preview.get("skills_tested", []) or []

    formatted_skills = ", ".join(skills)

    prompt = f"""
You are assisting with refining a simulation preview based on new feedback. Work with the existing preview and update only what is necessary.

SCENARIO CONTEXT:
{scenario_details}

CURRENT PREVIEW:
Title: {title}
Description: {description}
Skills Tested: {formatted_skills}

USER FEEDBACK:
"{user_feedback}"

RESPOND WITH VALID JSON ONLY using this schema:
{{
  "preview": {{
    "title": "updated or original title",
    "description": "updated or original description",
    "skills_tested": ["list", "of", "skills"]
  }},
  "changes_made": {{
    "fields_modified": ["title", "description", "skills_tested"],
    "change_summary": "short explanation of what changed and why"
  }}
}}

Rules:
- Keep the tone professional and actionable.
- Only change fields that need an update; reuse existing values otherwise.
- The skills array must contain at least one skill.
- Use ASCII characters only.
"""

    try:
        response = await create_chat_completion(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You refine simulation previews based on user feedback. "
                        "Always return compact, valid JSON following the requested schema and ASCII characters only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )

        refinement_text = response.choices[0].message.content.strip()

        if refinement_text.startswith("```json"):
            refinement_text = refinement_text[7:]
        if refinement_text.startswith("```"):
            refinement_text = refinement_text[3:]
        if refinement_text.endswith("```"):
            refinement_text = refinement_text[:-3]

        refinement_result = json.loads(refinement_text.strip())

        preview_payload = refinement_result.get("preview", {})
        if not isinstance(preview_payload, dict):
            raise ValueError("Preview payload missing from refinement response")

        preview_payload.setdefault("title", title)
        preview_payload.setdefault("description", description)
        preview_payload.setdefault("skills_tested", skills)
        preview_payload["skills_tested"] = [str(skill).strip() for skill in preview_payload.get("skills_tested", []) if str(skill).strip()]

        if not preview_payload["skills_tested"]:
            raise ValueError("Refined preview must include at least one skill")

        preview_payload["preview_id"] = preview_id

        changes_made = refinement_result.get("changes_made", {})

        logger.info("Preview refinement completed", preview_id=preview_id, fields_modified=changes_made.get("fields_modified"))

        return {
            "success": True,
            "preview": preview_payload,
            "changes_made": changes_made,
            "error": None,
        }

    except json.JSONDecodeError as exc:
        logger.exception("Failed to parse preview refinement JSON")
        return {
            "success": False,
            "preview": None,
            "changes_made": {},
            "error": f"JSON parsing error: {str(exc)}",
        }
    except Exception as exc:  # pragma: no cover - error path logged for visibility
        logger.exception("Preview refinement failed")
        return {
            "success": False,
            "preview": None,
            "changes_made": {},
            "error": str(exc),
        }
