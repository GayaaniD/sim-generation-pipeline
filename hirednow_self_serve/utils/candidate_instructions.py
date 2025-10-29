"""
Utilities for generating candidate preview instructions using OpenAI.

Provides an async helper that reuses the shared LLM client, ensuring the rest
of the codebase can await instruction generation without blocking the event
loop.
"""

from __future__ import annotations

from typing import Dict

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.config.settings import get_settings
from hirednow_self_serve.utils.llm_client import create_chat_completion

logger = get_logger(__name__)


def _build_prompt(scenario_details: str, preview: Dict[str, Any]) -> str:
    skills = preview.get("skills_tested") or []
    skills_text = ", ".join(skills) if skills else "No specific skills provided"
    description = preview.get("description", "") or scenario_details
    title = preview.get("title", "Untitled Scenario")

    prompt = f"""
You write concise facilitator instructions for reviewers of machine learning configuration previews.

Context to summarize:
- Scenario baseline: {scenario_details}
- Preview title: {title}
- Preview description: {description}
- Skills emphasised: {skills_text}

Write 2 sentences (max 3) that describe:
1. The scenario premise and roles.
2. How a reviewer should interact with the ML configuration during evaluation.

Respond with plain text only (no bullets, headings, or markdown).
"""
    return prompt.strip()


def _fallback_instructions(scenario_details: str, preview: Dict[str, Any]) -> str:
    title = preview.get("title") or "the scenario"
    description = (preview.get("description") or scenario_details).strip()
    skills = preview.get("skills_tested") or []
    if skills:
        limited_skills = ", ".join(skills[:3])
        skills_sentence = f"Use the ML configuration to surface guidance that keeps responses aligned with {limited_skills}."
    else:
        skills_sentence = "Use the ML configuration to keep responses grounded in the scenario goals."
    return f"You are reviewing the '{title}' preview where participants work through {description}. {skills_sentence}"


async def generate_candidate_instructions(scenario_details: str, preview: Dict[str, Any]) -> str:
    """
    Generate candidate instructions for a preview using the shared OpenAI client.

    Falls back to a deterministic string when the LLM request fails.
    """

    settings = get_settings()
    prompt = _build_prompt(scenario_details, preview)

    try:
        response = await create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You craft concise facilitator instructions to help reviewers evaluate ML configuration previews. "
                        "Respond with two or three plain-text sentences without markdown."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            model=settings.llm_model,
            temperature=settings.candidate_instructions_temperature,
            max_tokens=256,
        )
    except Exception:
        logger.exception("Failed to generate candidate instructions with OpenAI; using fallback instructions")
        return _fallback_instructions(scenario_details, preview)

    candidate_instructions = (response.choices[0].message.content or "").strip()
    if not candidate_instructions:
        logger.warning("OpenAI returned empty candidate instructions; using fallback")
        return _fallback_instructions(scenario_details, preview)

    return candidate_instructions
