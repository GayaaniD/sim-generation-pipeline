"""Helpers for interacting with the external ML API service."""

from __future__ import annotations

import httpx

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.config.settings import get_settings
from hirednow_self_serve.errors.base import BaseAPIException

logger = get_logger(__name__)


async def create_diorama(preview_id: str, name: str) -> None:
    """
    Create a diorama in the ML API service using the preview identifier.

    Parameters
    ----------
    preview_id : str
        Identifier that maps to the ML config (mirrors preview IDs locally).
    name : str
        Human readable name for the diorama; falls back to the preview ID when empty.
    """
    settings = get_settings()
    base_url = settings.ml_api_base_url.rstrip("/")
    timeout_seconds = settings.api_request_timeout_seconds
    payload = {"name": name or preview_id}
    url = f"{base_url}/api/diorama/{preview_id}/create"

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        try:
            response = await client.post(url, json=payload)
        except httpx.HTTPError as exc:
            logger.exception("ML API diorama creation request failed", preview_id=preview_id)
            raise BaseAPIException(
                "Failed to create diorama in ML API",
                status_code=502,
                details={"preview_id": preview_id, "error": str(exc)},
            ) from exc

    if response.status_code in (200, 201):
        logger.debug("Created diorama in ML API", preview_id=preview_id)
        return

    if response.status_code == 409:
        logger.info("Diorama already exists in ML API", preview_id=preview_id)
        return

    logger.error(
        "ML API diorama creation returned unexpected status",
        preview_id=preview_id,
        status_code=response.status_code,
        response_text=response.text,
    )
    raise BaseAPIException(
        "ML API diorama creation failed",
        status_code=502,
        details={
            "preview_id": preview_id,
            "status_code": response.status_code,
            "response": response.text,
        },
    )


async def update_diorama_inputs(ml_config_id: str, actor_prompt: str, critic_prompt: str) -> None:
    """
    Update the actor and critic system prompts for a diorama.

    Parameters
    ----------
    ml_config_id : str
        Identifier of the ML config (same as preview ID).
    actor_prompt : str
        Prompt content that powers the actor agent.
    critic_prompt : str
        Prompt content for the critic agent.
    """
    settings = get_settings()
    base_url = settings.ml_api_base_url.rstrip("/")
    timeout_seconds = settings.api_request_timeout_seconds
    url = f"{base_url}/api/diorama/{ml_config_id}/code/inputs"
    payload = {
        "updated_inputs": {
            "actor_1": {"system_prompt": actor_prompt},
            "critic_1": {"system_prompt": critic_prompt},
        }
    }

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        try:
            response = await client.put(url, json=payload)
        except httpx.HTTPError as exc:
            logger.exception("ML API diorama inputs update request failed", ml_config_id=ml_config_id)
            raise BaseAPIException(
                "Failed to update diorama inputs in ML API",
                status_code=502,
                details={"ml_config_id": ml_config_id, "error": str(exc)},
            ) from exc

    if response.status_code in (200, 204):
        logger.debug("Updated ML API diorama inputs", ml_config_id=ml_config_id)
        return

    logger.error(
        "ML API diorama inputs update returned unexpected status",
        ml_config_id=ml_config_id,
        status_code=response.status_code,
        response_text=response.text,
    )
    raise BaseAPIException(
        "ML API diorama inputs update failed",
        status_code=502,
        details={
            "ml_config_id": ml_config_id,
            "status_code": response.status_code,
            "response": response.text,
        },
    )
