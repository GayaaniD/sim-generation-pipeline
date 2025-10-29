"""Service helpers that wrap ML chat session endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

import httpx

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.config.settings import get_settings
from hirednow_self_serve.errors.base import BaseAPIException

logger = get_logger(__name__)


async def _request_ml_chat_api(
    method: str,
    endpoint: str,
    *,
    payload: Optional[Dict[str, Any]] = None,
    operation: str,
) -> Dict[str, Any]:
    """
    Execute an HTTP request against the ML chat API and normalize the response.

    Parameters
    ----------
    method : str
        HTTP verb to execute (GET, POST, etc.).
    endpoint : str
        Endpoint path appended to the ML API base URL.
    payload : dict[str, Any] | None
        Optional JSON payload to include in the request.
    operation : str
        Human readable description of the operation for logging/error messages.

    Returns
    -------
    dict[str, Any]
        Parsed JSON payload from the ML chat API. Empty dict when the response body is empty.

    Raises
    ------
    BaseAPIException
        Raised when the ML chat API returns a non-2xx status or the request fails.
    """
    settings = get_settings()
    base_url = settings.ml_api_base_url.rstrip("/")
    timeout_seconds = settings.api_request_timeout_seconds
    url = f"{base_url}{endpoint}"

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        try:
            response = await client.request(method, url, json=payload)
        except httpx.HTTPError as exc:  # pragma: no cover - network failures are difficult to simulate deterministically
            logger.exception("ML chat API request failed", operation=operation, endpoint=endpoint)
            raise BaseAPIException(
                f"{operation} failed",
                status_code=502,
                details={"endpoint": endpoint, "error": str(exc)},
            ) from exc

    if 200 <= response.status_code < 300:
        body = _parse_response_body(response)
        logger.debug("ML chat API request succeeded", operation=operation, endpoint=endpoint, status_code=response.status_code)
        return body

    error_payload = _parse_response_body(response)
    logger.error(
        "ML chat API request returned error",
        operation=operation,
        endpoint=endpoint,
        status_code=response.status_code,
        response=error_payload,
    )
    raise BaseAPIException(
        f"{operation} failed",
        status_code=response.status_code,
        details={
            "endpoint": endpoint,
            "status_code": response.status_code,
            "response": error_payload,
        },
    )


def _parse_response_body(response: httpx.Response) -> Dict[str, Any]:
    """
    Safely parse a response body, returning a dict for downstream consumers.

    Parameters
    ----------
    response : httpx.Response
        HTTP response from the ML chat API.

    Returns
    -------
    dict[str, Any]
        JSON-decoded response body or a fallback container when the payload is empty/non-JSON.
    """
    if not response.content:
        return {}

    try:
        parsed = response.json()
    except ValueError:
        return {"raw_response": response.text}

    if isinstance(parsed, dict):
        return parsed

    # Wrap non-dict JSON payloads (lists, primitives) for consistency.
    return {"data": parsed}


async def start_chat_session(session_id: UUID, diorama_id: UUID) -> Dict[str, Any]:
    """
    Start a chat session in the ML service.

    Parameters
    ----------
    session_id : UUID
        Unique identifier for the chat session.
    diorama_id : UUID
        Identifier linking the session to a diorama configuration.
    """
    payload = {"session_id": str(session_id), "diorama_id": str(diorama_id)}
    return await _request_ml_chat_api(
        "POST",
        "/api/chat/start-session",
        payload=payload,
        operation="Start chat session",
    )


async def end_chat_session(session_id: UUID) -> Dict[str, Any]:
    """
    End a chat session in the ML service.

    Parameters
    ----------
    session_id : UUID
        Unique identifier for the chat session to terminate.
    """
    payload = {"session_id": str(session_id)}
    return await _request_ml_chat_api(
        "POST",
        "/api/chat/end-session",
        payload=payload,
        operation="End chat session",
    )


async def send_chat_message(session_id: UUID, message: str) -> Dict[str, Any]:
    """
    Relay a chat message to the ML service for the given session.

    Parameters
    ----------
    session_id : UUID
        Chat session identifier.
    message : str
        Message content to send to the agent.
    """
    payload = {"session_id": str(session_id), "message": message}
    return await _request_ml_chat_api(
        "POST",
        "/api/chat/chat",
        payload=payload,
        operation="Send chat message",
    )


async def fetch_chat_session_history(session_id: UUID) -> Dict[str, Any]:
    """
    Retrieve chat history for a session from the ML service.

    Parameters
    ----------
    session_id : UUID
        Chat session identifier whose history should be fetched.
    """
    endpoint = f"/api/chat/session/{session_id}/history"
    return await _request_ml_chat_api(
        "GET",
        endpoint,
        operation="Fetch chat session history",
    )


async def predict_next_user_message_for_session(session_id: UUID) -> Dict[str, Any]:
    """
    Predict the next user message by fetching current conversation history.

    Parameters
    ----------
    session_id : UUID
        Chat session identifier whose conversation is analyzed.
    """
    history = await fetch_chat_session_history(session_id)
    messages = _normalize_history_messages(history)
    return predict_next_user_message(messages)


def predict_next_user_message(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Generate a lightweight prediction of the user's next reply.

    Uses simple heuristics to analyze recent assistant turns and surface
    a plausible response without invoking external services.
    """
    if not messages:
        return {
            "predicted_response": "Appreciate the update. I'll review this and follow up shortly.",
            "topics": [],
        }

    normalized_messages = [message for message in messages if message.get("content")]

    last_assistant = next((msg for msg in reversed(normalized_messages) if msg.get("role") == "assistant"), None)
    last_user = next((msg for msg in reversed(normalized_messages) if msg.get("role") == "user"), None)

    topics = _extract_topics_from_messages(normalized_messages[-6:])

    if last_assistant:
        response = _compose_response(last_assistant.get("content", ""), topics, last_user)
    elif last_user:
        response = _build_follow_up(last_user.get("content", ""), topics)
    else:
        response = "Appreciate the update. I'll review this and follow up shortly."

    return {"predicted_response": response, "topics": topics}


def _normalize_history_messages(history: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Extract a list of conversation messages from history payloads with varied shapes.
    """
    if not isinstance(history, dict):
        return []

    candidates: Optional[List[Any]] = None

    if isinstance(history.get("messages"), list):
        candidates = history["messages"]
    elif isinstance(history.get("history"), dict) and isinstance(history["history"].get("messages"), list):
        candidates = history["history"]["messages"]
    elif isinstance(history.get("data"), dict):
        data_section = history["data"]
        if isinstance(data_section.get("messages"), list):
            candidates = data_section["messages"]
    elif isinstance(history.get("data"), list):
        data_list = history["data"]
        if data_list and isinstance(data_list[0], dict) and isinstance(data_list[0].get("messages"), list):
            candidates = data_list[0]["messages"]

    if candidates is None:
        return []

    normalized: List[Dict[str, str]] = []
    for message in candidates:
        if not isinstance(message, dict):
            continue

        content = (
            message.get("content")
            or message.get("text")
            or message.get("body")
            or message.get("message")
        )
        role = (
            message.get("role")
            or message.get("speaker")
            or message.get("sender")
            or message.get("from")
        )

        if not content or not isinstance(content, str):
            continue
        if not role or not isinstance(role, str):
            continue

        role_lower = role.lower()
        if role_lower in {"assistant", "ai", "agent", "bot", "system"}:
            normalized_role = "assistant"
        elif role_lower in {"user", "human", "candidate", "customer", "person"}:
            normalized_role = "user"
        else:
            normalized_role = role_lower

        normalized.append({"role": normalized_role, "content": content})

    return normalized


def _extract_topics_from_messages(messages: List[Dict[str, str]]) -> List[str]:
    stopwords = {
        "the",
        "and",
        "that",
        "with",
        "have",
        "your",
        "about",
        "this",
        "will",
        "from",
        "been",
        "there",
        "would",
        "could",
        "should",
        "what",
        "when",
        "where",
        "which",
        "their",
        "into",
        "using",
        "take",
        "each",
        "more",
        "some",
        "only",
        "very",
        "like",
        "just",
        "also",
    }
    topics: List[str] = []
    for message in messages:
        words = message.get("content", "")
        if not words:
            continue
        for word in words.replace("\n", " ").split(" "):
            cleaned = "".join(ch for ch in word if ch.isalnum())
            if len(cleaned) < 4:
                continue
            lower = cleaned.lower()
            if lower in stopwords:
                continue
            if cleaned in topics:
                continue
            topics.append(cleaned)
            if len(topics) >= 3:
                return topics
    return topics


def _compose_response(last_assistant_content: str, topics: List[str], last_user: Optional[Dict[str, str]]) -> str:
    snippet = _shorten(last_assistant_content, limit=120)
    if last_assistant_content.strip().endswith("?"):
        prefix = "Great question"
    else:
        prefix = "Thanks for the update"

    if topics:
        topic_phrase = ", ".join(topics[:2])
        prefix = f"{prefix} on {topic_phrase}"

    acknowledgment = f"{prefix}. "
    user_follow_up = ""
    if last_user and last_user.get("content"):
        previous_user_snippet = _shorten(last_user.get("content", ""), limit=90)
        if previous_user_snippet:
            user_follow_up = f'Building on what I mentioned earlier - "{previous_user_snippet}" - '

    action = "I'll pull together my notes and share next steps shortly."
    if snippet:
        if last_assistant_content.strip().endswith("?"):
            action = f"Here's my quick take: {snippet}"
        else:
            action = f'I\'ll review the details you shared - "{snippet}" - and keep things moving.'

    return f"{acknowledgment}{user_follow_up}{action}"


def _build_follow_up(last_user_content: str, topics: List[str]) -> str:
    prefix = "Following up on my last point"
    if topics:
        prefix = f"Following up on {topics[0]}"
    user_snippet = _shorten(last_user_content, limit=90)
    body = user_snippet if user_snippet else "the previous update"

    return f"{prefix}, I'd like to clarify that {body}. Let me know if you need anything else in the meantime."


def _shorten(text: str, *, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned

    truncated = cleaned[:limit].rstrip()
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated + "..."
