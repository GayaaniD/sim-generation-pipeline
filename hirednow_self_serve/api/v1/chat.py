"""Chat session wrapper endpoints."""

from __future__ import annotations

from typing import Any, Dict, List
from uuid import UUID

from fastapi import APIRouter, Path
from pydantic import BaseModel, Field

from hirednow_self_serve.services.chat_sessions import (
    end_chat_session,
    fetch_chat_session_history,
    predict_next_user_message_for_session,
    send_chat_message,
    start_chat_session,
)

router = APIRouter(tags=["chat"])


class StartSessionRequest(BaseModel):
    """Request body for starting a chat session."""

    session_id: UUID = Field(..., description="Unique identifier for the chat session.")
    diorama_id: UUID = Field(..., description="Identifier of the diorama used for the session.")


class SessionIDRequest(BaseModel):
    """Request body containing only a session identifier."""

    session_id: UUID = Field(..., description="Unique identifier for the chat session.")


class ChatMessageRequest(BaseModel):
    """Request body for sending a message to an existing session."""

    session_id: UUID = Field(..., description="Chat session identifier.")
    message: str = Field(..., min_length=1, description="Message content directed to the agent.")


class PredictUserResponse(BaseModel):
    """Response payload for predicted user message."""

    predicted_response: str = Field(..., description="Predicted next user message.")
    topics: List[str] = Field(default_factory=list, description="Key topics extracted from recent conversation turns.")


@router.post(
    "/start-session",
    status_code=201,
    summary="Start a chat session in the ML service",
)
async def start_session_endpoint(payload: StartSessionRequest) -> Dict[str, Any]:
    """Create a chat session by delegating to the ML service."""

    return await start_chat_session(payload.session_id, payload.diorama_id)


@router.post(
    "/end-session",
    summary="End a chat session in the ML service",
)
async def end_session_endpoint(payload: SessionIDRequest) -> Dict[str, Any]:
    """Terminate a chat session via the ML service."""

    return await end_chat_session(payload.session_id)


@router.post(
    "/chat",
    summary="Send a chat message through the ML service",
)
async def chat_with_session_endpoint(payload: ChatMessageRequest) -> Dict[str, Any]:
    """Forward a message to the ML service within an existing session."""

    return await send_chat_message(payload.session_id, payload.message)


@router.get(
    "/session/{session_id}/history",
    summary="Fetch chat session history from the ML service",
)
async def chat_session_history_endpoint(
    session_id: UUID = Path(..., description="Chat session identifier whose history should be returned."),
) -> Dict[str, Any]:
    """Retrieve chat session history."""

    return await fetch_chat_session_history(session_id)


@router.post(
    "/auto-respond",
    response_model=PredictUserResponse,
    summary="Predict the user's next reply without calling the ML service",
)
async def predict_user_response_endpoint(payload: SessionIDRequest) -> PredictUserResponse:
    """Generate a heuristic next user reply."""

    service_result = await predict_next_user_message_for_session(payload.session_id)
    return PredictUserResponse(**service_result)
