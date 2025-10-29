"""
API v1 router aggregation.

Aggregates all v1 API routers and provides a single entry point
for the versioned API endpoints.
"""

from fastapi import APIRouter

from hirednow_self_serve.api.v1 import chat, previews

api_router = APIRouter()

api_router.include_router(previews.router, prefix="/previews", tags=["build"])
api_router.include_router(chat.router, prefix="/chat", tags=["chat"])
