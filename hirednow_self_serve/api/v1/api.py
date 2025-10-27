from fastapi import APIRouter

from hirednow_self_serve.api.v1 import sim

api_router = APIRouter()

api_router.include_router(sim.router, prefix="/simulations", tags=["simulations"])
