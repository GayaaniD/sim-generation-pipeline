"""FastAPI application exposing the simulation pipeline with structured routing."""

import logging

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette import status

from sim_router import router as simulations_router
from sim_router import runtime_error_handler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("auto_sim_api")
logger.info("Logging initialized")

# Initialize FastAPI application
app = FastAPI(
    title="Auto Simulation Creation API",
    description=("This API provides functionality for generating actor & critic prompts, test data, and evaluation results."),
    version="1.0.0",
    swagger_ui_parameters={
        "displayRequestDuration": True,
        "syntaxHighlight.theme": "obsidian",
    },
)

# Define allowed origins for CORS
origins = ["*"]

# Add CORS middleware to the application
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def error_handling_middleware(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:
        logger.exception("Unhandled exception while processing request")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Internal Server Error",
                "error": str(exc),
            },
        )


@app.get("/")
async def read_root():
    return {"message": "Auto Simulation Creation API"}


# Health check endpoint
@app.get("/health")
async def health_check():
    return Response(status_code=200)


# Include routers
app.include_router(simulations_router, prefix="/api")
app.add_exception_handler(RuntimeError, runtime_error_handler)

if __name__ == "__main__":  # pragma: no cover - manual execution helper
    uvicorn.run("app:app", host="0.0.0.0", port=4000, reload=True)
