"""FastAPI application exposing the simulation pipeline with structured routing."""

import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from alembic.command import upgrade as alembic_upgrade
from alembic.config import Config as AlembicConfig
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette import status

from hirednow_self_serve.api.v1.api import api_router
from hirednow_self_serve.config.logging import configure_logging, get_logger
from hirednow_self_serve.config.settings import get_settings
from hirednow_self_serve.db.database import DatabasePool

configure_logging()
logger = get_logger("auto_sim_api")


def get_global_logger():
    return logger


settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger = get_global_logger()
    """Initialize and teardown the application server."""
    # Run Alembic migrations during the startup phase
    if settings.run_migrations_on_startup:
        alembic_ini_path = (Path(__file__).parent / "alembic.ini").as_posix()

        alembic_cfg = AlembicConfig(
            str(alembic_ini_path),
            attributes={"configure_logger": False},
        )

        logger.info("Attempting to run alembic migrations on startup...")
        try:
            alembic_upgrade(alembic_cfg, "head")
        except Exception as e:
            logger.error(f"Alembic migrations failed on startup due to exception: {e}")
            logger.debug("Exception details:", exc_info=True)
            raise

        else:
            logger.info("Successfully upgraded alembic migrations to the latest version.")

        logger.info("Alembic migrations completed. Continuing with app startup.")

    # Create a database connection pool
    await DatabasePool.setup(logger=logger)

    yield

    # Close the database connection pool on shutdown
    await DatabasePool.teardown()


# Initialize FastAPI application
app = FastAPI(
    title="Auto Simulation Creation API",
    description=("This API provides functionality for generating actor & critic prompts, test data, and evaluation results."),
    version="1.0.0",
    swagger_ui_parameters={
        "displayRequestDuration": True,
        "syntaxHighlight.theme": "obsidian",
    },
    lifespan=lifespan,
)

# Define allowed origins for CORS
origins = ["*"]

# Add CORS middleware to the application
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def error_handling_middleware(request: Request, call_next):
    logger = get_global_logger()
    try:
        return await call_next(request)
    except Exception as e:
        # Capture the stack trace
        stack_trace = traceback.format_exc()

        # Log the error and the stack trace in JSON format
        logger.error(f"Internal server error occurred: {str(e)}", exc_info=True)
        logger.error(f"Stack trace:\n{stack_trace}")

        # Return a JSON response with the stack trace
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Internal Server Error",
                "error": str(e),
                "trace": stack_trace,
            },
        )


@app.get("/")
def read_root():
    return {"message": "Hello World"}


# Health check endpoint
@app.get("/health")
async def health_check():
    return Response(status_code=200)


# Include routers
app.include_router(api_router, prefix="/api")
