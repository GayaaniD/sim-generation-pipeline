"""FastAPI application exposing the simulation pipeline with structured routing."""

import traceback
import uuid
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
from hirednow_self_serve.errors.base import BaseAPIException

configure_logging()
logger = get_logger("auto_sim_api")


def get_global_logger():
    """
    Get the global logger instance for the application.

    Returns
    -------
    structlog.BoundLogger
        The configured logger instance for the application.
    """
    return logger


settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize and teardown the application server.

    Handles application startup and shutdown lifecycle:
    - Runs Alembic migrations if configured
    - Initializes database connection pool
    - Cleans up resources on shutdown

    Parameters
    ----------
    app : FastAPI
        The FastAPI application instance.

    Yields
    ------
    None
        Yields control to the application during its lifetime.

    Raises
    ------
    Exception
        If Alembic migrations fail during startup.
    """
    logger = get_global_logger()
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
    """
    Global error handling middleware that catches all unhandled exceptions.

    Logs full details server-side but returns sanitized errors to clients.
    Generates unique error IDs for tracking and debugging.

    Parameters
    ----------
    request : Request
        The incoming HTTP request.
    call_next : Callable
        The next middleware or route handler in the chain.

    Returns
    -------
    Response
        The HTTP response, either from successful processing or error handling.
    """
    logger = get_global_logger()
    try:
        return await call_next(request)
    except BaseAPIException as e:
        # Handle custom application exceptions
        error_id = str(uuid.uuid4())

        # Log detailed error information server-side
        logger.error(
            "Application error occurred",
            error_id=error_id,
            error_type=type(e).__name__,
            message=e.message,
            status_code=e.status_code,
            details=e.details,
            path=request.url.path,
            method=request.method,
            exc_info=True,
        )

        # Return sanitized error to client
        return JSONResponse(
            status_code=e.status_code,
            content={
                "error_id": error_id,
                "message": e.message,
                "details": e.details,
            },
        )
    except Exception as e:
        # Handle unexpected exceptions
        error_id = str(uuid.uuid4())
        stack_trace = traceback.format_exc()

        # Log full details server-side only
        logger.error(
            "Unexpected server error occurred",
            error_id=error_id,
            error_type=type(e).__name__,
            error_message=str(e),
            path=request.url.path,
            method=request.method,
            exc_info=True,
        )
        logger.debug(f"Stack trace for error {error_id}:\n{stack_trace}")

        # Return generic error to client without exposing internals
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error_id": error_id,
                "message": "An internal server error occurred. Please contact support with the error ID.",
            },
        )


@app.get("/")
def read_root():
    """
    Root endpoint returning a simple welcome message.

    Returns
    -------
    dict
        A dictionary containing a welcome message.
    """
    return {"message": "Hello World"}


# Health check endpoint
@app.get("/health")
async def health_check():
    """
    Health check endpoint for monitoring application status.

    Returns
    -------
    Response
        HTTP 200 response indicating the application is healthy.
    """
    return Response(status_code=200)


# Include routers
app.include_router(api_router, prefix="/api")
