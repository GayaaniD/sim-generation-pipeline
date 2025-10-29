"""
Application entry point for the FastAPI simulation creation service.

Configures and starts the uvicorn server with environment-specific settings.
"""

import os

import uvicorn

from app import app
from hirednow_self_serve.config.settings import get_settings
from reset import reset_schema


def main() -> None:
    """
    Run the FastAPI application using uvicorn.

    Initializes the temporary directory and starts the uvicorn server
    with configuration from environment variables:
    - HOST: Server host address (default: 0.0.0.0)
    - PORT: Server port (default: 4000)
    - DEV_MODE: Enable hot reload for development (default: false)

    Returns
    -------
    None
    """
    settings = get_settings()

    # Ensure the temporary directory exists
    if not os.path.exists(settings.tmp_dir):
        # logger.info(f"Creating temporary directory: {settings.tmp_dir}")
        os.makedirs(settings.tmp_dir)

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "4000"))
    reload = os.getenv("DEV_MODE", "false").lower() in ("true", "1", "yes")

    reset_schema()
    uvicorn.run(app, host=host, port=port, reload=reload)


if __name__ == "__main__":
    main()
