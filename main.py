import os

import uvicorn

from app import app
from hirednow_self_serve.config.settings import get_settings


def main() -> None:
    settings = get_settings()

    # Ensure the temporary directory exists
    if not os.path.exists(settings.tmp_dir):
        # logger.info(f"Creating temporary directory: {settings.tmp_dir}")
        os.makedirs(settings.tmp_dir)

    """Run the FastAPI application using uvicorn."""
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "4000"))
    reload = os.getenv("DEV_MODE", "false").lower() in ("true", "1", "yes")
    uvicorn.run(app, host=host, port=port, reload=reload)


if __name__ == "__main__":
    main()
