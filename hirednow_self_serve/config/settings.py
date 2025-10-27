"""
Application settings management using Pydantic.

Loads configuration from environment variables and .env files
based on the ENVIRONMENT setting (local, dev, stg, prod).
"""

from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings

from environment import load_environment_file

# Call load_environment_file at the module level before defining Settings
env_file_path = load_environment_file()


class Settings(BaseSettings):
    """
    Application configuration settings.

    Attributes
    ----------
    environment : str
        Deployment environment (local, dev, stg, prod).
    app_name : str
        Application name identifier.
    app_version : str
        Application version string.
    tmp_dir : str
        Temporary files directory path.
    run_migrations_on_startup : bool
        Whether to run database migrations on startup.
    log_level : str
        Logging level (DEBUG, INFO, WARNING, ERROR).
    pg_host : str
        PostgreSQL database host.
    pg_port : int
        PostgreSQL database port.
    pg_dbname : str
        PostgreSQL database name.
    pg_username : Optional[str]
        PostgreSQL username.
    pg_password : Optional[str]
        PostgreSQL password.
    """

    # Environment
    environment: str = Field(default="dev")

    # General Application Settings
    app_name: str = Field(default="hirednow")
    app_version: str = Field(default=f"{app_name}.v1")
    tmp_dir: str = Field(default="tmp")
    run_migrations_on_startup: bool = Field(default=False)
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Primary PostgreSQL Database Configuration
    pg_host: str = Field(...)
    pg_port: int = Field(default=5432)
    pg_dbname: str = Field(...)
    pg_username: Optional[str] = Field(default=None)
    pg_password: Optional[str] = Field(default=None)

    class Config:
        env_file = env_file_path  # Use the dynamically loaded env_file

        # Allow extra fields in the environment variables
        extra = "allow"


def get_settings():
    """
    Get the application settings instance.

    Returns
    -------
    Settings
        Configured settings object with environment-specific values.
    """
    return Settings()
