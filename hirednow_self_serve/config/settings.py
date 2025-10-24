from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings

from environment import load_environment_file

# Call load_environment_file at the module level before defining Settings
env_file_path = load_environment_file()


class Settings(BaseSettings):
    # Environment
    environment: str = Field(...)

    # General Application Settings
    app_name: str = Field(default="hirednow")
    app_version: str = Field(default=f"{app_name}.v1")
    tmp_dir: str = Field(default="tmp")
    run_migrations_on_startup: bool = Field(default=False)
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Primary PostgreSQL Database Configuration
    pg_host: str = Field(...)
    pg_port: int = Field(...)
    pg_dbname: str = Field(...)
    pg_username: Optional[str] = Field(default=None)
    pg_password: Optional[str] = Field(default=None)

    class Config:
        env_file = env_file_path  # Use the dynamically loaded env_file

        # Allow extra fields in the environment variables
        extra = "allow"


def get_settings():
    return Settings()
