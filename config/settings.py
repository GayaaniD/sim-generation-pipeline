from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    pg_username: str
    pg_password: str
    pg_host: str
    pg_port: int
    pg_dbname: str

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore")

def get_settings():
    return Settings()
