import os

from dotenv import load_dotenv


def load_environment_file():
    """
    Dynamically chooses and loads the appropriate .env file based on the environment.

    Returns
    -------
    str
        The path of the loaded .env file.
    """
    # Default .env file
    env_file = ".env"
    load_dotenv(env_file)

    # Determine environment and set specific .env file
    environment = os.getenv("ENVIRONMENT", "local")  # Default to 'local'
    if environment == "local":
        env_file = ".env.local"
    elif environment == "dev":
        env_file = ".env.dev"
    elif environment == "stg":
        env_file = ".env.stg"
    elif environment == "prod":
        env_file = ".env.prod"
    elif environment == "test":
        env_file = ".env.test"
    else:
        raise ValueError(f"Invalid ENVIRONMENT: {environment}")

    print(f"Loading environment variables from: {environment}")

    # Load the environment-specific .env file
    load_dotenv(env_file)

    return env_file
