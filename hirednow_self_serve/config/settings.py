"""
Application settings management using Pydantic.

Loads configuration from environment variables and .env files
based on the ENVIRONMENT setting (local, dev, stg, prod).
"""

from typing import Dict, List, Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings

from environment import load_environment_file

# Call load_environment_file at the module level before defining Settings
env_file_path = load_environment_file()


class Settings(BaseSettings):
    """
    Application configuration settings with typed defaults.

    Values can be overridden via environment variables using the aliases defined
    for each field. This centralizes what used to live in constants.py.
    """

    # Environment
    environment: str = Field(default="dev")

    # General Application Settings
    app_name: str = Field(default="hirednow")
    app_version: str = Field(default="hirednow.v1")
    tmp_dir: str = Field(default="tmp")
    run_migrations_on_startup: bool = Field(default=False)
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Primary PostgreSQL Database Configuration
    pg_host: str = Field(...)
    pg_port: int = Field(default=5432)
    pg_dbname: str = Field(...)
    pg_username: Optional[str] = Field(default=None)
    pg_password: Optional[str] = Field(default=None)

    # LLM Configuration
    llm_model: str = Field(default="gpt-4o", alias="LLM_MODEL")
    temperature_preview_low: float = Field(default=0.5, alias="TEMPERATURE_PREVIEW_LOW")
    temperature_preview_med: float = Field(default=0.7, alias="TEMPERATURE_PREVIEW_MED")
    temperature_preview_high: float = Field(default=0.9, alias="TEMPERATURE_PREVIEW_HIGH")
    temperature_generation: float = Field(default=0.6, alias="TEMPERATURE_GENERATION")
    temperature_evaluation: float = Field(default=0.2, alias="TEMPERATURE_EVALUATION")
    temperature_consistency_check: float = Field(default=0.1, alias="TEMPERATURE_CONSISTENCY_CHECK")
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES")
    llm_timeout_seconds: int = Field(default=60, alias="LLM_TIMEOUT_SECONDS")
    llm_retry_backoff_factor: float = Field(default=2.0, alias="LLM_RETRY_BACKOFF_FACTOR")
    llm_initial_retry_delay: float = Field(default=1.0, alias="LLM_INITIAL_RETRY_DELAY")

    candidate_instructions_temperature: float = Field(
        default=0.3,
        alias="CANDIDATE_INSTRUCTIONS_TEMPERATURE",
        validation_alias=AliasChoices(
            "CANDIDATE_INSTRUCTIONS_TEMPERATURE",
            "GEMINI_CANDIDATE_INSTRUCTIONS_TEMPERATURE",
        ),
    )

    llm_circuit_breaker_threshold: int = Field(default=5, alias="LLM_CIRCUIT_BREAKER_THRESHOLD")
    llm_circuit_breaker_timeout: int = Field(default=60, alias="LLM_CIRCUIT_BREAKER_TIMEOUT")

    # Pipeline Configuration
    max_refinement_iterations: int = Field(default=3, alias="MAX_REFINEMENT_ITERATIONS")
    refinement_threshold_high: float = Field(default=8.0, alias="REFINEMENT_THRESHOLD_HIGH")
    refinement_threshold_low: float = Field(default=5.0, alias="REFINEMENT_THRESHOLD_LOW")

    num_previews_to_generate: int = Field(default=3, alias="NUM_PREVIEWS_TO_GENERATE")
    preview_generation_workers: int = Field(default=3, alias="PREVIEW_GENERATION_WORKERS")

    min_conversation_pairs: int = Field(default=10, alias="MIN_CONVERSATION_PAIRS")
    max_conversation_pairs: int = Field(default=20, alias="MAX_CONVERSATION_PAIRS")

    # Database Pool Configuration
    db_pool_min_size: int = Field(default=4, alias="DB_POOL_MIN_SIZE")
    db_pool_max_size: int = Field(default=20, alias="DB_POOL_MAX_SIZE")
    db_pool_timeout: int = Field(default=60, alias="DB_POOL_TIMEOUT")

    # API Configuration
    api_request_timeout_seconds: int = Field(default=300, alias="API_REQUEST_TIMEOUT_SECONDS")
    api_rate_limit_preview: int = Field(default=10, alias="API_RATE_LIMIT_PREVIEW")
    api_rate_limit_generation: int = Field(default=5, alias="API_RATE_LIMIT_GENERATION")
    api_rate_limit_refinement: int = Field(default=5, alias="API_RATE_LIMIT_REFINEMENT")

    # External Services
    ml_api_base_url: str = Field(
        default="https://dev-ml-api.hirednow.ai",
        alias="ML_API_BASE_URL",
    )

    # Evaluation Configuration
    score_min: float = Field(default=1.0, alias="SCORE_MIN")
    score_max: float = Field(default=10.0, alias="SCORE_MAX")
    score_threshold_excellent: float = Field(default=9.0, alias="SCORE_THRESHOLD_EXCELLENT")
    score_threshold_good: float = Field(default=8.0, alias="SCORE_THRESHOLD_GOOD")
    score_threshold_acceptable: float = Field(default=7.0, alias="SCORE_THRESHOLD_ACCEPTABLE")
    score_threshold_poor: float = Field(default=5.0, alias="SCORE_THRESHOLD_POOR")

    actor_prompt_dimensions: List[str] = Field(
        default_factory=lambda: [
            "roleplay_quality",
            "behavioral_guidance",
            "response_style",
            "goal_clarity",
            "constraint_handling",
            "contextual_awareness",
            "professional_tone",
            "overall_completeness",
        ],
        alias="ACTOR_PROMPT_DIMENSIONS",
    )
    critic_prompt_dimensions: List[str] = Field(
        default_factory=lambda: [
            "evaluation_criteria_clarity",
            "scoring_rubric_quality",
            "skill_coverage",
            "fairness_objectivity",
            "constructive_feedback",
            "overall_effectiveness",
        ],
        alias="CRITIC_PROMPT_DIMENSIONS",
    )

    # Validation Configuration
    max_scenario_length: int = Field(default=10000, alias="MAX_SCENARIO_LENGTH")
    max_feedback_length: int = Field(default=5000, alias="MAX_FEEDBACK_LENGTH")
    min_scenario_length: int = Field(default=50, alias="MIN_SCENARIO_LENGTH")
    min_feedback_length: int = Field(default=10, alias="MIN_FEEDBACK_LENGTH")
    max_prompt_length: int = Field(default=50000, alias="MAX_PROMPT_LENGTH")

    # Logging
    log_levels: Dict[str, str] = Field(
        default_factory=lambda: {
            "local": "DEBUG",
            "dev": "DEBUG",
            "stg": "INFO",
            "prod": "WARNING",
        },
        alias="LOG_LEVELS",
    )

    class Config:
        env_file = env_file_path  # Use the dynamically loaded env_file

        # Allow extra fields in the environment variables
        extra = "allow"

    @property
    def preview_temperatures(self) -> List[float]:
        """Return configured preview sampling temperatures in low->high order."""
        return [
            self.temperature_preview_low,
            self.temperature_preview_med,
            self.temperature_preview_high,
        ]


def get_settings():
    """
    Get the application settings instance.

    Returns
    -------
    Settings
        Configured settings object with environment-specific values.
    """
    return Settings()
