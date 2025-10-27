"""
Centralized configuration constants for the simulation pipeline.

This file contains all hardcoded values that were previously scattered
throughout the codebase. Values can be overridden via environment variables.
"""

import os

# ==============================================================================
# LLM Configuration
# ==============================================================================

# Model identifiers
DEFAULT_MODEL = os.getenv("LLM_MODEL", "gpt-4o")

# Temperature settings for different operations
TEMPERATURE_PREVIEW_LOW = float(os.getenv("TEMPERATURE_PREVIEW_LOW", "0.5"))
TEMPERATURE_PREVIEW_MED = float(os.getenv("TEMPERATURE_PREVIEW_MED", "0.7"))
TEMPERATURE_PREVIEW_HIGH = float(os.getenv("TEMPERATURE_PREVIEW_HIGH", "0.9"))
TEMPERATURE_GENERATION = float(os.getenv("TEMPERATURE_GENERATION", "0.6"))
TEMPERATURE_EVALUATION = float(os.getenv("TEMPERATURE_EVALUATION", "0.2"))
TEMPERATURE_CONSISTENCY_CHECK = float(os.getenv("TEMPERATURE_CONSISTENCY_CHECK", "0.1"))

# LLM client settings
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_RETRY_BACKOFF_FACTOR = float(os.getenv("LLM_RETRY_BACKOFF_FACTOR", "2.0"))
LLM_INITIAL_RETRY_DELAY = float(os.getenv("LLM_INITIAL_RETRY_DELAY", "1.0"))

# Circuit breaker settings
LLM_CIRCUIT_BREAKER_THRESHOLD = int(os.getenv("LLM_CIRCUIT_BREAKER_THRESHOLD", "5"))
LLM_CIRCUIT_BREAKER_TIMEOUT = int(os.getenv("LLM_CIRCUIT_BREAKER_TIMEOUT", "60"))

# ==============================================================================
# Pipeline Configuration
# ==============================================================================

# Refinement settings
MAX_REFINEMENT_ITERATIONS = int(os.getenv("MAX_REFINEMENT_ITERATIONS", "3"))
REFINEMENT_THRESHOLD_HIGH = float(os.getenv("REFINEMENT_THRESHOLD_HIGH", "8.0"))
REFINEMENT_THRESHOLD_LOW = float(os.getenv("REFINEMENT_THRESHOLD_LOW", "5.0"))

# Preview generation
NUM_PREVIEWS_TO_GENERATE = int(os.getenv("NUM_PREVIEWS_TO_GENERATE", "3"))
PREVIEW_GENERATION_WORKERS = int(os.getenv("PREVIEW_GENERATION_WORKERS", "3"))

# Test data generation
MIN_CONVERSATION_PAIRS = int(os.getenv("MIN_CONVERSATION_PAIRS", "10"))
MAX_CONVERSATION_PAIRS = int(os.getenv("MAX_CONVERSATION_PAIRS", "20"))

# ==============================================================================
# Database Configuration
# ==============================================================================

# Connection pool settings
DB_POOL_MIN_SIZE = int(os.getenv("DB_POOL_MIN_SIZE", "4"))
DB_POOL_MAX_SIZE = int(os.getenv("DB_POOL_MAX_SIZE", "20"))
DB_POOL_TIMEOUT = int(os.getenv("DB_POOL_TIMEOUT", "60"))

# ==============================================================================
# API Configuration
# ==============================================================================

# Request timeout settings
API_REQUEST_TIMEOUT_SECONDS = int(os.getenv("API_REQUEST_TIMEOUT_SECONDS", "300"))  # 5 minutes

# Rate limiting (requests per minute per IP)
API_RATE_LIMIT_PREVIEW = int(os.getenv("API_RATE_LIMIT_PREVIEW", "10"))
API_RATE_LIMIT_GENERATION = int(os.getenv("API_RATE_LIMIT_GENERATION", "5"))
API_RATE_LIMIT_REFINEMENT = int(os.getenv("API_RATE_LIMIT_REFINEMENT", "5"))

# ==============================================================================
# Evaluation Configuration
# ==============================================================================

# Score thresholds (1-10 scale)
SCORE_MIN = 1.0
SCORE_MAX = 10.0
SCORE_THRESHOLD_EXCELLENT = 9.0
SCORE_THRESHOLD_GOOD = 8.0
SCORE_THRESHOLD_ACCEPTABLE = 7.0
SCORE_THRESHOLD_POOR = 5.0

# Evaluation dimensions (weights can be added if needed)
ACTOR_PROMPT_DIMENSIONS = [
    "roleplay_quality",
    "behavioral_guidance",
    "response_style",
    "goal_clarity",
    "constraint_handling",
    "contextual_awareness",
    "professional_tone",
    "overall_completeness",
]

CRITIC_PROMPT_DIMENSIONS = [
    "evaluation_criteria_clarity",
    "scoring_rubric_quality",
    "skill_coverage",
    "fairness_objectivity",
    "constructive_feedback",
    "overall_effectiveness",
]

# ==============================================================================
# Validation Configuration
# ==============================================================================

# Input validation limits
MAX_SCENARIO_LENGTH = int(os.getenv("MAX_SCENARIO_LENGTH", "10000"))  # characters
MAX_FEEDBACK_LENGTH = int(os.getenv("MAX_FEEDBACK_LENGTH", "5000"))  # characters
MIN_SCENARIO_LENGTH = int(os.getenv("MIN_SCENARIO_LENGTH", "50"))  # characters
MIN_FEEDBACK_LENGTH = int(os.getenv("MIN_FEEDBACK_LENGTH", "10"))  # characters

# Prompt length limits
MAX_PROMPT_LENGTH = int(os.getenv("MAX_PROMPT_LENGTH", "50000"))  # characters

# ==============================================================================
# Logging Configuration
# ==============================================================================

# Log levels by environment
LOG_LEVELS = {
    "local": "DEBUG",
    "dev": "DEBUG",
    "stg": "INFO",
    "prod": "WARNING",
}

# ==============================================================================
# Preview IDs
# ==============================================================================

PREVIEW_IDS = ["preview_1", "preview_2", "preview_3"]
PREVIEW_TEMPERATURES = [TEMPERATURE_PREVIEW_LOW, TEMPERATURE_PREVIEW_MED, TEMPERATURE_PREVIEW_HIGH]


# ==============================================================================
# Helper Functions
# ==============================================================================


def get_log_level(environment: str = "local") -> str:
    """Get appropriate log level for environment."""
    return LOG_LEVELS.get(environment.lower(), "INFO")


def get_preview_config() -> list[tuple[str, float]]:
    """Get preview configuration as list of (preview_id, temperature) tuples."""
    return list(zip(PREVIEW_IDS, PREVIEW_TEMPERATURES))
