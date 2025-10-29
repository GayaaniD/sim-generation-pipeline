"""Centralized logging configuration using structlog, rich, and colorama."""

from __future__ import annotations

import logging
import logging.config
import os
from functools import lru_cache
from typing import Literal, Mapping, Optional

import colorama
import structlog

try:
    from rich.logging import RichHandler
except ImportError:  # pragma: no cover - handled via dependency management
    RichHandler = None  # type: ignore[misc, assignment]

from hirednow_self_serve.config.settings import get_settings

Logger = structlog.stdlib.BoundLogger
EnvironmentName = Literal["local", "dev", "prod"]

_VALID_ENVS: Mapping[str, EnvironmentName] = {
    "local": "local",
    "development": "local",
    "dev": "dev",
    "staging": "dev",
    "prod": "prod",
    "production": "prod",
}


def get_log_level(environment: str = "local") -> str:
    """
    Resolve the log level for the given environment using configured defaults.
    """
    try:
        level_map = get_settings().log_levels
    except Exception:
        level_map = {}
    return level_map.get(environment.lower(), "INFO")


def _normalize_env(env: Optional[str]) -> EnvironmentName:
    if not env:
        return "local"
    return _VALID_ENVS.get(env.lower(), "local")


def _resolve_runtime_settings(env: Optional[str], log_level: Optional[str]) -> tuple[EnvironmentName, str]:
    settings_env: Optional[str] = None
    settings_level: Optional[str] = None
    try:
        settings = get_settings()
        settings_env = getattr(settings, "environment", None)
        settings_level = getattr(settings, "log_level", None)
    except Exception:
        settings = None  # pragma: no cover - settings loading failures handled upstream
    resolved_env = _normalize_env(env or settings_env or os.getenv("ENVIRONMENT"))
    resolved_level = (log_level or settings_level or os.getenv("LOG_LEVEL") or "INFO").upper()
    return resolved_env, resolved_level


def _build_renderer(env: EnvironmentName):
    if env == "local":
        return structlog.dev.ConsoleRenderer(colors=True, sort_keys=False)
    if env == "dev":
        return structlog.processors.KeyValueRenderer(key_order=["timestamp", "level", "event"], sort_keys=True)
    return structlog.processors.JSONRenderer()


def _build_handler_config(env: EnvironmentName, log_level: str) -> dict:
    if env == "local" and RichHandler is not None:
        # RichHandler does not support the standard logging.StreamHandler `stream` kwarg.
        return {
            "level": log_level,
            "class": "rich.logging.RichHandler",
            "formatter": "structlog",
            "markup": True,
            "rich_tracebacks": True,
            "tracebacks_show_locals": False,
            "show_time": False,
            "show_level": False,
            "show_path": False,
        }

    return {
        "level": log_level,
        "class": "logging.StreamHandler",
        "stream": "ext://sys.stdout",
        "formatter": "structlog",
    }


_LOGGING_IS_CONFIGURED = False


def configure_logging(env: Optional[str] = None, log_level: Optional[str] = None, *, force: bool = False) -> None:
    """
    Configure structlog and standard logging for the application.

    Sets up logging with environment-specific formatters and handlers.
    Supports local development with rich output and production JSON logging.

    Parameters
    ----------
    env : Optional[str], default=None
        Environment name (local, dev, prod). Auto-detected from settings if not provided.
    log_level : Optional[str], default=None
        Logging level. Auto-detected from settings if not provided.
    force : bool, default=False
        Force reconfiguration even if logging is already configured.

    Returns
    -------
    None
    """

    global _LOGGING_IS_CONFIGURED
    if _LOGGING_IS_CONFIGURED and not force:
        return

    resolved_env, resolved_level = _resolve_runtime_settings(env, log_level)

    if resolved_env == "local":
        colorama.just_fix_windows_console()

    timestamp_key = "timestamp"
    shared_pre_chain = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso", key=timestamp_key),
    ]

    renderer = _build_renderer(resolved_env)
    formatter_config = {
        "()": structlog.stdlib.ProcessorFormatter,
        "processors": [
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
        "foreign_pre_chain": shared_pre_chain,
    }

    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"structlog": formatter_config},
        "handlers": {"default": _build_handler_config(resolved_env, resolved_level)},
        "loggers": {
            "": {"handlers": ["default"], "level": resolved_level, "propagate": True},
        },
    }

    logging.config.dictConfig(logging_config)

    structlog.configure(
        processors=shared_pre_chain
        + [
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    _LOGGING_IS_CONFIGURED = True


@lru_cache(maxsize=None)
def get_logger(name: Optional[str] = None) -> Logger:
    """
    Return a cached structlog logger.

    Parameters
    ----------
    name : Optional[str], default=None
        Logger name (typically __name__ of the calling module).

    Returns
    -------
    Logger
        Configured structlog BoundLogger instance.
    """
    if not _LOGGING_IS_CONFIGURED:
        configure_logging()
    if name is None:
        return structlog.get_logger()
    return structlog.get_logger(name)
