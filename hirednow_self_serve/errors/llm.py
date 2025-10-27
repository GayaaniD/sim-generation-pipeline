"""
LLM-related exceptions for OpenAI API interactions.

This module contains all exceptions related to Large Language Model
operations, including timeouts, rate limits, and API errors.

Use these exceptions when:
- LLM API calls fail or timeout
- Rate limits are exceeded
- OpenAI API returns errors
- Circuit breaker is triggered
"""

from typing import Any

from hirednow_self_serve.errors.base import BaseAPIException


class LLMError(BaseAPIException):
    """
    Base exception for LLM-related errors.

    All LLM-specific exceptions inherit from this class. Uses 503 Service
    Unavailable status code by default as LLM errors are typically transient.

    Examples
    --------
    >>> raise LLMError("OpenAI API is unavailable")
    >>> raise LLMError("Model error", details={"model": "gpt-4o"})
    """

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        """
        Initialize LLM error.

        Parameters
        ----------
        message : str
            Error message describing the LLM failure
        details : dict[str, Any] | None, default=None
            Additional context about the error
        """
        super().__init__(message, status_code=503, details=details)


class LLMTimeoutError(LLMError):
    """
    Raised when an LLM request times out.

    Indicates that the LLM API call exceeded the configured timeout period.
    This typically triggers a retry with exponential backoff.

    Examples
    --------
    >>> raise LLMTimeoutError("Request timed out after 60 seconds")
    >>> raise LLMTimeoutError(details={"timeout_seconds": 60, "model": "gpt-4o"})
    """

    def __init__(self, message: str = "LLM request timed out", details: dict[str, Any] | None = None):
        """
        Initialize LLM timeout error.

        Parameters
        ----------
        message : str, default="LLM request timed out"
            Error message
        details : dict[str, Any] | None, default=None
            Additional context (e.g., timeout_seconds, model)
        """
        super().__init__(message, details)


class LLMRateLimitError(LLMError):
    """
    Raised when LLM API rate limit is exceeded.

    Indicates that too many requests have been made to the LLM API.
    May include a retry_after value indicating when to retry.

    Examples
    --------
    >>> raise LLMRateLimitError("Rate limit exceeded", retry_after=60)
    >>> raise LLMRateLimitError()
    """

    def __init__(self, message: str = "LLM API rate limit exceeded", retry_after: int | None = None):
        """
        Initialize LLM rate limit error.

        Parameters
        ----------
        message : str, default="LLM API rate limit exceeded"
            Error message
        retry_after : int | None, default=None
            Seconds to wait before retrying (from Retry-After header)
        """
        details = {"retry_after": retry_after} if retry_after else {}
        super().__init__(message, details)


class LLMAPIError(LLMError):
    """
    Raised when LLM API returns an error.

    Covers general API errors from the LLM provider, including invalid
    requests, authentication errors, and server errors.

    Examples
    --------
    >>> raise LLMAPIError("Invalid API key", status_code=401)
    >>> raise LLMAPIError("Model not found", status_code=404, details={"model": "gpt-5"})
    """

    def __init__(self, message: str, status_code: int | None = None, details: dict[str, Any] | None = None):
        """
        Initialize LLM API error.

        Parameters
        ----------
        message : str
            Error message from the API or describing the error
        status_code : int | None, default=None
            HTTP status code from the API response
        details : dict[str, Any] | None, default=None
            Additional error context
        """
        details = details or {}
        if status_code:
            details["api_status_code"] = status_code
        super().__init__(message, details)
