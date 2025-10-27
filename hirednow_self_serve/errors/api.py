"""
API request-related exceptions.

This module contains exceptions for API request handling,
including timeout and rate limiting errors.

Use these exceptions when:
- API request processing times out
- Rate limits are exceeded
- Request takes too long to process
- Client exceeds allowed request rate
"""

from typing import Any

from hirednow_self_serve.errors.base import BaseAPIException


class RequestTimeoutError(BaseAPIException):
    """
    Raised when an API request times out during processing.

    Indicates that the server could not complete processing the request
    within the allowed time limit. Returns HTTP 504 Gateway Timeout.

    Attributes
    ----------
    message : str
        Description of the timeout
    timeout_seconds : int | None
        Number of seconds before timeout occurred
    details : dict[str, Any]
        Additional context about the timeout

    Examples
    --------
    >>> raise RequestTimeoutError("Request processing timed out", timeout_seconds=300)
    >>> raise RequestTimeoutError("Simulation generation exceeded time limit")
    >>> raise RequestTimeoutError(details={"operation": "refinement", "timeout": 180})
    """

    def __init__(
        self,
        message: str = "Request processing timed out",
        timeout_seconds: int | None = None,
        details: dict[str, Any] | None = None,
    ):
        """
        Initialize request timeout error.

        Parameters
        ----------
        message : str, default="Request processing timed out"
            Description of the timeout
        timeout_seconds : int | None, default=None
            Number of seconds before timeout occurred
        details : dict[str, Any] | None, default=None
            Additional context about the timeout
        """
        details = details or {}
        if timeout_seconds:
            details["timeout_seconds"] = timeout_seconds
        super().__init__(message, status_code=504, details=details)


class RateLimitExceededError(BaseAPIException):
    """
    Raised when client exceeds the API rate limit.

    Indicates that the client has made too many requests in a given time
    period and must wait before making additional requests.
    Returns HTTP 429 Too Many Requests.

    Attributes
    ----------
    message : str
        Description of the rate limit violation
    retry_after : int | None
        Seconds to wait before retrying (for Retry-After header)
    limit : int | None
        Maximum allowed requests in the time window
    window_seconds : int | None
        Time window in seconds for the rate limit
    details : dict[str, Any]
        Additional context about the rate limit

    Examples
    --------
    >>> raise RateLimitExceededError("Rate limit exceeded", retry_after=60, limit=100, window_seconds=60)
    >>> raise RateLimitExceededError(retry_after=30)
    >>> raise RateLimitExceededError("Too many simulation requests", details={"client_id": "client_123"})
    """

    def __init__(
        self,
        message: str = "API rate limit exceeded",
        retry_after: int | None = None,
        limit: int | None = None,
        window_seconds: int | None = None,
        details: dict[str, Any] | None = None,
    ):
        """
        Initialize rate limit exceeded error.

        Parameters
        ----------
        message : str, default="API rate limit exceeded"
            Description of the rate limit violation
        retry_after : int | None, default=None
            Seconds to wait before retrying (for Retry-After header)
        limit : int | None, default=None
            Maximum allowed requests in the time window
        window_seconds : int | None, default=None
            Time window in seconds for the rate limit
        details : dict[str, Any] | None, default=None
            Additional context about the rate limit
        """
        details = details or {}
        if retry_after:
            details["retry_after"] = retry_after
        if limit:
            details["limit"] = limit
        if window_seconds:
            details["window_seconds"] = window_seconds
        super().__init__(message, status_code=429, details=details)
