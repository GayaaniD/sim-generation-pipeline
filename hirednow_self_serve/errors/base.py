"""
Base exception class for all custom API errors.

This module defines the root exception class that all other custom
exceptions inherit from. It provides a consistent interface for error
handling with HTTP status codes and structured error details.
"""

from typing import Any


class BaseAPIException(Exception):
    """
    Base exception for all API errors.

    All custom exceptions in the application should inherit from this class
    to ensure consistent error handling and response formatting.

    Attributes
    ----------
    message : str
        Human-readable error message
    status_code : int
        HTTP status code for the error response (default: 500)
    details : dict[str, Any]
        Additional structured information about the error

    Examples
    --------
    >>> raise BaseAPIException("Something went wrong", status_code=500)
    >>> raise BaseAPIException("Custom error", status_code=400, details={"field": "email"})
    """

    def __init__(self, message: str, status_code: int = 500, details: dict[str, Any] | None = None):
        """
        Initialize the base API exception.

        Parameters
        ----------
        message : str
            Human-readable error message
        status_code : int, default=500
            HTTP status code for the error response
        details : dict[str, Any] | None, default=None
            Additional structured information about the error
        """
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)
