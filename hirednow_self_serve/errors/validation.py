"""
Input validation exceptions.

This module contains exceptions for input validation failures,
typically raised by Pydantic models or custom validation logic.

Use these exceptions when:
- Request body validation fails
- Query parameters are invalid
- Path parameters don't match expected patterns
- Custom business logic validation fails
"""

from typing import Any

from hirednow_self_serve.errors.base import BaseAPIException


class ValidationError(BaseAPIException):
    """
    Raised when input validation fails.

    Indicates that user-provided input does not meet validation requirements.
    Returns HTTP 400 Bad Request.

    Attributes
    ----------
    message : str
        Description of the validation failure
    field : str | None
        Name of the field that failed validation (if applicable)
    details : dict[str, Any]
        Additional validation error details

    Examples
    --------
    >>> raise ValidationError("Scenario details must be at least 50 characters")
    >>> raise ValidationError("Invalid email format", field="email")
    >>> raise ValidationError("Price must be positive", field="price", details={"value": -10})
    """

    def __init__(self, message: str, field: str | None = None, details: dict[str, Any] | None = None):
        """
        Initialize validation error.

        Parameters
        ----------
        message : str
            Description of the validation failure
        field : str | None, default=None
            Name of the field that failed validation
        details : dict[str, Any] | None, default=None
            Additional validation context
        """
        details = details or {}
        if field:
            details["field"] = field
        super().__init__(message, status_code=400, details=details)
