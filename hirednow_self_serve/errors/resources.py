"""
Resource-related exceptions.

This module contains exceptions for resource access and management,
including not found errors and conflict errors.

Use these exceptions when:
- Requested resource doesn't exist
- Resource creation conflicts with existing data
- Resource state conflicts with the operation
- Concurrent modification issues occur
"""

from typing import Any

from hirednow_self_serve.errors.base import BaseAPIException


class ResourceNotFoundError(BaseAPIException):
    """
    Raised when a requested resource cannot be found.

    Indicates that the specified resource (simulation, user, etc.) does not
    exist in the system. Returns HTTP 404 Not Found.

    Attributes
    ----------
    message : str
        Description of what resource was not found
    resource_type : str | None
        Type of resource that was not found (e.g., "simulation", "user")
    resource_id : str | None
        Identifier of the resource that was not found
    details : dict[str, Any]
        Additional context about the missing resource

    Examples
    --------
    >>> raise ResourceNotFoundError("Simulation not found", resource_type="simulation", resource_id="sim_123")
    >>> raise ResourceNotFoundError("User not found")
    >>> raise ResourceNotFoundError("Simulation version not found", details={"simulation_id": "sim_123", "version": 2})
    """

    def __init__(
        self,
        message: str = "Resource not found",
        resource_type: str | None = None,
        resource_id: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        """
        Initialize resource not found error.

        Parameters
        ----------
        message : str, default="Resource not found"
            Description of what resource was not found
        resource_type : str | None, default=None
            Type of resource that was not found
        resource_id : str | None, default=None
            Identifier of the resource that was not found
        details : dict[str, Any] | None, default=None
            Additional context about the missing resource
        """
        details = details or {}
        if resource_type:
            details["resource_type"] = resource_type
        if resource_id:
            details["resource_id"] = resource_id
        super().__init__(message, status_code=404, details=details)


class ResourceConflictError(BaseAPIException):
    """
    Raised when a resource operation conflicts with existing state.

    Indicates that the operation cannot be completed due to a conflict
    with the current state of the resource or system. This includes
    duplicate resources, concurrent modifications, and state violations.
    Returns HTTP 409 Conflict.

    Attributes
    ----------
    message : str
        Description of the conflict
    resource_type : str | None
        Type of resource involved in the conflict
    conflict_type : str | None
        Type of conflict (e.g., "duplicate", "concurrent_modification", "state_violation")
    details : dict[str, Any]
        Additional context about the conflict

    Examples
    --------
    >>> raise ResourceConflictError("Simulation already exists", resource_type="simulation", conflict_type="duplicate")
    >>> raise ResourceConflictError("Cannot refine simulation in current state", conflict_type="state_violation")
    >>> raise ResourceConflictError(
    ...     "Resource was modified by another request",
    ...     conflict_type="concurrent_modification",
    ...     details={"current_version": 3, "expected_version": 2}
    ... )
    """

    def __init__(
        self,
        message: str = "Resource conflict",
        resource_type: str | None = None,
        conflict_type: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        """
        Initialize resource conflict error.

        Parameters
        ----------
        message : str, default="Resource conflict"
            Description of the conflict
        resource_type : str | None, default=None
            Type of resource involved in the conflict
        conflict_type : str | None, default=None
            Type of conflict (duplicate, concurrent_modification, state_violation)
        details : dict[str, Any] | None, default=None
            Additional context about the conflict
        """
        details = details or {}
        if resource_type:
            details["resource_type"] = resource_type
        if conflict_type:
            details["conflict_type"] = conflict_type
        super().__init__(message, status_code=409, details=details)
