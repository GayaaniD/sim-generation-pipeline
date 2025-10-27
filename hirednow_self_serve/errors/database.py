"""
Database-related exceptions.

This module contains all exceptions related to database operations,
including connection errors, query failures, and pool management issues.

Use these exceptions when:
- Database connection fails
- Query execution fails
- Database pool is not initialized
- Transaction errors occur
"""

from typing import Any

from hirednow_self_serve.errors.base import BaseAPIException


class DatabaseError(BaseAPIException):
    """
    Base exception for database-related errors.

    All database-specific exceptions inherit from this class.
    Returns HTTP 500 Internal Server Error.

    Examples
    --------
    >>> raise DatabaseError("Database operation failed")
    >>> raise DatabaseError("Transaction failed", details={"table": "simulations"})
    """

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        """
        Initialize database error.

        Parameters
        ----------
        message : str
            Error message describing the database failure
        details : dict[str, Any] | None, default=None
            Additional context about the error
        """
        super().__init__(message, status_code=500, details=details)


class DatabaseConnectionError(DatabaseError):
    """
    Raised when database connection fails.

    Indicates that the application cannot establish or maintain a
    connection to the database server.

    Examples
    --------
    >>> raise DatabaseConnectionError("Failed to connect to PostgreSQL")
    >>> raise DatabaseConnectionError(details={"host": "localhost", "port": 5432})
    """

    def __init__(self, message: str = "Database connection failed", details: dict[str, Any] | None = None):
        """
        Initialize database connection error.

        Parameters
        ----------
        message : str, default="Database connection failed"
            Error message
        details : dict[str, Any] | None, default=None
            Connection details (host, port, etc.)
        """
        super().__init__(message, details)


class DatabaseQueryError(DatabaseError):
    """
    Raised when a database query fails.

    Indicates that a SQL query or database operation failed during execution.
    May include the failed query for debugging.

    Examples
    --------
    >>> raise DatabaseQueryError("INSERT failed: duplicate key")
    >>> raise DatabaseQueryError("Invalid syntax", query="SELECT * FROM users WHERE")
    """

    def __init__(self, message: str, query: str | None = None, details: dict[str, Any] | None = None):
        """
        Initialize database query error.

        Parameters
        ----------
        message : str
            Error message describing the query failure
        query : str | None, default=None
            The SQL query that failed (for debugging)
        details : dict[str, Any] | None, default=None
            Additional query context
        """
        details = details or {}
        if query:
            details["query"] = query
        super().__init__(message, details)


class UninitializedDatabasePoolError(DatabaseError):
    """
    Raised when database connection pool has not been initialized.

    This error occurs when code attempts to use the database pool before
    it has been properly set up during application startup.

    Examples
    --------
    >>> raise UninitializedDatabasePoolError()
    >>> raise UninitializedDatabasePoolError("Pool not set up at startup")
    """

    def __init__(
        self,
        message: str = "The database connection pool has not been properly initialized. Please ensure setup is called.",
    ):
        """
        Initialize uninitialized database pool error.

        Parameters
        ----------
        message : str
            Error message (uses default if not provided)
        """
        super().__init__(message)
