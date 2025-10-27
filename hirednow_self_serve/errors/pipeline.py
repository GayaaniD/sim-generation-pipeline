"""
Simulation pipeline exceptions.

This module contains all exceptions related to the simulation generation
pipeline, including stage failures and pipeline timeouts.

Use these exceptions when:
- Pipeline stages fail (generation, evaluation, refinement)
- Pipeline execution times out
- Pipeline configuration is invalid
"""

from typing import Any

from hirednow_self_serve.errors.base import BaseAPIException


class PipelineError(BaseAPIException):
    """
    Base exception for pipeline-related errors.

    All pipeline-specific exceptions inherit from this class.
    Returns HTTP 500 Internal Server Error.

    Attributes
    ----------
    message : str
        Error message describing the pipeline failure
    stage : str | None
        Name of the pipeline stage that failed
    details : dict[str, Any]
        Additional pipeline context

    Examples
    --------
    >>> raise PipelineError("Pipeline configuration invalid")
    >>> raise PipelineError("Generation failed", stage="prompt_generation")
    """

    def __init__(self, message: str, stage: str | None = None, details: dict[str, Any] | None = None):
        """
        Initialize pipeline error.

        Parameters
        ----------
        message : str
            Error message describing the pipeline failure
        stage : str | None, default=None
            Name of the pipeline stage that failed
        details : dict[str, Any] | None, default=None
            Additional context about the error
        """
        details = details or {}
        if stage:
            details["stage"] = stage
        super().__init__(message, status_code=500, details=details)


class PipelineStageError(PipelineError):
    """
    Raised when a specific pipeline stage fails.

    Indicates that one of the 4 pipeline stages (prompt generation,
    test data generation, evaluation, refinement) encountered an error.

    Examples
    --------
    >>> raise PipelineStageError("prompt_generation", "Failed to generate actor prompt")
    >>> raise PipelineStageError("evaluation", "Quality check failed", details={"score": 3.5})
    """

    def __init__(self, stage: str, message: str, details: dict[str, Any] | None = None):
        """
        Initialize pipeline stage error.

        Parameters
        ----------
        stage : str
            Name of the failed pipeline stage
        message : str
            Error message describing the stage failure
        details : dict[str, Any] | None, default=None
            Additional stage-specific context
        """
        super().__init__(message, stage, details)


class PipelineTimeoutError(PipelineError):
    """
    Raised when pipeline execution times out.

    Indicates that the overall pipeline or a specific stage exceeded
    the maximum allowed execution time.

    Examples
    --------
    >>> raise PipelineTimeoutError("Pipeline exceeded 5 minute limit")
    >>> raise PipelineTimeoutError("Refinement timed out", stage="iterative_refinement")
    """

    def __init__(self, message: str = "Pipeline execution timed out", stage: str | None = None):
        """
        Initialize pipeline timeout error.

        Parameters
        ----------
        message : str, default="Pipeline execution timed out"
            Error message
        stage : str | None, default=None
            Name of the stage that timed out (if specific stage)
        """
        super().__init__(message, stage)
