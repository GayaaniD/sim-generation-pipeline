"""Centralized LLM client with retry logic, timeout handling, and error management."""

import asyncio
import time
from typing import Any

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletion
from tenacity import AsyncRetrying, RetryError, retry_if_exception_type, stop_after_attempt, wait_exponential
from tenacity.wait import wait_base

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.errors.llm import LLMAPIError, LLMRateLimitError, LLMTimeoutError

logger = get_logger(__name__)


class _RetryableError(Exception):
    """Internal exception used to signal Tenacity that a retry should occur."""

    def __init__(self, original_exception: Exception):
        self.original_exception = original_exception
        super().__init__(str(original_exception))


class _RateLimitAwareWait(wait_base):
    """Wait strategy that honors Retry-After headers when available."""

    def __init__(self, base_wait: wait_base):
        self.base_wait = base_wait

    def __call__(self, retry_state) -> float:
        exception = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exception, _RetryableError):
            original_exception = exception.original_exception
            if isinstance(original_exception, LLMRateLimitError):
                retry_after = original_exception.details.get("retry_after")
                if retry_after:
                    return retry_after
        return self.base_wait(retry_state) if self.base_wait else 0.0


class LLMClient:
    """
    Centralized client for LLM API calls with built-in retry logic, timeout handling,
    and circuit breaker pattern for resilience.
    """

    def __init__(
        self,
        max_retries: int = 3,
        timeout_seconds: int = 60,
        backoff_factor: float = 2.0,
        initial_retry_delay: float = 1.0,
    ):
        """
        Initialize the LLM client.

        Parameters
        ----------
        max_retries : int, default=3
            Maximum number of retry attempts for failed requests.
        timeout_seconds : int, default=60
            Timeout in seconds for each API call.
        backoff_factor : float, default=2.0
            Multiplier for exponential backoff between retries.
        initial_retry_delay : float, default=1.0
            Initial delay in seconds before first retry.
        """
        self.client = OpenAI()
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.backoff_factor = backoff_factor
        self.initial_retry_delay = initial_retry_delay

        # Circuit breaker state
        self.failure_count = 0
        self.last_failure_time = 0
        self.circuit_breaker_threshold = 5
        self.circuit_breaker_timeout = 60  # seconds

    def _is_circuit_open(self) -> bool:
        """
        Check if circuit breaker is open (too many recent failures).

        Returns
        -------
        bool
            True if circuit is open and requests should be blocked.
        """
        if self.failure_count >= self.circuit_breaker_threshold:
            time_since_failure = time.time() - self.last_failure_time
            if time_since_failure < self.circuit_breaker_timeout:
                return True
            # Reset circuit breaker after timeout
            self.failure_count = 0
        return False

    def _record_failure(self):
        """Record a failure for circuit breaker tracking."""
        self.failure_count += 1
        self.last_failure_time = time.time()

    def _record_success(self):
        """Record a success and reset circuit breaker."""
        self.failure_count = 0

    async def create_chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str = "gpt-4o",
        temperature: float = 0.7,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs,
    ) -> ChatCompletion:
        """
        Create a chat completion with automatic retry logic and error handling.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            model: Model identifier to use
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens in response
            response_format: Response format specification (e.g., {"type": "json_object"})
            **kwargs: Additional parameters to pass to the API

        Returns:
            ChatCompletion object from OpenAI

        Raises:
            LLMTimeoutError: If request times out
            LLMRateLimitError: If rate limit is exceeded and retries are exhausted
            LLMAPIError: If API returns an error after retries
        """
        # Check circuit breaker
        if self._is_circuit_open():
            logger.warning(
                "Circuit breaker is open, blocking LLM request",
                failure_count=self.failure_count,
                model=model,
            )
            raise LLMAPIError(
                "LLM service is temporarily unavailable due to repeated failures. Please try again later.",
                details={"circuit_breaker_open": True},
            )

        last_exception = None

        base_wait = wait_exponential(
            multiplier=self.initial_retry_delay,
            min=self.initial_retry_delay,
            exp_base=self.backoff_factor,
        )
        wait_strategy = _RateLimitAwareWait(base_wait=base_wait)

        def _before_sleep(retry_state):
            sleep_seconds = retry_state.next_action.sleep if retry_state.next_action else None
            exception = retry_state.outcome.exception() if retry_state.outcome else None
            if isinstance(exception, _RetryableError):
                exception = exception.original_exception
            logger.debug(
                "Retrying LLM API call after delay",
                attempt=retry_state.attempt_number,
                max_retries=self.max_retries,
                model=model,
                delay_seconds=sleep_seconds,
                error_type=type(exception).__name__ if exception else None,
            )

        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_strategy,
            retry=retry_if_exception_type(_RetryableError),
            reraise=True,
            before_sleep=_before_sleep,
        )

        try:
            async for attempt in retrying:
                attempt_number = attempt.retry_state.attempt_number
                try:
                    logger.debug(
                        "Making LLM API call",
                        attempt=attempt_number,
                        max_retries=self.max_retries,
                        model=model,
                        temperature=temperature,
                    )

                    start_time = time.time()
                    response = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.client.chat.completions.create,
                            model=model,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            response_format=response_format,
                            timeout=self.timeout_seconds,
                            **kwargs,
                        ),
                        timeout=self.timeout_seconds,
                    )

                    elapsed_time = time.time() - start_time
                    logger.info(
                        "LLM API call successful",
                        model=model,
                        elapsed_seconds=round(elapsed_time, 2),
                        tokens_used=response.usage.total_tokens if response.usage else None,
                    )
                    self._record_success()
                    return response

                except asyncio.TimeoutError:
                    logger.warning(
                        "LLM API call timed out",
                        attempt=attempt_number,
                        timeout_seconds=self.timeout_seconds,
                        model=model,
                    )
                    last_exception = LLMTimeoutError(
                        f"LLM request timed out after {self.timeout_seconds} seconds",
                        details={"timeout_seconds": self.timeout_seconds, "model": model},
                    )
                    self._record_failure()

                    if attempt_number >= self.max_retries:
                        raise last_exception
                    raise _RetryableError(last_exception)

                except openai.RateLimitError as e:
                    retry_after = None
                    if hasattr(e, "response") and e.response and hasattr(e.response, "headers"):
                        retry_after_header = e.response.headers.get("retry-after")
                        if retry_after_header:
                            try:
                                retry_after = int(retry_after_header)
                            except ValueError:
                                logger.debug(
                                    "Failed to parse retry-after header",
                                    retry_after_header=retry_after_header,
                                )

                    logger.warning(
                        "LLM rate limit exceeded",
                        attempt=attempt_number,
                        retry_after=retry_after,
                        model=model,
                    )

                    last_exception = LLMRateLimitError(
                        "LLM API rate limit exceeded",
                        retry_after=retry_after,
                    )
                    self._record_failure()

                    if retry_after and attempt_number < self.max_retries:
                        raise _RetryableError(last_exception)
                    raise last_exception

                except openai.APIError as e:
                    status_code = e.status_code if hasattr(e, "status_code") else None

                    logger.error(
                        "LLM API error occurred",
                        attempt=attempt_number,
                        error_type=type(e).__name__,
                        error_message=str(e),
                        status_code=status_code,
                        model=model,
                    )

                    last_exception = LLMAPIError(
                        f"LLM API error: {str(e)}",
                        status_code=status_code,
                        details={"error_type": type(e).__name__, "model": model},
                    )
                    self._record_failure()

                    if status_code and 400 <= status_code < 500:
                        raise last_exception

                    if attempt_number >= self.max_retries:
                        raise last_exception
                    raise _RetryableError(last_exception)

                except Exception as e:
                    logger.error(
                        "Unexpected error in LLM API call",
                        attempt=attempt_number,
                        error_type=type(e).__name__,
                        error_message=str(e),
                        model=model,
                        exc_info=True,
                    )

                    last_exception = LLMAPIError(
                        f"Unexpected error in LLM request: {str(e)}",
                        details={"error_type": type(e).__name__, "model": model},
                    )
                    self._record_failure()

                    if attempt_number >= self.max_retries:
                        raise last_exception
                    raise _RetryableError(last_exception)

        except RetryError as retry_error:
            exception = retry_error.last_attempt.exception() if retry_error.last_attempt else None
            if isinstance(exception, _RetryableError):
                raise exception.original_exception from retry_error
            if exception:
                raise exception
            raise LLMAPIError("LLM request failed after all retries") from retry_error

        if last_exception:
            raise last_exception
        raise LLMAPIError("LLM request failed after all retries")

    def parse_json_response(self, response: ChatCompletion) -> dict[str, Any]:
        """
        Parse JSON response from LLM completion.

        Args:
            response: ChatCompletion object from OpenAI

        Returns:
            Parsed JSON dictionary

        Raises:
            LLMAPIError: If response cannot be parsed as JSON
        """
        import json

        try:
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("Empty response content")
            return json.loads(content)
        except (json.JSONDecodeError, IndexError, ValueError) as e:
            logger.error(
                "Failed to parse LLM JSON response",
                error=str(e),
                response_content=response.choices[0].message.content if response.choices else None,
            )
            raise LLMAPIError(
                "Failed to parse LLM response as JSON",
                details={"parse_error": str(e)},
            )


# Global singleton instance
_llm_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """
    Get the global LLM client instance.

    Returns
    -------
    LLMClient
        Singleton LLMClient instance.
    """
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


def reset_llm_client():
    """
    Reset the global LLM client instance (mainly for testing).

    Returns
    -------
    None
    """
    global _llm_client
    _llm_client = None


async def create_chat_completion(
    messages: list[dict[str, str]],
    model: str = "gpt-4o",
    temperature: float = 0.7,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
    **kwargs,
) -> ChatCompletion:
    """
    Asynchronous convenience wrapper around the shared LLM client.

    Args:
        messages: List of message dictionaries with 'role' and 'content'
        model: Model identifier to use
        temperature: Sampling temperature (0-2)
        max_tokens: Maximum tokens in response
        response_format: Response format specification (e.g., {"type": "json_object"})
        **kwargs: Additional parameters to pass to the API

    Returns:
        ChatCompletion object from OpenAI

    Raises:
        LLMTimeoutError: If request times out
        LLMRateLimitError: If rate limit is exceeded and retries are exhausted
        LLMAPIError: If API returns an error after retries
    """
    client = get_llm_client()
    return await client.create_chat_completion(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,
        **kwargs,
    )
