"""Centralized LLM client with retry logic, timeout handling, and error management."""

import asyncio
import time
from typing import Any

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletion
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential
from tenacity.wait import wait_base

from hirednow_self_serve.config.logging import get_logger
from hirednow_self_serve.errors.llm import LLMAPIError, LLMRateLimitError, LLMTimeoutError

logger = get_logger(__name__)


class _RateLimitAwareWait(wait_base):
    """Wait strategy that honors Retry-After headers when available."""

    def __init__(self, base_wait: wait_base):
        self.base_wait = base_wait

    def __call__(self, retry_state) -> float:
        exception = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exception, LLMRateLimitError):
            retry_after = exception.details.get("retry_after")
            if retry_after:
                return retry_after
        return self.base_wait(retry_state) if self.base_wait else 0.0


class LLMClient:
    """
    Centralized client for LLM API calls with built-in retry logic and timeout handling.
    """

    def __init__(
        self,
        max_retries: int = 3,
        timeout_seconds: int = 60,
        backoff_factor: float = 2.0,
        initial_retry_delay: float = 1.0,
    ):
        self.client = OpenAI()
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.backoff_factor = backoff_factor
        self.initial_retry_delay = initial_retry_delay

    def _should_retry(self, exception: BaseException) -> bool:
        """Determine whether the raised exception warrants a retry."""
        if isinstance(exception, (LLMTimeoutError, LLMRateLimitError)):
            return True
        if isinstance(exception, LLMAPIError):
            status_code = exception.details.get("api_status_code")
            return status_code is None or status_code >= 500
        return False

    def _log_before_sleep(self, retry_state) -> None:
        """Emit debug information before Tenacity sleeps between retries."""
        sleep_seconds = retry_state.next_action.sleep if retry_state.next_action else None
        exception = retry_state.outcome.exception() if retry_state.outcome else None
        logger.debug(
            "Retrying LLM API call after delay",
            attempt=retry_state.attempt_number,
            max_retries=self.max_retries,
            delay_seconds=sleep_seconds,
            error_type=type(exception).__name__ if exception else None,
        )

    async def _perform_chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        attempt_number: int,
        kwargs: dict[str, Any],
    ) -> ChatCompletion:
        """Execute the OpenAI chat completion request and map errors to domain exceptions."""
        try:
            return await asyncio.wait_for(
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
        except asyncio.TimeoutError as exc:
            logger.warning(
                "LLM API call timed out",
                attempt=attempt_number,
                timeout_seconds=self.timeout_seconds,
                model=model,
            )
            raise LLMTimeoutError(
                f"LLM request timed out after {self.timeout_seconds} seconds",
                details={"timeout_seconds": self.timeout_seconds, "model": model},
            ) from exc
        except openai.RateLimitError as exc:
            retry_after = None
            if hasattr(exc, "response") and exc.response and hasattr(exc.response, "headers"):
                retry_after_header = exc.response.headers.get("retry-after")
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
            raise LLMRateLimitError(
                "LLM API rate limit exceeded",
                retry_after=retry_after,
            ) from exc
        except openai.APIError as exc:
            status_code = getattr(exc, "status_code", None)
            logger.error(
                "LLM API error occurred",
                attempt=attempt_number,
                error_type=type(exc).__name__,
                error_message=str(exc),
                status_code=status_code,
                model=model,
            )
            raise LLMAPIError(
                f"LLM API error: {str(exc)}",
                status_code=status_code,
                details={"error_type": type(exc).__name__, "model": model},
            ) from exc
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Unexpected error in LLM API call",
                attempt=attempt_number,
                error_type=type(exc).__name__,
                error_message=str(exc),
                model=model,
                exc_info=True,
            )
            raise LLMAPIError(
                f"Unexpected error in LLM request: {str(exc)}",
                details={"error_type": type(exc).__name__, "model": model},
            ) from exc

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
        base_wait = wait_exponential(
            multiplier=self.initial_retry_delay,
            min=self.initial_retry_delay,
            exp_base=self.backoff_factor,
        )
        wait_strategy = _RateLimitAwareWait(base_wait=base_wait)

        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_strategy,
            retry=retry_if_exception(self._should_retry),
            reraise=True,
            before_sleep=self._log_before_sleep,
        )

        async for attempt in retrying:
            attempt_number = attempt.retry_state.attempt_number
            logger.debug(
                "Making LLM API call",
                attempt=attempt_number,
                max_retries=self.max_retries,
                model=model,
                temperature=temperature,
            )
            with attempt:
                start_time = time.time()
                response = await self._perform_chat_completion(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    attempt_number=attempt_number,
                    kwargs=kwargs,
                )
                elapsed_time = time.time() - start_time
            logger.info(
                "LLM API call successful",
                model=model,
                elapsed_seconds=round(elapsed_time, 2),
                tokens_used=response.usage.total_tokens if response.usage else None,
            )
            return response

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
