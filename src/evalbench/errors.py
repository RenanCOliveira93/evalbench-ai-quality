"""Error taxonomy.

The runner retries *only* :class:`TransientError` subclasses. Everything else is recorded as
a failed case immediately: retrying an invalid request or a missing API key just burns time
and money and hides the real problem.
"""

from __future__ import annotations


class EvalBenchError(Exception):
    """Base class for all EvalBench errors."""

    error_type: str = "internal_error"


class TransientError(EvalBenchError):
    """A failure that may succeed if retried (rate limit, timeout, 5xx, connection reset)."""

    error_type = "transient_error"

    def __init__(self, message: str, *, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class RateLimitError(TransientError):
    error_type = "rate_limited"


class TimeoutExceededError(TransientError):
    """One attempt exceeded ``timeout_seconds``. Retried, because slowness is often transient."""

    error_type = "timeout"


class ProviderUnavailableError(TransientError):
    error_type = "provider_unavailable"


class PermanentError(EvalBenchError):
    """A failure that will not change on retry (bad request, auth, schema violation)."""

    error_type = "permanent_error"


class AuthenticationError(PermanentError):
    error_type = "authentication_error"


class InvalidRequestError(PermanentError):
    error_type = "invalid_request"


class OutputParseError(PermanentError):
    error_type = "output_parse_error"


class BudgetExceededError(EvalBenchError):
    error_type = "budget_exceeded"


class ImmutableDatasetError(EvalBenchError):
    error_type = "immutable_dataset"


class DatasetValidationError(EvalBenchError):
    error_type = "dataset_validation"


class ConfigurationError(EvalBenchError):
    error_type = "configuration_error"
