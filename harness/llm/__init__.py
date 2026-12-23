"""LLM clients. Each exposes complete(messages) -> str and raises LlmUnavailableError on provider failure."""


class LlmUnavailableError(Exception):
    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
