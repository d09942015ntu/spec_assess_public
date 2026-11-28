import time
from json import JSONDecodeError

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

from .base import LLMBackend

MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds
MAX_RETRY_DELAY = 30  # seconds


class CloudBackend(LLMBackend):
    """OpenRouter (or any OpenAI-compatible cloud API)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        max_tokens: int | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str) -> tuple[str, int, int]:
        content = ""
        prompt_tokens = 0
        completion_tokens = 0
        last_error: Exception | None = None

        for attempt in range(MAX_RETRIES):
            retry_delay = min(RETRY_DELAY * (2**attempt), MAX_RETRY_DELAY)
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=self.max_tokens,
                )
            # OpenRouter can intermittently return rate limits or malformed bodies under load.
            except (RateLimitError, APIConnectionError, APITimeoutError, APIStatusError, JSONDecodeError) as exc:
                last_error = exc
                should_retry = attempt < MAX_RETRIES - 1
                print(
                    f"  [Warning] {type(exc).__name__} while calling {self.model} "
                    f"(attempt {attempt + 1}/{MAX_RETRIES})"
                    + (f", retrying in {retry_delay}s..." if should_retry else ".")
                )
                self.log_exchange(
                    backend_name="cloud",
                    model_name=self.model,
                    prompt=prompt,
                    output="",
                    extra={
                        "attempt": attempt + 1,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "retry_delay_seconds": retry_delay if should_retry else None,
                    },
                )
                if not should_retry:
                    raise
                time.sleep(retry_delay)
                continue

            usage = response.usage
            choice = response.choices[0]
            finish_reason = choice.finish_reason
            content = choice.message.content or ""
            prompt_tokens = usage.prompt_tokens if usage is not None else 0
            completion_tokens = usage.completion_tokens if usage is not None else 0
            print(
                f"[Cloud | {self.model}]  "
                f"Input tokens: {prompt_tokens}  |  Output tokens: {completion_tokens}  |  Finish reason: {finish_reason}"
            )
            self.log_exchange(
                backend_name="cloud",
                model_name=self.model,
                prompt=prompt,
                output=content,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                extra={
                    "attempt": attempt + 1,
                    "finish_reason": finish_reason,
                },
            )
            if finish_reason is not None and content.strip():
                return content, prompt_tokens, completion_tokens
            print(
                f"  [Warning] Empty/invalid response (attempt {attempt + 1}/{MAX_RETRIES}), "
                f"retrying in {retry_delay}s..."
            )
            if attempt < MAX_RETRIES - 1:
                time.sleep(retry_delay)
        # Return whatever we got after all retries
        if last_error is not None:
            raise last_error
        return content, prompt_tokens, completion_tokens
