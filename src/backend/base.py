import os
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path


class LLMBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> tuple[str, int, int]:
        """
        Generate a response for the given prompt.

        Returns:
            (output_text, input_token_count, output_token_count)
        """

    def log_exchange(
        self,
        *,
        backend_name: str,
        model_name: str,
        prompt: str,
        output: str,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        extra: dict[str, object] | None = None,
    ) -> None:
        trace_path = os.environ.get("LLM_TRACE_LOG", "").strip()
        if not trace_path:
            return

        try:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write(f"timestamp={datetime.now().astimezone().isoformat()}\n")
                f.write(f"backend={backend_name}\n")
                f.write(f"model={model_name}\n")
                if input_tokens is not None:
                    f.write(f"input_tokens={input_tokens}\n")
                if output_tokens is not None:
                    f.write(f"output_tokens={output_tokens}\n")
                if extra:
                    for key, value in extra.items():
                        if value is not None:
                            f.write(f"{key}={value}\n")
                f.write("[PROMPT]\n")
                f.write(prompt)
                if not prompt.endswith("\n"):
                    f.write("\n")
                f.write("[OUTPUT]\n")
                f.write(output)
                if not output.endswith("\n"):
                    f.write("\n")
                f.write("\n")
        except OSError as exc:
            print(f"[LLM Trace Warning] Failed to write trace log to {trace_path}: {exc}")
