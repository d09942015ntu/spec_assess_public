from .base import LLMBackend


class LocalModelBackend(LLMBackend):
    """HuggingFace model loaded directly from a local directory via transformers."""

    def __init__(self, model_path: str, max_new_tokens: int = 512):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required for local model loading.\n"
                "Install with: pip install transformers torch"
            ) from exc

        print(f"[Local] Loading model from: {self.model_path}")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map="auto",
            torch_dtype=torch.float16,
        )

    def generate(self, prompt: str) -> tuple[str, int, int]:
        import torch

        self._load()

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        input_token_count = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0][input_token_count:]
        output_token_count = len(generated_ids)
        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        print(
            f"[Local | {self.model_path}]  "
            f"Input tokens: {input_token_count}  |  Output tokens: {output_token_count}"
        )
        self.log_exchange(
            backend_name="local",
            model_name=self.model_path,
            prompt=prompt,
            output=text,
            input_tokens=input_token_count,
            output_tokens=output_token_count,
        )
        return text, input_token_count, output_token_count
