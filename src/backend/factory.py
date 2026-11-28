import os

from .base import LLMBackend
from .cloud import CloudBackend
from .local_model import LocalModelBackend


class BackendFactory:
    @staticmethod
    def from_config(task_cfg: dict, api_cfg: dict) -> LLMBackend:
        """
        Create an LLMBackend from config dicts.

        Args:
            task_cfg: Task-level config section (e.g. config["rtl2spec"]).
                      Must contain a "mode" key ("cloud" or "local").
            api_cfg:  Global API config section (config["api"]).
                      Used for shared base_url, api key, and fallback model.
        """
        mode = task_cfg.get("mode", "cloud")

        if mode == "cloud":
            cloud_cfg = task_cfg.get("cloud", {})
            api_key = os.environ.get("OPENROUTER_API_KEY") or api_cfg.get("key", "")
            base_url = api_cfg.get("base_url", "https://openrouter.ai/api/v1")
            model = cloud_cfg.get("model") or api_cfg.get("judge_model", "openai/gpt-4o")
            max_tokens = cloud_cfg.get("max_tokens")
            return CloudBackend(model=model, api_key=api_key, base_url=base_url, max_tokens=max_tokens)

        if mode == "local":
            local_cfg = task_cfg.get("local", {})
            model_path = local_cfg.get("model_path")
            if not model_path:
                raise ValueError(
                    "For local mode, set local.model_path (HuggingFace model directory) in config/config.yaml"
                )
            return LocalModelBackend(
                model_path=model_path,
                max_new_tokens=local_cfg.get("max_new_tokens", 512),
            )

        raise ValueError(f"Unknown backend mode: {mode!r}. Expected 'cloud' or 'local'.")
