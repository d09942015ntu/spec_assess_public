from abc import ABC, abstractmethod

from ..backend.base import LLMBackend


class Task(ABC):
    def __init__(self, backend: LLMBackend):
        self._backend = backend

    @abstractmethod
    def run(self, input_text: str) -> str:
        """Execute the task and return the string result."""
