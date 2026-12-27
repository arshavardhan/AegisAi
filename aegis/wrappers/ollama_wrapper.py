"""
Ollama model wrapper.

This wrapper adapts locally running Ollama models to the
AegisAI BaseModelWrapper interface.

Supported:
    - llama3
    - mistral
    - gemma
    - qwen
    - deepseek
    - Any Ollama chat model

Requires:
    pip install ollama
"""

from __future__ import annotations


import numpy as np

try:
    from ollama import Client
except ImportError:
    Client = None

from aegis.core.exceptions import (
    ModelCompatibilityError,
    PredictionError,
)
from aegis.core.types import ModelInput, ProbabilityVector
from aegis.wrappers.base import BaseModelWrapper


class OllamaWrapper(BaseModelWrapper):
    """
    Wrapper for Ollama chat models.
    """

    supports_reliability_pipeline = False

    @property
    def framework(self) -> str:
        return "ollama"

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        if Client is None:
            raise ImportError(
                "Ollama package is not installed.\n"
                "Install with: pip install ollama"
            )

        self.client = Client(host=host, timeout=timeout)

        super().__init__(model)

    def validate(self) -> None:
        """
        Validate the supplied model name.
        """
        if not isinstance(self.model, str):
            raise ModelCompatibilityError(
                "Ollama model must be specified as a string."
            )

    def _complete(self, prompt: str) -> str:
        """Send one prompt and return the generated text."""
        return self.chat([{"role": "user", "content": str(prompt)}])

    def predict(
        self,
        X: ModelInput,
    ) -> np.ndarray:
        """
        Generate text for a prompt or for each of several prompts.
        """
        prompts = X if isinstance(X, (list, tuple, np.ndarray)) else [X]
        return np.asarray([self._complete(prompt) for prompt in prompts])

    def predict_proba(
        self,
        X: ModelInput,
    ) -> ProbabilityVector:
        """
        Not available: a generated answer has no class distribution.

        Raises:
            ModelCompatibilityError: Always.
        """
        raise ModelCompatibilityError(
            "OllamaWrapper cannot provide class probabilities. "
            "Ollama chat responses carry no class probabilities."
        )

    def generate(
        self,
        prompt: str,
    ) -> str:
        """
        Convenience method returning plain text.
        """
        return self._complete(prompt)

    def chat(
        self,
        messages: list[dict],
    ) -> str:
        """
        Multi-turn chat.
        """
        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
            )

            return response["message"]["content"]

        except Exception as exc:
            raise PredictionError(
                f"Chat failed: {exc}"
            ) from exc

    def embeddings(
        self,
        text: str,
    ):
        """
        Placeholder for future embedding support.
        """
        raise NotImplementedError(
            "Embedding support will be added in v0.2."
        )

    def __repr__(self) -> str:
        return (
            f"OllamaWrapper("
            f"model='{self.model}')"
        )