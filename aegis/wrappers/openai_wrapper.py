"""
OpenAI model wrapper.

This wrapper adapts OpenAI chat models to the
AegisAI BaseModelWrapper interface.

Supported:
    - gpt-4o
    - gpt-4.1
    - gpt-5
    - Future chat-based OpenAI models

Requires:
    pip install openai
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from aegis.core.exceptions import (
    ModelCompatibilityError,
    PredictionError,
)
from aegis.core.types import (
    ModelInput,
    ProbabilityVector,
)
from aegis.wrappers.base import BaseModelWrapper


class OpenAIWrapper(BaseModelWrapper):
    """
    Wrapper for OpenAI chat models.
    """

    supports_reliability_pipeline = False

    @property
    def framework(self) -> str:
        return "openai"

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: float = 30.0,
    ) -> None:
        if OpenAI is None:
            raise ImportError(
                "OpenAI package is not installed.\n"
                "Install with: pip install openai"
            )

        if not api_key:
            raise ModelCompatibilityError(
                "An OpenAI API key is required."
            )

        self.client = OpenAI(api_key=api_key, timeout=timeout)

        super().__init__(model)

        self.validate()

    def validate(self) -> None:
        """
        Validate the supplied model name.
        """
        if not isinstance(self.model, str):
            raise ModelCompatibilityError(
                "Model name must be a string."
            )

    def _complete(self, prompt: str) -> str:
        """Send one prompt and return the generated text."""
        return self.chat([{"role": "user", "content": str(prompt)}])

    def predict(
        self,
        X: ModelInput,
    ) -> np.ndarray:
        """
        Generate a response for a prompt or for each of several prompts.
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
            "OpenAIWrapper cannot provide class probabilities. "
            "AegisAI does not read token log-probabilities yet."
        )

    def generate(
        self,
        prompt: str,
    ) -> str:
        """
        Generate text from a prompt.
        """
        return self._complete(prompt)

    def chat(
        self,
        messages: list[dict[str, Any]],
    ) -> str:
        """
        Multi-turn chat.

        Args:
            messages:
                OpenAI chat-format messages.

        Returns:
            Assistant response.
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
            )

            return response.choices[0].message.content or ""

        except Exception as exc:
            raise PredictionError(
                f"Chat request failed: {exc}"
            ) from exc

    def embedding(
        self,
        text: str,
    ):
        """
        Placeholder for embedding support.

        Future versions will integrate the
        embeddings API.
        """
        raise NotImplementedError(
            "Embedding support will be added in v0.2."
        )

    def __repr__(self) -> str:
        return (
            f"OpenAIWrapper("
            f"model='{self.model}')"
        )