"""
Model wrappers for AegisAI.

Provides adapter classes connecting ML/DL/LLM frameworks to the
AegisAI trust and reliability pipeline.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from aegis.wrappers.base import BaseModelWrapper
from aegis.wrappers.sklearn_wrapper import SklearnWrapper

if TYPE_CHECKING:
    from aegis.wrappers.catboost_wrapper import CatBoostWrapper
    from aegis.wrappers.gemini_wrapper import GeminiWrapper
    from aegis.wrappers.huggingface_wrapper import HuggingFaceWrapper
    from aegis.wrappers.lightgbm_wrapper import LightGBMWrapper
    from aegis.wrappers.ollama_wrapper import OllamaWrapper
    from aegis.wrappers.openai_wrapper import OpenAIWrapper
    from aegis.wrappers.pytorch_wrapper import PyTorchWrapper
    from aegis.wrappers.tensorflow_wrapper import TensorFlowWrapper
    from aegis.wrappers.xgboost_wrapper import XGBoostWrapper

# Imported on first use, so that ``import aegis`` does not load every ML
# framework that happens to be installed.
_LAZY = {
    "XGBoostWrapper": "xgboost_wrapper",
    "LightGBMWrapper": "lightgbm_wrapper",
    "CatBoostWrapper": "catboost_wrapper",
    "PyTorchWrapper": "pytorch_wrapper",
    "TensorFlowWrapper": "tensorflow_wrapper",
    "HuggingFaceWrapper": "huggingface_wrapper",
    "OllamaWrapper": "ollama_wrapper",
    "OpenAIWrapper": "openai_wrapper",
    "GeminiWrapper": "gemini_wrapper",
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)


__all__ = [
    "BaseModelWrapper",
    "SklearnWrapper",
    "XGBoostWrapper",
    "LightGBMWrapper",
    "CatBoostWrapper",
    "PyTorchWrapper",
    "TensorFlowWrapper",
    "HuggingFaceWrapper",
    "OllamaWrapper",
    "OpenAIWrapper",
    "GeminiWrapper",
]
