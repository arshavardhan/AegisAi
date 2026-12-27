"""
Unit tests for non-tabular, deep learning, NLP, and LLM wrappers.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from aegis.core.exceptions import ModelCompatibilityError
from aegis.core.model import AegisModel
from aegis.wrappers.base import BaseModelWrapper
from aegis.wrappers.huggingface_wrapper import HuggingFaceWrapper
from aegis.wrappers.ollama_wrapper import OllamaWrapper
from aegis.wrappers.openai_wrapper import OpenAIWrapper
from aegis.wrappers.pytorch_wrapper import PyTorchWrapper
from aegis.wrappers.tensorflow_wrapper import TensorFlowWrapper
from aegis.wrappers.xgboost_wrapper import XGBoostWrapper
from aegis.wrappers.lightgbm_wrapper import LightGBMWrapper
from aegis.wrappers.catboost_wrapper import CatBoostWrapper


# =====================================================================
# PyTorchWrapper Tests
# =====================================================================

def test_pytorch_wrapper_without_torch_raises_import_error():
    with patch("aegis.wrappers.pytorch_wrapper.torch", None):
        with pytest.raises(ImportError, match="PyTorch is not installed"):
            PyTorchWrapper(MagicMock())


def test_pytorch_wrapper_inference_and_calibration():
    # Create a mock torch module
    mock_torch = MagicMock()
    mock_nn_module = type("MockModule", (object,), {})
    mock_torch.nn.Module = mock_nn_module
    mock_torch.Tensor = type("MockTensor", (object,), {})

    # Model mock
    model = MagicMock(spec=mock_nn_module)
    model.eval = MagicMock()

    # Model output mock
    raw_logits = MagicMock()
    model.return_value = raw_logits

    # Softmax mock returning a tensor with cpu().numpy()
    softmax_tensor = MagicMock()
    softmax_tensor.cpu().numpy.return_value = np.array([[0.2, 0.8], [0.7, 0.3]])
    mock_torch.softmax.return_value = softmax_tensor
    mock_torch.no_grad = MagicMock

    # Tensor conversion mock
    mock_tensor = MagicMock()
    mock_torch.tensor.return_value = mock_tensor
    mock_torch.float32 = "float32"

    with patch("aegis.wrappers.pytorch_wrapper.torch", mock_torch):
        wrapper = PyTorchWrapper(model, classes=["cat", "dog"])
        assert wrapper.framework == "pytorch"
        assert list(wrapper.classes()) == ["cat", "dog"]

        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        probs = wrapper.predict_proba(X)
        assert probs.shape == (2, 2)
        np.testing.assert_allclose(probs, [[0.2, 0.8], [0.7, 0.3]])

        # Test calibration on PyTorch wrapper
        X_val = np.array([[1.0, 2.0], [3.0, 4.0]])
        y_val = np.array(["cat", "dog"])
        wrapper.calibrate(X_val, y_val, method="sigmoid")
        assert wrapper.is_calibrated

        calibrated_probs = wrapper.predict_proba(X)
        assert calibrated_probs.shape == (2, 2)
        np.testing.assert_allclose(calibrated_probs.sum(axis=1), 1.0)


# =====================================================================
# TensorFlowWrapper Tests
# =====================================================================

def test_tensorflow_wrapper_without_tf_raises_import_error():
    with patch("aegis.wrappers.tensorflow_wrapper.tf", None):
        with pytest.raises(ImportError, match="TensorFlow is not installed"):
            TensorFlowWrapper(MagicMock())


def test_tensorflow_wrapper_inference_and_calibration():
    class MockKerasModel:
        def predict(self, x, verbose=0):
            pass

    mock_tf = MagicMock()
    mock_tf.keras.Model = MockKerasModel

    model = MagicMock(spec=MockKerasModel)
    # Return 1D sigmoid probability vector: [0.8, 0.3]
    model.predict.return_value = np.array([0.8, 0.3])

    with patch("aegis.wrappers.tensorflow_wrapper.tf", mock_tf):
        wrapper = TensorFlowWrapper(model, classes=[0, 1])
        assert wrapper.framework == "tensorflow"
        assert list(wrapper.classes()) == [0, 1]

        X = np.array([[10.0, 20.0], [30.0, 40.0]])
        probs = wrapper.predict_proba(X)
        # Should be expanded to 2D binary: [[0.2, 0.8], [0.7, 0.3]]
        assert probs.shape == (2, 2)
        np.testing.assert_allclose(probs[0], [0.2, 0.8])
        np.testing.assert_allclose(probs[1], [0.7, 0.3])

        # Test calibration
        wrapper.calibrate(X, np.array([1, 0]), method="sigmoid")
        assert wrapper.is_calibrated
        cal_probs = wrapper.predict_proba(X)
        assert cal_probs.shape == (2, 2)
        np.testing.assert_allclose(cal_probs.sum(axis=1), 1.0)


# =====================================================================
# HuggingFaceWrapper Tests
# =====================================================================

def test_huggingface_wrapper_without_transformers_raises_import_error():
    with patch("aegis.wrappers.huggingface_wrapper.Pipeline", None):
        with pytest.raises(ImportError, match="Transformers is not installed"):
            HuggingFaceWrapper(MagicMock())


def test_huggingface_wrapper_inference_and_calibration():
    class MockPipeline:
        task = "text-classification"
        def __call__(self, X):
            pass

    pipeline = MagicMock(spec=MockPipeline)
    pipeline.task = "text-classification"

    # Mock output of a text-classification pipeline
    pipeline.return_value = [
        {"label": "POSITIVE", "score": 0.95},
        {"label": "NEGATIVE", "score": 0.80},
    ]

    with patch("aegis.wrappers.huggingface_wrapper.Pipeline", MockPipeline):
        wrapper = HuggingFaceWrapper(pipeline, classes=["NEGATIVE", "POSITIVE"])
        assert wrapper.framework == "huggingface"
        assert list(wrapper.classes()) == ["NEGATIVE", "POSITIVE"]

        texts = ["I love this product!", "This broke after one day."]
        preds = wrapper.predict(texts)
        assert list(preds) == ["POSITIVE", "NEGATIVE"]

        probs = wrapper.predict_proba(texts)
        assert probs.shape == (2, 2)
        np.testing.assert_allclose(probs, [[0.05, 0.95], [0.80, 0.20]], atol=1e-4)

        # Test calibration
        wrapper.calibrate(texts, ["POSITIVE", "NEGATIVE"], method="sigmoid")
        assert wrapper.is_calibrated
        cal_probs = wrapper.predict_proba(texts)
        assert cal_probs.shape == (2, 2)
        np.testing.assert_allclose(cal_probs.sum(axis=1), 1.0)


# =====================================================================
# OllamaWrapper Tests
# =====================================================================

def test_ollama_wrapper_without_client_raises_import_error():
    with patch("aegis.wrappers.ollama_wrapper.Client", None):
        with pytest.raises(ImportError, match="Ollama package is not installed"):
            OllamaWrapper("llama3")


def test_ollama_wrapper_generation_and_chat():
    mock_client_cls = MagicMock()
    mock_client_inst = MagicMock()
    mock_client_cls.return_value = mock_client_inst

    mock_client_inst.chat.return_value = {
        "message": {"content": "Hello! I am Llama 3."}
    }

    with patch("aegis.wrappers.ollama_wrapper.Client", mock_client_cls):
        wrapper = OllamaWrapper("llama3")
        assert wrapper.framework == "ollama"

        # Test generate / predict
        text = wrapper.generate("Hello")
        assert text == "Hello! I am Llama 3."

        pred_array = wrapper.predict("Hello")
        assert pred_array[0] == "Hello! I am Llama 3."

        # No invented probabilities
        with pytest.raises(ModelCompatibilityError):
            wrapper.predict_proba("Hello")

        # Test chat
        chat_resp = wrapper.chat([{"role": "user", "content": "Hi"}])
        assert chat_resp == "Hello! I am Llama 3."


# =====================================================================
# OpenAIWrapper Tests
# =====================================================================

def test_openai_wrapper_without_package_raises_import_error():
    with patch("aegis.wrappers.openai_wrapper.OpenAI", None):
        with pytest.raises(ImportError, match="OpenAI package is not installed"):
            OpenAIWrapper(model="gpt-4o", api_key="sk-test")


def test_openai_wrapper_generation_and_chat():
    mock_openai_cls = MagicMock()
    mock_client_inst = MagicMock()
    mock_openai_cls.return_value = mock_client_inst

    mock_choice = MagicMock()
    mock_choice.message.content = "I am GPT-4o."
    mock_completion = MagicMock()
    mock_completion.choices = [mock_choice]
    mock_client_inst.chat.completions.create.return_value = mock_completion

    with patch("aegis.wrappers.openai_wrapper.OpenAI", mock_openai_cls):
        wrapper = OpenAIWrapper(model="gpt-4o", api_key="sk-fake-key")
        assert wrapper.framework == "openai"

        text = wrapper.generate("Hello")
        assert text == "I am GPT-4o."

        pred_array = wrapper.predict("Hello")
        assert pred_array[0] == "I am GPT-4o."

        with pytest.raises(ModelCompatibilityError):
            wrapper.predict_proba("Hello")
        with pytest.raises(ModelCompatibilityError, match="generates text"):
            AegisModel(wrapper)

        chat_resp = wrapper.chat([{"role": "user", "content": "Hi"}])
        assert chat_resp == "I am GPT-4o."


# =====================================================================
# XGBoost / LightGBM / CatBoost Calibration Verification
# =====================================================================

def test_xgboost_wrapper_calibration_applied():
    class MockXGBClassifier:
        def predict(self, X):
            pass
        def predict_proba(self, X):
            pass

    mock_xgb = MagicMock()
    mock_xgb.XGBClassifier = MockXGBClassifier
    mock_xgb.XGBRegressor = type("MockXGBRegressor", (object,), {})

    model = MagicMock(spec=MockXGBClassifier)
    model.predict_proba.return_value = np.array([[0.1, 0.9], [0.8, 0.2]])
    model.predict.return_value = np.array([1, 0])
    model.classes_ = np.array([0, 1])

    with patch("aegis.wrappers.xgboost_wrapper.xgb", mock_xgb):
        wrapper = XGBoostWrapper(model)
        X_val = np.array([[1.0, 2.0], [3.0, 4.0]])
        wrapper.calibrate(X_val, np.array([1, 0]), method="sigmoid")
        assert wrapper.is_calibrated

        calibrated = wrapper.predict_proba(X_val)
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)


def test_lightgbm_wrapper_calibration_applied():
    class MockLGBMClassifier:
        def predict(self, X):
            pass
        def predict_proba(self, X):
            pass

    model = MagicMock(spec=MockLGBMClassifier)
    model.predict_proba.return_value = np.array([[0.15, 0.85], [0.75, 0.25]])
    model.predict.return_value = np.array([1, 0])
    model.classes_ = np.array([0, 1])

    with patch("aegis.wrappers.lightgbm_wrapper.LGBMClassifier", MockLGBMClassifier):
        wrapper = LightGBMWrapper(model)
        X_val = np.array([[1.0, 2.0], [3.0, 4.0]])
        wrapper.calibrate(X_val, np.array([1, 0]), method="sigmoid")
        assert wrapper.is_calibrated

        calibrated = wrapper.predict_proba(X_val)
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)


def test_catboost_wrapper_calibration_applied():
    class MockCatBoostClassifier:
        def predict(self, X):
            pass
        def predict_proba(self, X):
            pass

    model = MagicMock(spec=MockCatBoostClassifier)
    model.predict_proba.return_value = np.array([[0.12, 0.88], [0.82, 0.18]])
    model.predict.return_value = np.array([1, 0])
    model.classes_ = np.array([0, 1])

    with patch("aegis.wrappers.catboost_wrapper.CatBoostClassifier", MockCatBoostClassifier):
        wrapper = CatBoostWrapper(model)
        X_val = np.array([[1.0, 2.0], [3.0, 4.0]])
        wrapper.calibrate(X_val, np.array([1, 0]), method="sigmoid")
        assert wrapper.is_calibrated

        calibrated = wrapper.predict_proba(X_val)
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)


# =====================================================================
# AegisModel accepts any BaseModelWrapper directly
# =====================================================================

def test_aegis_model_accepts_wrapper_directly():
    class CustomWrapper(BaseModelWrapper):
        @property
        def framework(self) -> str:
            return "custom"

        def predict(self, X):
            return np.array([1] * len(X))

        def predict_proba(self, X):
            return np.array([[0.2, 0.8]] * len(X))

        def classes(self):
            return np.array([0, 1])

    dummy_model = MagicMock()
    dummy_model.predict = MagicMock(return_value=np.array([1]))
    dummy_model.predict_proba = MagicMock(return_value=np.array([[0.2, 0.8]]))

    custom_wrapper = CustomWrapper(dummy_model)
    aegis = AegisModel(custom_wrapper)
    assert aegis.wrapper is custom_wrapper
    assert aegis.model is dummy_model
    assert aegis.wrapper.framework == "custom"
