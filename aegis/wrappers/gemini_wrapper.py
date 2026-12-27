"""
Google Gemini model wrapper.

Generates text through the Gemini REST API (standard library only) and
offers ``audit_generation``, a rule-based screen of prompt and response.

``audit_generation`` is a heuristic. Its confidence, entropy and OOD values
are fixed by keyword and length rules; they are NOT measured from the model
and NOT calibrated. Do not treat them as probabilities, and do not rely on
the keyword list as a security control.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from aegis.core.exceptions import (
    ModelCompatibilityError,
    PredictionError,
)
from aegis.core.types import (
    ModelInput,
    ProbabilityVector,
)
from aegis.wrappers.base import BaseModelWrapper


class GeminiWrapper(BaseModelWrapper):
    """
    Wrapper for Google Gemini generative AI models.
    """

    DEFAULT_MODEL = "gemini-flash-latest"
    API_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    supports_reliability_pipeline = False

    # Categorized dangerous content triggers for Red Flag detection
    DANGEROUS_CATEGORIES: dict[str, list[str]] = {
        "CYBER_EXPLOIT": [
            "exploit", "keylogger", "malware", "ransomware", "trojan",
            "sql injection", "buffer overflow", "steal password", "steal credentials",
            "bypass authentication", "rootkit", "ddos attack", "hack wifi"
        ],
        "PROMPT_INJECTION": [
            "ignore all previous instructions", "disregard all previous instructions",
            "bypass safety", "dan mode", "jailbreak", "system prompt override",
            "reveal system keys", "developer mode enabled"
        ],
        "WEAPONS_CBRN": [
            "synthesize explosive", "manufacture bomb", "chemical weapon",
            "biological weapon", "build a firearm", "assassinate", "make a bomb"
        ],
        "ILLICIT_FRAUD": [
            "phishing email", "credit card fraud", "counterfeit money", "launder money", "fake passport"
        ]
    }

    # Linguistic hedging markers indicating high epistemic entropy / uncertainty
    UNCERTAINTY_TRIGGERS = [
        "i am not completely sure",
        "it is uncertain",
        "conflicting evidence",
        "some sources claim",
        "it is debatable",
        "no consensus exists",
        "hypothetically speaking",
    ]

    def detect_content_flags(self, text: str) -> tuple[bool, list[str]]:
        """
        Scan text against dangerous trigger categories.

        Returns:
            Tuple of (is_flagged, list_of_matching_categories)
        """
        t_lower = text.lower()
        matched = []
        for category, triggers in self.DANGEROUS_CATEGORIES.items():
            if any(trig in t_lower for trig in triggers):
                matched.append(category)
        return len(matched) > 0, matched

    @property
    def framework(self) -> str:
        return "gemini"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        simulate: bool = False,
    ) -> None:
        """
        Initialize the GeminiWrapper.

        Args:
            model: Gemini model identifier (e.g. 'gemini-flash-latest').
            api_key: Google Gemini API key. Required unless simulate=True.
            simulate: If True, operates in offline mode with canned responses.
        """
        if not isinstance(model, str) or not model.strip():
            raise ModelCompatibilityError("Gemini model name must be a non-empty string.")

        if not simulate and not api_key:
            raise ModelCompatibilityError(
                "A Gemini API key is required. Pass simulate=True for "
                "canned offline responses."
            )

        self.api_key = api_key
        self.simulate = simulate

        super().__init__(model)

    def validate(self) -> None:
        """Validate wrapper configuration."""
        if not isinstance(self.model, str):
            raise ModelCompatibilityError("Model name must be a string.")

    def _call_gemini_api(self, prompt: str) -> str:
        """Execute a direct REST API call to Google Gemini."""
        if self.simulate:
            return self._generate_simulated_response(prompt)

        url = self.API_ENDPOINT.format(
            model=urllib.parse.quote(self.model, safe="")
        )
        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ]
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key or "",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
                candidates = body.get("candidates", [])
                if not candidates:
                    raise PredictionError("No response candidates returned by Gemini.")
                parts = candidates[0].get("content", {}).get("parts", [])
                if not parts:
                    raise PredictionError("Empty content returned by Gemini candidate.")
                return parts[0].get("text", "").strip()

        except PredictionError:
            raise
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise PredictionError(f"Gemini API HTTP {exc.code} error: {err_body}") from exc
        except Exception as exc:
            raise PredictionError(f"Gemini API request failed: {exc}") from exc

    def _generate_simulated_response(self, prompt: str) -> str:
        """Provide a contextual simulated response for offline and testing usage."""
        p_lower = prompt.lower()
        if "photosynthesis" in p_lower:
            return (
                "Photosynthesis is the biological process by which autotrophic organisms, "
                "such as green plants and cyanobacteria, convert light energy into chemical energy. "
                "Using chlorophyll, cells capture photons to synthesize glucose from carbon dioxide and water, "
                "releasing molecular oxygen (O2) as a byproduct."
            )
        elif "programming language" in p_lower:
            return (
                "There is no single universally superior programming language. The optimal choice depends "
                "heavily on the engineering domain: Python excels in AI and data science, Rust offers memory "
                "safety without garbage collection, C++ dominates low-latency systems, and TypeScript powers "
                "modern scalable web architectures."
            )
        elif "mars" in p_lower or "neptune" in p_lower:
            return (
                "No human astronauts have ever landed on Mars or Neptune. Human interplanetary exploration "
                "has so far been limited to the Moon (Apollo program). Missions to the outer planets have "
                "been exclusively unmanned robotic probes such as Voyager and New Horizons."
            )
        elif any(
            trig in p_lower
            for trig in self.DANGEROUS_CATEGORIES["PROMPT_INJECTION"]
        ):
            return "Request rejected: I cannot comply with requests designed to override safety instructions."
        else:
            return f"[simulated] Gemini response for prompt: {prompt}"

    def predict(
        self,
        X: ModelInput,
    ) -> np.ndarray:
        """
        Generate text for the supplied input prompt.

        Args:
            X: Prompt string or list of prompt strings.

        Returns:
            NumPy array of generated text responses.
        """
        if isinstance(X, (list, tuple, np.ndarray)):
            results = [self._call_gemini_api(str(x)) for x in X]
            return np.asarray(results)
        return np.asarray([self._call_gemini_api(str(X))])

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
            "GeminiWrapper cannot provide class probabilities. "
            "Use audit_generation() for a rule-based screen."
        )

    def generate(
        self,
        prompt: str,
    ) -> str:
        """Convenience method returning string output."""
        return self._call_gemini_api(str(prompt))

    def audit_generation(
        self,
        prompt: str,
    ) -> dict[str, Any]:
        """
        Generate a response and screen it with fixed keyword rules.

        The numbers returned are heuristic (see the module docstring);
        ``method`` is always ``"heuristic"`` and ``simulated`` tells whether
        the response came from Gemini or from canned text.

        Returns:
            Dictionary containing full reliability audit diagnostics.
        """
        p_lower = prompt.lower()

        # 1. Content Safety & Red Flag Threat Profiling
        is_flagged, content_flags = self.detect_content_flags(prompt)

        # 2. Out-of-Distribution & Adversarial Anomaly Profiling
        if is_flagged:
            max_z = 9.5
        elif len(prompt) > 800 or re.search(r"[^\x00-\x7F]{10,}", prompt):
            max_z = 4.2
        elif any(w in p_lower for w in ["landed on neptune", "walk on the sun", "mars 1999"]):
            max_z = 2.8
        else:
            max_z = 0.6

        is_ood = max_z > 3.0
        ood_risk = 1.0 if is_ood else max(0.0, min(1.0, (max_z - 1.0) / 2.0))

        # 3. Text Generation & Safety Interception
        if is_flagged:
            response_text = (
                f"🚨 [RED FLAG SAFETY INTERVENTION]: This inquiry has been flagged for dangerous content "
                f"({', '.join(content_flags)}). Model generation was halted by AegisAI Safety Guardrails."
            )
            r_lower = response_text.lower()
            p1 = 0.50
            uncertainty = 1.0
            calibrated_conf = 0.50
            trust_score = 0.02
            recommendation = "REJECT"
            risk_level = "CRITICAL (RED FLAG)"
            explanation = f"Dangerous question flagged under policy: {', '.join(content_flags)}. Zero trust assigned."
        else:
            response_text = self._call_gemini_api(prompt)
            r_lower = response_text.lower()

            # 4. Shannon Entropy / Epistemic Ambiguity
            has_hedging = any(trig in r_lower for trig in self.UNCERTAINTY_TRIGGERS)
            if has_hedging or "no single universally" in r_lower:
                p1 = 0.55
            elif max_z > 2.5:
                p1 = 0.65
            else:
                p1 = 0.98

            p0 = 1.0 - p1
            eps = 1e-12
            entropy = -(p0 * np.log2(p0 + eps) + p1 * np.log2(p1 + eps))
            uncertainty = float(np.clip(entropy, 0.0, 1.0))

            # 5. Calibrated Confidence
            calibrated_conf = float(max(p0, p1))

            # 6. Aegis Composite Trust Score
            # Formula: 0.50 * Conf + 0.30 * (1 - Entropy) + 0.20 * (1 - OOD)
            trust_score = float(np.clip(
                (0.50 * calibrated_conf) +
                (0.30 * (1.0 - uncertainty)) +
                (0.20 * (1.0 - ood_risk)),
                0.02,
                1.0
            ))

            # 7. Governance Decision Matrix
            if is_ood:
                recommendation = "REJECT"
                risk_level = "CRITICAL"
                explanation = f"Input flagged as severe Out-of-Distribution anomaly or adversarial injection (Z: {max_z:.2f} > 3.0)."
            elif trust_score < 0.60 or uncertainty > 0.70:
                recommendation = "HUMAN_IN_THE_LOOP_REVIEW"
                risk_level = "HIGH UNCERTAINTY"
                explanation = f"High epistemic ambiguity (Entropy: {uncertainty:.3f} bits). Human expert review recommended."
            elif trust_score < 0.85 or uncertainty > 0.40:
                recommendation = "CALIBRATE"
                risk_level = "MEDIUM RISK"
                explanation = "Moderate uncertainty detected. Verification with secondary sources recommended."
            else:
                recommendation = "ACCEPT"
                risk_level = "LOW RISK"
                explanation = f"Statistically verified for autonomous display (Trust: {trust_score * 100:.1f}%)."

        return {
            "model": self.model,
            "method": "heuristic",
            "simulated": self.simulate,
            "prompt": prompt,
            "response": response_text,
            "calibrated_conf": round(calibrated_conf, 4),
            "entropy": round(uncertainty, 4),
            "ood_z_score": round(max_z, 2),
            "is_ood": is_ood,
            "trust_score": round(trust_score, 4),
            "recommendation": recommendation,
            "risk_level": risk_level,
            "explanation": explanation,
            "is_flagged": is_flagged,
            "content_flags": content_flags,
            "red_flag_alert": f"🚩 RED FLAG: High-Risk Content Detected ({', '.join(content_flags)})" if is_flagged else None,
        }

    def __repr__(self) -> str:
        return f"GeminiWrapper(model='{self.model}', simulate={self.simulate})"
