# 🛡️ AegisAI

### A Reliability & Trust Layer for Machine Learning Predictions

AegisAI is a lightweight, modular reliability layer that evaluates **how trustworthy a machine-learning prediction is** before it reaches a downstream application.

Instead of treating every model prediction as equally reliable, AegisAI analyzes multiple signals—including **confidence, predictive uncertainty, and out-of-distribution (OOD) risk**—and converts them into a structured trust assessment.

> **Your model makes the prediction. AegisAI evaluates whether that prediction should be trusted.**

---

## Why AegisAI?

Machine-learning models can produce predictions even when:

* The model is uncertain.
* The input is significantly different from its training data.
* The predicted probability is misleading.
* The prediction should be reviewed rather than automatically accepted.

Traditional ML pipelines often expose only:

```text
prediction → application
```

AegisAI introduces a reliability layer:

```text
                    ┌─────────────────────┐
                    │       Input         │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     ML Model        │
                    └──────────┬──────────┘
                               │
                               ▼
                  ┌─────────────────────────┐
                  │   AegisAI Reliability   │
                  │        Engine           │
                  ├─────────────────────────┤
                  │ • Confidence            │
                  │ • Uncertainty           │
                  │ • OOD Risk              │
                  │ • Trust Scoring         │
                  └────────────┬────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Trust Score      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Risk + Recommendation│
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Prediction Report   │
                    └─────────────────────┘
```

---

## Current Status

**Version: `0.5.0`**

AegisAI scores **classification** models that expose class probabilities. Regressors and text-generating models are rejected with an error, because they have no class distribution to assess.

### Implemented

* Confidence, normalized entropy and Z-score OOD detection
* Configurable trust score, risk level and recommendation
* Probability calibration (sigmoid and isotonic)
* Wrappers for scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch, TensorFlow/Keras and Hugging Face text classification
* Batch prediction, dataset audit and a thread-safe rolling monitor
* Saving and loading with optional signatures
* REST API with authentication and Docker image
* Standalone statistical drift detectors
* AegisAI Cloud: multi-tenant service with trained models, an investigating agent, human review, live validation, alerts, plan limits and billing ([guide](docs/cloud.md))

### Known limitations

* The Z-score detector looks at one feature at a time. It misses unusual *combinations* of normal values and does not stop adversarial inputs.
* With many features, a fixed threshold of 3 flags many normal rows. Use `ZScoreOODDetector(reference_flag_rate=0.01)` to derive the threshold from your data.
* Rows containing missing values are rejected, even for models that accept them.
* The trust weights and thresholds are defaults, not tuned values. Validate them on your own data with `audit()` before automating decisions.
* In the library, drift detectors are not connected to `RealtimeMonitor` or the trust score. AegisAI Cloud monitors drift live.
* `GeminiWrapper.audit_generation()` is a keyword heuristic, not a measurement. The OpenAI and Ollama wrappers only generate text.

---

## Core Reliability Signals

### 1. Confidence

AegisAI uses the probability the model assigns to the class it predicted, after calibration when that is active.

```text
confidence = probability of the predicted class
```

Higher confidence generally indicates that the model strongly favors one class.

Confidence alone is **not treated as sufficient evidence of reliability**.

---

### 2. Uncertainty

AegisAI uses normalized Shannon entropy to measure predictive uncertainty.

```text
Low entropy  → model is more decisive
High entropy → model is more uncertain
```

This allows AegisAI to distinguish between predictions that have similar confidence characteristics but different probability distributions.

---

### 3. Out-of-Distribution Risk

AegisAI currently provides a lightweight Z-score based OOD detector.

The detector learns feature statistics from reference data and evaluates how far new observations deviate from those statistics.

The raw detector distance is kept separate from the normalized OOD risk used by the trust-scoring system.

> The current OOD detector is intentionally a lightweight baseline. It is not presented as a universal OOD detection solution.

---

## Trust Score

AegisAI combines the reliability signals into a normalized score between `0` and `1`.

The current default configuration uses:

| Signal      | Weight |
| ----------- | -----: |
| Confidence  |   0.50 |
| Uncertainty |   0.30 |
| OOD Risk    |   0.20 |

Conceptually:

```text
Trust
  │
  ├── Model Confidence
  ├── Predictive Uncertainty
  └── OOD Risk
          │
          ▼
     Trust Scoring
          │
          ▼
    Risk Classification
          │
          ▼
    Recommendation
```

An out-of-distribution input is never auto-approved, whatever the weights are.

Drift is deliberately not included in the current trust score because live drift monitoring is not yet connected to the prediction pipeline.

---

## Quick Start

### Installation

Clone the repository:

```bash
git clone https://github.com/arshavardhan/AegisAi.git
cd AegisAi
```

Install AegisAI:

```bash
pip install .
```

For development:

```bash
pip install -e ".[dev]"
```

---

## Basic Usage

AegisAI can wrap a supported classification model and evaluate its predictions.

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel


# Load data
X, y = load_iris(return_X_y=True)

# Train your ML model
classifier = LogisticRegression(max_iter=500)
classifier.fit(X, y)

# Create AegisAI reliability layer
model = AegisModel(classifier)

# Fit AegisAI's reference reliability components
model.fit(X)

# Evaluate a prediction
report = model.predict(X[:1])

print(report.summary())
```

Example output:

```text
Prediction=0,
Confidence=0.982,
Uncertainty=0.084,
OOD=False,
OOD Risk=0.447,
Trust=0.876,
Risk=LOW,
Recommendation=Auto Approve
```

The exact values depend on the model and input.

---

## Structured Prediction Reports

AegisAI returns a structured `PredictionReport` instead of an unstructured result.

A report contains:

```text
prediction
confidence
uncertainty
ood
ood_score
trust_score
risk_level
recommendation
metadata
```

Reports can be consumed as Python dictionaries:

```python
data = report.to_dict()
```

Or serialized as JSON:

```python
print(report.to_json())
```

This makes AegisAI suitable for integration with downstream applications, APIs, monitoring systems, and decision pipelines.

---

## Batch Prediction

AegisAI also supports evaluating multiple samples:

```python
reports = model.predict_batch(X[:10])

for report in reports:
    print(report.summary())
```

Each input receives an independent reliability assessment.

---

## Calibration, Saving and Loading

```python
model.calibrate(X_validation, y_validation)  # data the model was not trained on
model.save("models/model.aegis")

model = AegisModel.load("models/model.aegis")
```

> **Artifacts are Python pickles: loading one can execute code.** Only load files you trust. Set `AEGIS_ARTIFACT_KEY` where you save and where you load, and altered or unsigned files are refused before they are opened.

Load artifacts with the scikit-learn version they were saved with.

---

## REST API

```bash
pip install ".[api]"
python scripts/run_api_server.py --demo          # synthetic model, to try it out
AEGIS_MODEL_PATH=models/model.aegis python -m aegis.api
```

With Docker, put your artifact at `models/production_model.aegis`, copy `.env.example` to `.env`, fill it in, and run `docker compose up --build`.

```bash
curl http://localhost:8000/v1/predict \
  -H "X-API-Key: $AEGIS_API_KEY" -H "Content-Type: application/json" \
  -d '{"sample": [5.1, 3.5, 1.4, 0.2]}'
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | The process is running |
| `GET /ready` | A model is loaded (503 otherwise) |
| `POST /v1/predict` | Evaluate one sample |
| `POST /v1/predict/batch` | Evaluate many samples in one model call |
| `POST /v1/audit` | Reliability audit, with optional labels |
| `GET /v1/metrics` | Rolling metrics of this process |
| `POST /v1/model/reload` | Reload the model (admin key) |

A sample is a list, or an object of named features if the model was fitted on a DataFrame.

| Variable | Meaning | Default |
| --- | --- | --- |
| `AEGIS_MODEL_PATH` | Artifact loaded at startup | none |
| `AEGIS_API_KEY` | Required in `X-API-Key`; **unset means open** | none |
| `AEGIS_ADMIN_KEY` | Required in `X-Admin-Key`; unset disables reload | none |
| `AEGIS_MODEL_DIR` | Directory for reloading with `?artifact=<file name>` | none |
| `AEGIS_ARTIFACT_KEY` | Signs and verifies artifacts | none |
| `AEGIS_MAX_BATCH_SIZE` | Samples per request | 1000 |
| `AEGIS_MAX_BODY_BYTES` | Request size | 10485760 |
| `AEGIS_LOG_LEVEL` | Log level | INFO |
| `HOST`, `PORT` | Listening address | 127.0.0.1, 8000 |
| `WORKERS` | Processes; reload needs 1 | 1 |

The service does not provide TLS or rate limiting. Run it behind a reverse proxy or gateway that does. Metrics and reloads are per process, so scale with more containers rather than more workers.

---

## Design Philosophy

AegisAI is built around five principles.

### 1. Model-Agnostic Reliability

Reliability logic should remain separate from the underlying ML estimator.

### 2. Explicit Signals

Confidence, uncertainty, and distribution risk should remain independently observable.

### 3. Deterministic Decisions

Given the same reliability signals and configuration, AegisAI should produce the same trust decision.

### 4. Small Public API

Users should be able to evaluate model reliability without needing to understand AegisAI's internal implementation.

### 5. Honest Capability Boundaries

AegisAI should clearly distinguish between:

```text
Implemented
    ↓
Experimental
    ↓
Planned
```

The project does not claim reliability capabilities that it has not actually implemented or evaluated.

---

## Architecture

```text
aegis/
│
├── api/
│   └── REST service
│
├── calibration/
│   └── Probability calibration
│
├── cloud/
│   └── Multi-tenant service and dashboard
│
├── config/
│   └── Configuration and scoring settings
│
├── core/
│   ├── Pipeline, Artifacts, Audit
│   ├── Prediction Reports
│   ├── Exceptions
│   └── Enums
│
├── drift/
│   └── Drift detection components
│
├── monitoring/
│   └── Rolling metrics and alerts
│
├── ood/
│   └── Out-of-distribution detection
│
├── recommendation/
│   └── Reliability-based recommendations
│
├── scoring/
│   └── Trust-score calculation
│
├── uncertainty/
│   ├── Confidence estimation
│   └── Entropy estimation
│
└── wrappers/
    ├── Base model interface
    └── One adapter per framework
```

The public API is intentionally kept small while the reliability components remain modular.

---

## Reliability Pipeline

The core pipeline follows:

```text
Model
  │
  ▼
Prediction
  │
  ├───────────────┐
  ▼               ▼
Confidence     Probability
                  │
                  ▼
              Uncertainty
                  │
Input ────────────┤
  │               ▼
  └──────────► OOD Detection
                  │
                  ▼
             Trust Scoring
                  │
                  ▼
          Risk Classification
                  │
                  ▼
            Recommendation
                  │
                  ▼
          PredictionReport
```

---

## Roadmap

### v0.1 — ML Reliability Core

* [x] Scikit-learn wrapper
* [x] Confidence estimation
* [x] Entropy-based uncertainty
* [x] Z-score OOD detection
* [x] Trust aggregation
* [x] Risk classification
* [x] Recommendation engine
* [x] Structured prediction reports
* [x] Batch prediction
* [x] Tests and CI

### v0.2 — Extended Reliability

* [x] Probability calibration
* [ ] Additional OOD detection strategies
* [ ] Regression reliability
* [x] Improved model capability detection
* [ ] Expanded reliability configuration
* [ ] Reliability evaluation benchmarks

### v0.3 — Monitoring & AI Reliability

* [ ] Prediction logging
* [x] Production drift monitoring
* [ ] Trust-score trend analysis
* [ ] Reliability monitoring
* [ ] LLM reliability adapters
* [ ] Safety evaluation modules

### v1.0 — Production Reliability Platform

* [x] FastAPI service
* [x] Docker deployment
* [ ] Plugin architecture
* [x] Production deployment guidance
* [ ] Comprehensive reliability benchmarks
* [ ] Monitoring integrations

---

## Testing

Run the test suite:

```bash
pytest
```

Run with coverage:

```bash
pytest --cov=aegis
```

AegisAI also uses GitHub Actions for automated CI across supported Python versions.

---

## Python Support

AegisAI currently targets:

```text
Python 3.10
Python 3.11
Python 3.12
Python 3.13
```

The package currently requires:

```text
Python >= 3.10, < 3.14
```

---

## Project Goals

AegisAI is not intended to replace machine-learning models.

Its goal is to answer a different question:

> **"How much should we trust this prediction?"**

The long-term goal is to provide a common reliability interface that can sit between machine-learning systems and applications that depend on their predictions.

```text
              ML Systems
                  │
                  ▼
             ┌─────────┐
             │ AegisAI │
             └────┬────┘
                  │
       ┌──────────┼──────────┐
       ▼          ▼          ▼
   Applications  APIs    Monitoring
```

---

## Contributing

Contributions are welcome.

Before making significant architectural changes, please open an issue to discuss the proposed change and maintain a coherent public API.

For smaller improvements:

1. Fork the repository.
2. Create a feature branch.
3. Add or update tests.
4. Run the test suite.
5. Submit a pull request.

---

## License

AegisAI is released under the **MIT License**.

See [`LICENSE`](LICENSE) for details.

---

## Repository

**GitHub:** https://github.com/arshavardhan/AegisAi

**AegisAI — making ML predictions more observable, explainable, and trustworthy.**
