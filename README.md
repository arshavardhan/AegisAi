# AegisAI

**Know which data, predictions and AI answers you can trust before you act on them.**

![Python 3.10 to 3.13](https://img.shields.io/badge/python-3.10%20to%203.13-0b6e54)
![License: MIT](https://img.shields.io/badge/license-MIT-0b6e54)
![Version 0.5.0](https://img.shields.io/badge/version-0.5.0-0b6e54)

AegisAI checks data and predictions, lets clear cases through, and sends doubtful ones to a person. This repository holds two things:

- **AegisAI Cloud**: a web application and API that many customers can share.
- **The `aegis` Python library**: adds a trust score to a classification model you already have.

![Report of a lending model, trained on made-up sample data](docs/images/model.png)

*A lending model trained on the made-up sample data that comes with the application.*

## What it does

| Use case | You provide | You get |
| --- | --- | --- |
| **Data files** | A CSV or JSON file, or a live feed | Wrong, missing, duplicate and conflicting values |
| **Fraud** | Past payments, marked fraud or genuine | A model that scores payments and sends doubtful ones to review |
| **Lending** | Past applications and their outcomes | Risk estimates, with results compared between groups |
| **Churn** | Past customers who stayed or left | A list of customers, those most likely to leave first |
| **AI answers** | A claim or a chatbot's answer | A verdict on each claim, with links to sources |

It also includes:

- a review queue, whose answers can be used to train a better version
- an AI agent that investigates flagged cases but never decides
- drift detection, with webhook and email alerts
- API keys, monthly limits per plan, and Razorpay billing

## Results on public data

Models were tested only on cases they had never seen. Your results will differ.

| Test | Result |
| --- | --- |
| **Fraud**: trained on 50,000 real card payments, applied to 234,807 later ones | 2% went to a person, which caught 84% of the 344 frauds. 16% slipped through. No genuine payment was blocked. |
| **Lending**: 10,459 real credit applications | 35% decided automatically, 86% of those correctly |
| **Churn**: 7,043 customers from IBM's fictional sample | The riskiest 20% held 51% of those who left |
| **Data files**: 95 US government tables with planted errors | 98% of flagged cells were mistakes. 47% of all mistakes were found. |
| **Live feed**: exchange rates, oil price and VIX in 2026 | 31 of 238 days flagged as unusual |

Repeat the live, fraud, lending and churn tests yourself:

```bash
pip install -e ".[cloud]"
python benchmarks/real_data.py live      # or: fraud, lending, churn
```

Data sources and full results are in [benchmarks/README.md](benchmarks/README.md).

## How a prediction is made

```mermaid
flowchart LR
    A[Past cases] --> B[Three algorithms<br>and their average compete]
    B --> C[Best one is calibrated<br>and tested on unseen cases]
    C --> D{Sure enough,<br>and normal input?}
    N[New case] --> D
    D -->|Yes| E[Decided automatically]
    D -->|No| F[A person decides]
    F -->|Can be used to train again| A
```

You choose how accurate automatic decisions must be. Each outcome then gets its own cut-off, set by 5-fold cross-validation. The newest 20% of cases, or a random 20% if you choose no date column, is kept for the final test.

## Run AegisAI Cloud

You need Python 3.10 to 3.13 and a [Supabase](https://supabase.com) project.

1. Install it:

   ```bash
   git clone https://github.com/arshavardhan/AegisAi.git
   cd AegisAi
   pip install -e ".[cloud]"
   ```

2. In the Supabase SQL editor, run the files in `supabase/migrations/` in the order of their names. Under JWT Keys, use an asymmetric signing key.

3. Copy `.env.example` to `.env` and fill in:

   | Setting | Needed for |
   | --- | --- |
   | `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `DATABASE_URL` | Everything |
   | `AEGIS_ARTIFACT_KEY` | Training models |
   | `GEMINI_API_KEY` | AI answers and the agent |
   | `SMTP_*` | Email alerts |
   | `RAZORPAY_*` | Paid plans |

4. Check the setup, then start it:

   ```bash
   python -m aegis.cloud.admin doctor
   python -m aegis.cloud
   ```

Open http://127.0.0.1:8000. The API reference is at `/docs`.

The [cloud guide](docs/cloud.md) covers Docker, scaling, billing, alerts, and the rules for decisions about people.

![File check of made-up sample orders](docs/images/file-check.png)

*The file check on made-up sample orders.*

## Use the Python library

```bash
pip install .
```

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel

X, y = load_iris(return_X_y=True)
classifier = LogisticRegression(max_iter=500).fit(X, y)

model = AegisModel(classifier)
model.fit(X)  # learns what normal input looks like

report = model.predict(X[:1])
print(report.summary())
```

The trust score runs from 0 to 1. By default it combines confidence (50%), uncertainty (30%) and how unusual the input is (20%). Input that is far from normal is never approved automatically.

The library works with classifiers from scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch, TensorFlow/Keras and Hugging Face. It also offers batch prediction, probability calibration, audits and rolling monitoring.

<details>
<summary>Save and load a model</summary>

```python
model.calibrate(X_validation, y_validation)  # data the model was not trained on
model.save("models/model.aegis")

model = AegisModel.load("models/model.aegis")
```

> **Loading a model file can run code.** Only load files you trust. Set `AEGIS_ARTIFACT_KEY` where you save and where you load, and altered or unsigned files are refused.

Load a file with the scikit-learn version it was saved with.

</details>

<details>
<summary>Serve one model as a REST API</summary>

```bash
pip install ".[api]"
python scripts/run_api_server.py --demo          # synthetic model, to try it out
AEGIS_MODEL_PATH=models/model.aegis python -m aegis.api
```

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
| `POST /v1/predict/batch` | Evaluate many samples |
| `POST /v1/audit` | Reliability audit, with optional labels |
| `GET /v1/metrics` | Rolling metrics of this process |
| `POST /v1/model/reload` | Reload the model (admin key) |

| Variable | Meaning | Default |
| --- | --- | --- |
| `AEGIS_MODEL_PATH` | Model loaded at startup | none |
| `AEGIS_API_KEY` | Required in `X-API-Key`; **unset means open** | none |
| `AEGIS_ADMIN_KEY` | Required in `X-Admin-Key`; unset disables reload | none |
| `AEGIS_MODEL_DIR` | Directory for reloading with `?artifact=<file name>` | none |
| `AEGIS_ARTIFACT_KEY` | Signs and verifies model files | none |
| `AEGIS_MAX_BATCH_SIZE` | Samples per request | 1000 |
| `AEGIS_MAX_BODY_BYTES` | Request size | 10485760 |
| `AEGIS_LOG_LEVEL` | Log level | INFO |
| `HOST`, `PORT` | Listening address | 127.0.0.1, 8000 |
| `WORKERS` | Processes; reload needs 1 | 1 |

This API has no TLS or rate limiting, so run it behind a reverse proxy that does.

</details>

## Limits

- Claim checking and the agent have only been tested with a stand-in for Gemini. Run `python -m aegis.cloud.admin test-claims` to measure claim checking with your own key (14 paid searches).
- Supabase, Razorpay and email have also only been tested with stand-ins. Try them in test mode first.
- The TensorFlow and Hugging Face adapters have not been run with the real frameworks yet.
- The file check cannot see typing errors in values that occur once, such as names and addresses.
- Fraud changes over time, so models need new cases regularly.
- Only classification is supported, not predicting a number.
- The library's check for unusual input looks at one feature at a time and misses unusual combinations.
- Loans, insurance and similar decisions are regulated. AegisAI supports the decision; it is not legal approval to automate it.
- Google's terms restrict how search-based answers may be used. Read [the notes](docs/cloud.md#googles-terms) before you charge for claim checks.

## Project layout

```text
aegis/          Python library
aegis/api/      REST API for a single model
aegis/cloud/    Multi-customer service and dashboard
benchmarks/     Tests on public data
docs/           Cloud guide
supabase/       Database migrations
tests/          Automated tests
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

There are 378 tests. Those that need Postgres run only when `AEGIS_TEST_DATABASE_URL` points to an empty test database.

Contributions are welcome. Please read [contribution.md](contribution.md) first.

## License

[MIT](LICENSE)
