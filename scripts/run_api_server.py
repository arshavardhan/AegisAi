"""
Launcher for the AegisAI REST API.

    python scripts/run_api_server.py --model-path ./models/my_model.aegis
    python scripts/run_api_server.py --demo      # synthetic model, for trying it out
"""

from __future__ import annotations

import argparse
import logging
import os

import uvicorn
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel
from aegis.api.app import create_app


def create_demo_model() -> AegisModel:
    """Fit a small classifier on synthetic data."""
    X, y = make_classification(
        n_samples=400,
        n_features=6,
        n_informative=4,
        n_classes=2,
        random_state=42,
    )
    clf = LogisticRegression(random_state=42).fit(X[:200], y[:200])
    return AegisModel(clf).fit(X[:200]).calibrate(X[200:], y[200:])


def main() -> None:
    parser = argparse.ArgumentParser(description="AegisAI REST API")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--model-path",
        default=os.getenv("AEGIS_MODEL_PATH"),
        help="Saved model artifact (default: AEGIS_MODEL_PATH).",
    )
    source.add_argument(
        "--demo",
        action="store_true",
        help="Serve a model trained on synthetic data.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Network interface (default: 127.0.0.1, this machine only).",
    )
    parser.add_argument(
        "--port", type=int, default=int(os.getenv("PORT", "8000"))
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=100,
        help="Number of recent events in the rolling metrics (default: 100).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if args.demo:
        model = create_demo_model()
    elif args.model_path:
        # A wrong path must stop here, not fall back to another model.
        model = AegisModel.load(args.model_path)
    else:
        parser.error("pass --model-path, set AEGIS_MODEL_PATH, or use --demo")

    print(f"API documentation: http://{args.host}:{args.port}/docs")
    uvicorn.run(
        create_app(model, window_size=args.window_size),
        host=args.host,
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
