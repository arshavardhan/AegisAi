"""
Build the Hugging Face demo: hf_space_static/index.html.

    pip install -e ".[cloud]"
    git clone --depth 1 https://github.com/ParticleMedia/RAGTruth benchmarks/data/RAGTruth
    python scripts/build_hf_demo.py

The page is the real dashboard. As a static page has no server, the results
are computed here and recorded in it. Fraud, lending, churn and the orders use
made-up sample data. The market monitor uses real, freshly downloaded data,
and the AI monitor the recorded answers of two real language models.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

from real_data import market_days, records  # noqa: E402
from train_answers import load as load_real_answers  # noqa: E402

from aegis.cloud.answers import (  # noqa: E402
    AnswerItem,
    answer_drift,
    flagged_answer,
    got_worse,
    validate_answers,
)
from aegis.cloud.filecheck import check_file  # noqa: E402
from aegis.cloud.monitors import (  # noqa: E402
    PredictionItem,
    RecordItem,
    validate_predictions,
    validate_records,
)
from aegis.cloud.profiles import build_profile, drift_report  # noqa: E402
from aegis.cloud.samples import SAMPLES, sample  # noqa: E402
from aegis.cloud.training import TrainingOptions, train  # noqa: E402

STATIC = ROOT / "aegis" / "cloud" / "static"
TARGET = ROOT / "hf_space_static" / "index.html"
NEW_CASES = 200
#: The same choices the dashboard suggests for each sample.
MODELS: dict[str, tuple[str, dict[str, Any]]] = {
    "fraud": ("Payment fraud", {
        "target": "label", "costly_outcome": "fraud", "time_column": "sent_at", "min_accuracy": 0.95,
    }),
    "lending": ("Loan risk", {
        "target": "outcome", "costly_outcome": "default", "sensitive": ["gender"], "min_accuracy": 0.85,
    }),
    "churn": ("Customer churn", {
        "target": "status", "costly_outcome": "left", "min_accuracy": 0.80,
    }),
}


def to_csv(rows: list[dict[str, Any]]) -> str:
    text = io.StringIO()
    writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def drift(profile: dict[str, Any], bins: list[list[int]]) -> dict[str, Any]:
    counts = Counter((field, b) for row in bins for field, b in enumerate(row))
    return drift_report(profile, counts)


def swapped_ai() -> dict[str, Any]:
    """Watch a real AI that is replaced: GPT-4 for weeks, then Llama 2 for a day."""
    checked: dict[str, tuple[Counter, int, int]] = {}
    test = [r for r in load_real_answers() if r["split"] == "test" and r["response"].strip()]
    for name in ("gpt-4-0613", "llama-2-7b-chat"):
        items = [
            AnswerItem(question=r["question"], answer=r["response"], sources=[r["source"]])
            for r in test if r["model"] == name
        ]
        results, bins = validate_answers({"strictness": "balanced"}, items)
        counts = Counter((field, b) for row in bins for field, b in enumerate(row))
        checked[name] = counts, len(items), sum(r.decision != "approve" for r in results)
    (before, n_before, bad_before), (now, n, bad) = checked.values()
    return {
        "drift": answer_drift(now, before),
        "quality": {
            "total": n, "flagged": bad, "total_before": n_before, "flagged_before": bad_before,
            "worse": got_worse((n, bad), (n_before, bad_before)),
        },
    }


def record_results() -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    demo: dict[str, Any] = {
        "samples": {name: to_csv(sample(name)) for name in ("orders", "answers")},
        "models": [], "scores": {}, "sizes": {}, "monitors": [], "checks": [],
    }
    orders = check_file(sample("orders"))
    orders.pop("_bad_rows")
    demo["orders"] = orders

    def add_monitor(key: str, kind: str, name: str, total: int, flagged: int, report: Any) -> None:
        demo["monitors"].append({
            "id": key, "kind": kind, "name": name, "created_at": now,
            "total_24h": total, "flagged_24h": flagged, "drift": report,
            "hours": [{"hour": now, "total": total, "flagged": flagged}],
        })

    def add_check(kind: str, monitor: str, outcome: str, result: dict[str, Any], item: Any, classes: Any) -> None:
        demo["checks"].append({
            "id": len(demo["checks"]) + 1, "kind": kind, "outcome": outcome,
            "subject": result["id"], "details": result, "created_at": now, "item": item,
            "finding": None, "resolution": None, "actual": None, "resolved_at": None,
            "monitor": monitor, "classes": classes,
        })

    # Real market data
    history, current = market_days()
    profile = build_profile(records(history))
    items = [RecordItem(id=day, data=row) for day, row in zip(current.index, records(current), strict=True)]
    results, bins = validate_records(
        {"rules": {}, "allow_unknown_fields": True, "profile": profile}, items
    )
    name = f"Real market data, {current.index[0]} to {current.index[-1]}"
    for item, result in zip(items, results, strict=True):
        if result.status != "valid":
            add_check("record", name, result.status, result.model_dump(), item.data, None)
    add_monitor("markets", "records", name, len(items), len(demo["checks"]), drift(profile, bins))

    for key, (title, settings) in MODELS.items():
        print(f"Training {title}")
        rows = sample(key)
        options = TrainingOptions(use_case=key, **settings)
        model, config, report = train(rows, options)
        # Drawn with another seed, so the model has never seen them.
        new = [
            {k: v for k, v in row.items() if k != options.target}
            for row in SAMPLES[key](np.random.default_rng(8))[:NEW_CASES]
        ]
        scored, bins = validate_predictions(config, [
            PredictionItem(id=f"row {i + 1}", features=row, probabilities=p.tolist())
            for i, (row, p) in enumerate(zip(new, model.probabilities(new), strict=True))
        ])
        results = [r.model_dump(mode="json") for r in scored]
        waiting = [(r, row) for r, row in zip(results, new, strict=True) if r["decision"] != "approve"]
        for result, row in waiting:
            add_check("prediction", title, result["decision"], result, row, config["classes"])
        demo["samples"][key], demo["samples"][f"{key}-new"] = to_csv(rows), to_csv(new)
        demo["sizes"][key] = len(rows)
        demo["scores"][key] = {
            "items": len(new),
            "first": json.dumps(new[0], separators=(",", ":")),
            "results": results,
        }
        monitor_id = f"{key}-monitor"
        add_monitor(monitor_id, "predictions", title, len(new), len(waiting), drift(config["profile"], bins))
        demo["models"].append({
            "id": key, "name": title, "status": "ready", "problem": None,
            "options": options.model_dump(mode="json"), "report": report,
            "monitor_id": monitor_id, "parent_id": None, "n_reviewed": 0,
            "created_at": now, "trained_at": now, "goal": config["goal"], "new_reviews": 0,
        })
    chats = [AnswerItem(**{**row, "id": f"chat {i + 1}", "sources": [row["sources"]]}) for i, row in enumerate(sample("answers"))]
    demo["answers"] = {}
    for strictness in ("careful", "balanced", "lenient"):
        results, _ = validate_answers({"strictness": strictness}, chats)
        demo["answers"][strictness] = {
            c.answer + c.sources[0]: r.model_dump() for c, r in zip(chats, results, strict=True)
        }
        if strictness == "balanced":
            flagged = [
                flagged_answer(c, r) for c, r in zip(chats, results, strict=True) if r.decision in ("review", "reject")
            ]
    for outcome, subject, details, item in reversed(flagged):
        add_check("answer", "Sample chatbot", outcome, {"id": subject, **details}, item, None)
    swap = swapped_ai()
    add_monitor("swap", "answers", "Real test: GPT-4 replaced by Llama 2", swap["quality"]["total"], swap["quality"]["flagged"], swap["drift"])
    demo["monitors"][-1]["quality"] = swap["quality"]
    demo["checks"].reverse()  # Newest first, like the server
    return demo


def build() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    font = base64.b64encode((STATIC / "vendor" / "schibsted-grotesk.woff2").read_bytes()).decode()
    icon = base64.b64encode((STATIC / "icon.svg").read_bytes()).decode()
    style = (STATIC / "style.css").read_text(encoding="utf-8").replace(
        'url("vendor/schibsted-grotesk.woff2")', f"url(data:font/woff2;base64,{font})"
    )
    data = json.dumps(record_results(), separators=(",", ":"), default=str).replace("<", "\\u003c")
    stand_in = (ROOT / "scripts" / "hf_demo.js").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    banner = (
        '<p class="demo">Demo with recorded results on made-up sample data. '
        '<a href="https://github.com/arshavardhan/AegisAi" target="_blank" rel="noopener">Get the full application</a></p>'
    )
    replacements = {
        "/static/icon.svg": f"data:image/svg+xml;base64,{icon}",
        '<link rel="stylesheet" href="/static/style.css">': f"<style>\n{style}</style>",
        '<main id="main"': f'{banner}\n  <main id="main"',
        '<script src="/static/vendor/supabase-js-2.121.0.js"></script>':
            f'<script type="application/json" id="demo-data">{data}</script>\n  <script>\n{stand_in}</script>',
        '<script src="/static/app.js" type="module"></script>': f'<script type="module">\n{app}</script>',
    }
    for old, new in replacements.items():
        if page.count(old) != 1:
            raise SystemExit(f"index.html has changed; this was not found once: {old}")
        page = page.replace(old, new)
    TARGET.write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build()
