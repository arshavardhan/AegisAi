"""
Test AegisAI on public data. Nothing here is needed to run the application.

    pip install -e ".[cloud]"
    python benchmarks/real_data.py live      # today's exchange rates and oil price
    python benchmarks/real_data.py lending
    python benchmarks/real_data.py churn
    python benchmarks/real_data.py fraud     # downloads 100 MB

Files are downloaded once to benchmarks/data; delete one to fetch it again.
The live test always downloads the newest data.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from aegis.cloud.profiles import build_profile, score_row
from aegis.cloud.training import TrainingOptions, train

FOLDER = Path(__file__).parent / "data"
GITHUB = "https://raw.githubusercontent.com"
SOURCES = {
    "rates": f"{GITHUB}/datasets/exchange-rates/main/data/daily.csv",
    "vix": f"{GITHUB}/datasets/finance-vix/main/data/vix-daily.csv",
    "oil": f"{GITHUB}/datasets/oil-prices/main/data/brent-daily.csv",
    "lending": f"{GITHUB}/benoitparis/explainable-challenge/master/heloc_dataset_v1.csv",
    "lending-small": f"{GITHUB}/selva86/datasets/master/GermanCredit.csv",
    "churn": f"{GITHUB}/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "fraud": f"{GITHUB}/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
}
#: Rows of the fraud data used for training; all later ones are the test.
FRAUD_HISTORY = 50_000


def load(name: str, fresh: bool = False) -> pd.DataFrame:
    path = FOLDER / f"{name}.csv"
    if fresh or not path.exists():
        FOLDER.mkdir(exist_ok=True)
        print(f"Downloading {SOURCES[name]}")
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(SOURCES[name], part)
        part.replace(path)
    return pd.read_csv(path)


def records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records"))


def show(report: dict) -> None:
    rows, metrics = report["rows"], report["metrics"]
    print(f"\n{report['algorithm']}: trained on {rows['train']:,} cases, tested on {rows['test']:,} others")
    print(f"Ranks a risky case above a safe one: {metrics['auc']:.1%} (guessing: 50%)")
    print("\nGoal   Decided automatically   Of those, correct   Costly cases missed")
    for level in report["levels"]:
        correct = "-" if level["accuracy"] is None else f"{level['accuracy']:.1%}"
        print(f"{level['goal']:.0%}   {level['automatic']:>12.1%} {correct:>22} {level['missed']:>18.1%}")
    print("\nCheck the riskiest   Costly cases found")
    for point in report["riskiest_first"]["points"]:
        print(f"{point['share']:>10.1%} {point['found']:>20.1%}")
    for note in report["notes"]:
        print(f"\nNote: {note}")


def lending() -> None:
    """10,459 home-equity credit applications published by FICO, then 1,000 German ones."""
    options = TrainingOptions(target="RiskPerformance", costly_outcome="Bad", min_accuracy=0.85)
    show(train(records(load("lending")), options)[2])
    # In this file 0 means a bad loan.
    options = TrainingOptions(target="credit_risk", costly_outcome="0", min_accuracy=0.85)
    show(train(records(load("lending-small")), options)[2])


def churn() -> None:
    """7,043 customers of a fictional telecom company, published by IBM."""
    data = load("churn")
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    options = TrainingOptions(target="Churn", costly_outcome="Yes", min_accuracy=0.80)
    show(train(records(data), options)[2])


def fraud() -> None:
    """Two days of real European card payments, with 492 frauds."""
    data = load("fraud")
    options = TrainingOptions(target="Class", costly_outcome="1", time_column="Time")
    model, config, report = train(records(data[:FRAUD_HISTORY]), options)
    show(report)

    later = data[FRAUD_HISTORY:]
    rows, is_fraud = records(later.drop(columns="Class")), later["Class"].to_numpy() == 1
    p = model.probabilities(rows)
    choice = p.argmax(axis=1)
    limits = np.array([config["cutoffs"][c] or np.inf for c in config["classes"]])
    normal = np.array([not score_row(config["profile"], row).unusual for row in rows])
    automatic = normal & (p.max(axis=1) >= limits[choice])
    is_blocked = automatic & (choice == config["classes"].index("1"))
    print(f"\nThen applied to the {len(later):,} later payments, {is_fraud.sum()} of them fraud:")
    print(f"  sent to a person: {1 - automatic.mean():.1%} of all payments")
    print(f"  fraud that slipped through: {(automatic & ~is_blocked)[is_fraud].mean():.1%}")
    print(f"  genuine payments blocked: {is_blocked[~is_fraud].sum()}")


def market_days() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the days of the two previous years, and those of this year."""
    rates = load("rates", fresh=True)
    rates.columns = ["date", "country", "rate"]
    table = rates.pivot_table(index="date", columns="country", values="rate")
    countries = ["India", "Euro", "Japan", "United Kingdom", "China", "Canada"]
    days = (table[countries].pct_change(fill_method=None) * 100).round(3).add_suffix(" change %")
    for name in ("vix", "oil"):
        extra = load(name, fresh=True)
        days[name] = extra.set_index(extra.columns[0]).iloc[:, -1]
    days = days.dropna()

    last_year = int(days.index[-1][:4])
    history = days[f"{last_year - 2}-01-01" : f"{last_year - 1}-12-31"]
    current = days[f"{last_year}-01-01" :]
    return history, current


def live() -> None:
    """Learn two normal years of markets, then check every day since."""
    history, current = market_days()
    profile = build_profile(records(history))
    flagged = [
        (day, result.reasons)
        for day, row in zip(current.index, records(current), strict=True)
        if (result := score_row(profile, row)).unusual
    ]
    print(f"\nLearned {len(history)} days ({history.index[0]} to {history.index[-1]})")
    print(f"Checked {len(current)} days up to {current.index[-1]}; {len(flagged)} are unusual:")
    for day, reasons in flagged:
        print(f"  {day}  {'; '.join(reasons)}")


if __name__ == "__main__":
    tests: dict[str, Callable[[], None]] = {
        "live": live, "lending": lending, "churn": churn, "fraud": fraud
    }
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=tests)
    tests[parser.parse_args().test]()
