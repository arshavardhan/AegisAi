import pandas as pd
import pytest

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aegis import AegisModel
from aegis.core.enums import Recommendation, RiskLevel
from aegis.ood.zscore import ZScoreOODDetector


@pytest.fixture(scope="module")
def bank_data():
    # Canonical transaction dataset aligned with banking statement categories
    records = [
        ("Payroll Deposit", "Acme Corp", "CREDIT", 4500.0, 4500.0, 2, "Salary / Income"),
        ("Direct Dep Tech", "Tech Corp", "CREDIT", 5200.0, 5200.0, 1, "Salary / Income"),
        ("Client Consulting", "Client Inc", "CREDIT", 3200.0, 3200.0, 15, "Salary / Income"),
        ("Starbucks Store", "Starbucks", "DEBIT", 6.75, 2410.0, 10, "Food & Dining"),
        ("Starbucks Store", "Starbucks", "DEBIT", 7.25, 2147.0, 25, "Food & Dining"),
        ("Chipotle Order", "Chipotle", "DEBIT", 14.50, 2100.0, 12, "Food & Dining"),
        ("McDonalds", "McDonalds", "DEBIT", 11.20, 2050.0, 18, "Food & Dining"),
        ("Whole Foods", "Whole Foods", "DEBIT", 142.50, 2507.0, 5, "Groceries"),
        ("Whole Foods", "Whole Foods", "DEBIT", 168.20, 4616.0, 5, "Groceries"),
        ("Trader Joes", "Trader Joes", "DEBIT", 85.0, 2400.0, 14, "Groceries"),
        ("Target Store", "Target", "DEBIT", 88.40, 2134.0, 30, "Shopping & Retail"),
        ("Amazon Order", "Amazon", "DEBIT", 89.99, 2417.0, 8, "Shopping & Retail"),
        ("Amazon Supplies", "Amazon", "DEBIT", 64.20, 2166.0, 20, "Shopping & Retail"),
        ("Con Edison Utility", "Con Edison", "DEBIT", 115.40, 2230.0, 18, "Utilities & Bills"),
        ("Con Edison Utility", "Con Edison", "DEBIT", 98.60, 4266.0, 18, "Utilities & Bills"),
        ("Verizon Wireless", "Verizon", "DEBIT", 85.0, 2300.0, 16, "Utilities & Bills"),
        ("Netflix Subscription", "Netflix", "DEBIT", 19.99, 2345.0, 15, "Subscriptions & Media"),
        ("Spotify Monthly", "Spotify", "DEBIT", 10.99, 2155.0, 22, "Subscriptions & Media"),
        ("Rent Payment", "Apartment Co", "DEBIT", 1850.0, 2650.0, 3, "Rent & Housing"),
        ("Chevron Gasoline", "Chevron", "DEBIT", 45.0, 2365.0, 12, "Transportation & Fuel"),
        ("Chevron Gasoline", "Chevron", "DEBIT", 48.50, 4211.0, 26, "Transportation & Fuel"),
    ] * 8

    df = pd.DataFrame(
        records,
        columns=[
            "description",
            "merchant",
            "transaction_type",
            "amount",
            "balance",
            "day_of_month",
            "category",
        ],
    )

    X = df[["merchant", "transaction_type", "amount", "balance", "day_of_month"]]
    y = df["category"]

    return {"X": X, "y": y}


@pytest.fixture(scope="module")
def fitted_bank_aegis(bank_data):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                ["amount", "balance", "day_of_month"],
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["merchant", "transaction_type"],
            ),
        ]
    )

    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )

    pipe.fit(bank_data["X"], bank_data["y"])

    # Threshold 5.0 accommodates one-hot binary distributions (max z-score ~4.47)
    # while sensitively catching genuine financial outliers (z-score > 100)
    detector = ZScoreOODDetector(threshold=5.0)
    aegis = AegisModel(pipe, ood_detector=detector).fit(bank_data["X"])
    return aegis


def test_bank_model_fitted(fitted_bank_aegis):
    assert fitted_bank_aegis.is_fitted is True
    assert fitted_bank_aegis.wrapper.framework == "scikit-learn"


def test_normal_transaction_prediction(fitted_bank_aegis):
    # Standard recurring dining expense
    normal_tx = pd.DataFrame(
        [
            {
                "merchant": "Starbucks",
                "transaction_type": "DEBIT",
                "amount": 6.50,
                "balance": 2400.0,
                "day_of_month": 11,
            }
        ]
    )

    report = fitted_bank_aegis.predict(normal_tx)

    assert report.prediction == "Food & Dining"
    assert report.ood is False
    assert 0.0 <= report.ood_score < 1.0
    assert 0.0 <= report.confidence <= 1.0
    assert 0.0 <= report.uncertainty <= 1.0
    assert 0.0 <= report.trust_score <= 1.0
    assert report.risk_level in set(RiskLevel)
    assert report.recommendation in set(Recommendation)


def test_anomalous_outlier_transaction_flagged(fitted_bank_aegis):
    # Highly unusual offshore transfer with abnormal balance spike
    anomalous_tx = pd.DataFrame(
        [
            {
                "merchant": "Unknown Crypto Exchange",
                "transaction_type": "DEBIT",
                "amount": 750000.0,
                "balance": 50.0,
                "day_of_month": 15,
            }
        ]
    )

    report = fitted_bank_aegis.predict(anomalous_tx)

    assert report.ood is True
    assert report.ood_score == 1.0  # Max OOD risk
    assert report.metadata["ood_raw_score"] > 5.0
    assert report.recommendation in (
        Recommendation.HUMAN_REVIEW,
        Recommendation.REJECT,
    )


def test_batch_statement_audit(fitted_bank_aegis):
    batch = pd.DataFrame(
        [
            {"merchant": "Starbucks", "transaction_type": "DEBIT", "amount": 7.00, "balance": 2200.0, "day_of_month": 12},
            {"merchant": "Whole Foods", "transaction_type": "DEBIT", "amount": 135.00, "balance": 2065.0, "day_of_month": 13},
            {"merchant": "Netflix", "transaction_type": "DEBIT", "amount": 19.99, "balance": 2045.0, "day_of_month": 15},
            {"merchant": "Acme Corp", "transaction_type": "CREDIT", "amount": 4500.0, "balance": 6545.0, "day_of_month": 1},
            {"merchant": "Unrecognized Entity", "transaction_type": "DEBIT", "amount": 999999.0, "balance": 1.0, "day_of_month": 28},
        ]
    )

    reports = fitted_bank_aegis.predict_batch(batch)

    assert len(reports) == 5
    # Normal transactions should not be OOD
    assert reports[0].ood is False
    assert reports[1].ood is False
    assert reports[2].ood is False
    assert reports[3].ood is False
    # The 5th transaction is extreme outlier
    assert reports[4].ood is True
    assert reports[4].ood_score == 1.0
