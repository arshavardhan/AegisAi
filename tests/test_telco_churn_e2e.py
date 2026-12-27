from pathlib import Path
import pytest
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aegis import AegisModel
from aegis.core.enums import Recommendation, RiskLevel


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "aegis"
    / "data"
    / "telco_customer_churn_cleaned.csv"
)


@pytest.fixture(scope="module")
def telco_data():
    if not DATA_PATH.exists():
        pytest.skip(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols,
    }


@pytest.fixture(scope="module")
def fitted_telco_aegis(telco_data):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                telco_data["numeric_cols"],
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                telco_data["categorical_cols"],
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )

    model.fit(telco_data["X_train"], telco_data["y_train"])
    aegis = AegisModel(model).fit(telco_data["X_train"])
    return aegis


def test_telco_aegis_fitting(fitted_telco_aegis):
    assert fitted_telco_aegis.is_fitted is True
    assert fitted_telco_aegis.wrapper.framework == "scikit-learn"
    assert "Pipeline" in repr(fitted_telco_aegis)


def test_telco_single_prediction_report(fitted_telco_aegis, telco_data):
    sample = telco_data["X_test"].iloc[[0]]
    report = fitted_telco_aegis.predict(sample)

    assert report.prediction in (0, 1)
    assert 0.0 <= report.confidence <= 1.0
    assert 0.0 <= report.uncertainty <= 1.0
    assert 0.0 <= report.ood_score <= 1.0
    assert 0.0 <= report.trust_score <= 1.0
    assert isinstance(report.ood, bool)
    assert report.risk_level in set(RiskLevel)
    assert report.recommendation in set(Recommendation)

    # Check serialization
    summary = report.summary()
    assert "Prediction=" in summary
    assert "Trust=" in summary

    as_dict = report.to_dict()
    assert "prediction" in as_dict
    assert "trust_score" in as_dict


def test_telco_batch_predictions(fitted_telco_aegis, telco_data):
    batch = telco_data["X_test"].iloc[:15]
    reports = fitted_telco_aegis.predict_batch(batch)

    assert len(reports) == 15
    for report in reports:
        assert 0.0 <= report.confidence <= 1.0
        assert 0.0 <= report.uncertainty <= 1.0
        assert 0.0 <= report.ood_score <= 1.0
        assert 0.0 <= report.trust_score <= 1.0


def test_telco_anomalous_sample_triggers_ood(fitted_telco_aegis, telco_data):
    anomalous = telco_data["X_test"].iloc[[0]].copy()
    # Inject extreme out-of-distribution values for numeric features
    anomalous["tenure"] = 99999.0
    anomalous["MonthlyCharges"] = 888888.0
    anomalous["TotalCharges"] = 9999999.0

    report = fitted_telco_aegis.predict(anomalous)
    assert report.ood is True
    assert report.ood_score == 1.0  # normalized max risk
    assert report.risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH)
