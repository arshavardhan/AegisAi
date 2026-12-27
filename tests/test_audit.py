import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel
from aegis.core.audit import AuditReport


@pytest.fixture
def trained_classifier():
    X, y = make_classification(
        n_samples=150,
        n_features=5,
        n_informative=3,
        random_state=42,
    )
    clf = LogisticRegression(random_state=42)
    clf.fit(X[:100], y[:100])
    return clf, X[:100], X[100:], y[100:]


def test_predict_to_dataframe(trained_classifier):
    clf, X_train, X_test, _ = trained_classifier
    aegis = AegisModel(clf).fit(X_train)

    df = aegis.predict_to_dataframe(X_test)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(X_test)
    expected_cols = {
        "prediction",
        "confidence",
        "uncertainty",
        "ood",
        "ood_score",
        "trust_score",
        "risk_level",
        "recommendation",
    }
    assert expected_cols.issubset(set(df.columns))


def test_predict_to_dataframe_with_input_features(trained_classifier):
    clf, X_train, X_test, _ = trained_classifier
    X_df = pd.DataFrame(X_test, columns=[f"feat_{i}" for i in range(5)])

    aegis = AegisModel(clf).fit(X_train)
    df = aegis.predict_to_dataframe(X_df, include_input=True)

    assert len(df) == len(X_test)
    assert "feat_0" in df.columns
    assert "prediction" in df.columns
    assert "trust_score" in df.columns


def test_audit_without_ground_truth(trained_classifier):
    clf, X_train, X_test, _ = trained_classifier
    aegis = AegisModel(clf).fit(X_train)

    report = aegis.audit(X_test)

    assert isinstance(report, AuditReport)
    assert report.total_samples == len(X_test)
    assert report.approved_count + report.review_count + report.rejected_count == report.total_samples
    assert np.isclose(report.approved_rate + report.review_rate + report.rejected_rate, 1.0)
    assert 0.0 <= report.mean_trust_score <= 1.0
    assert 0.0 <= report.mean_confidence <= 1.0
    assert 0.0 <= report.mean_uncertainty <= 1.0
    assert report.overall_accuracy is None

    summary_text = report.summary()
    assert "AEGISAI MODEL RELIABILITY AUDIT SCORECARD" in summary_text
    assert "DECISION POLICY BREAKDOWN:" in summary_text

    as_dict = report.to_dict()
    assert as_dict["total_samples"] == len(X_test)
    assert "approved" in as_dict
    assert "averages" in as_dict


def test_audit_with_ground_truth(trained_classifier):
    clf, X_train, X_test, y_test = trained_classifier
    aegis = AegisModel(clf).fit(X_train)

    report = aegis.audit(X_test, y=y_test)

    assert report.overall_accuracy is not None
    assert 0.0 <= report.overall_accuracy <= 1.0
    if report.approved_accuracy is not None:
        assert 0.0 <= report.approved_accuracy <= 1.0
    if report.rejected_accuracy is not None:
        assert 0.0 <= report.rejected_accuracy <= 1.0

    summary_text = report.summary()
    assert "SELECTIVE ACCURACY AUDIT:" in summary_text
    assert "Overall Model Accuracy" in summary_text

    as_df = report.to_dataframe()
    assert isinstance(as_df, pd.DataFrame)
    assert len(as_df) == len(X_test)


def test_audit_empty_reports():
    report = AuditReport.from_reports([])
    assert report.total_samples == 0
    assert report.mean_trust_score == 0.0
    assert len(report.to_dataframe()) == 0
