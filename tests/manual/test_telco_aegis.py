from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aegis import AegisModel


def run_telco_test() -> None:
    # ============================================================
    # 1. LOAD DATA
    # ============================================================
    data_path = (
        Path(__file__).resolve().parents[2]
        / "aegis"
        / "data"
        / "telco_customer_churn_cleaned.csv"
    )

    df = pd.read_csv(data_path)

    print("=" * 70)
    print("AEGISAI TELCO END-TO-END TEST")
    print("=" * 70)

    print(f"\nDataset shape: {df.shape}")

    # ============================================================
    # 2. FEATURES / TARGET
    # ============================================================

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # ============================================================
    # 3. COLUMN TYPES
    # ============================================================

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    print("\nCategorical features:", len(categorical_features))
    print("Numeric features:", len(numeric_features))

    # ============================================================
    # 4. TRAIN / TEST SPLIT
    # ============================================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # ============================================================
    # 5. PREPROCESSING
    # ============================================================

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_features,
            ),
        ]
    )

    # ============================================================
    # 6. TRAIN LOGISTIC REGRESSION
    # ============================================================

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    print("\nTraining Logistic Regression...")

    model.fit(
        X_train,
        y_train,
    )

    print("Model training completed.")

    # ============================================================
    # 7. BASELINE MODEL EVALUATION
    # ============================================================

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    roc_auc = roc_auc_score(
        y_test,
        y_proba,
    )

    print("\n" + "=" * 70)
    print("BASELINE MODEL")
    print("=" * 70)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    # ============================================================
    # 8. CREATE AEGISAI
    # ============================================================

    print("\n" + "=" * 70)
    print("CREATING AEGISAI")
    print("=" * 70)

    aegis = AegisModel(model)

    print("\nAegisModel:")
    print(aegis)

    print("\nWrapper:")
    print(aegis.wrapper)

    print("\nPipeline:")
    print(aegis.pipeline)

    # ============================================================
    # 9. FIT AEGISAI
    # ============================================================

    print("\n" + "=" * 70)
    print("FITTING AEGISAI")
    print("=" * 70)

    aegis.fit(X_train)

    print("\nAegisAI fitted:", aegis.is_fitted)

    # ============================================================
    # 10. SINGLE PREDICTION
    # ============================================================

    print("\n" + "=" * 70)
    print("SINGLE PREDICTION TEST")
    print("=" * 70)

    sample = X_test.iloc[[0]]

    report = aegis.predict(sample)

    print("\nPrediction Report:")
    print(report)

    print("\nSummary:")
    print(report.summary())

    # ============================================================
    # 11. REPORT VALUES
    # ============================================================

    print("\n" + "=" * 70)
    print("RELIABILITY METRICS")
    print("=" * 70)

    print(f"Prediction      : {report.prediction}")
    print(f"Confidence      : {report.confidence:.6f}")
    print(f"Uncertainty     : {report.uncertainty:.6f}")
    print(f"OOD             : {report.ood}")
    print(f"OOD Risk        : {report.ood_score:.6f}")
    print(f"Trust Score     : {report.trust_score:.6f}")
    print(f"Risk Level      : {report.risk_level}")
    print(f"Recommendation  : {report.recommendation}")

    # ============================================================
    # 12. BASIC VALIDATION
    # ============================================================

    print("\n" + "=" * 70)
    print("VALIDATING RELIABILITY VALUES")
    print("=" * 70)

    assert 0.0 <= report.confidence <= 1.0
    assert 0.0 <= report.uncertainty <= 1.0
    assert 0.0 <= report.ood_score <= 1.0
    assert 0.0 <= report.trust_score <= 1.0

    print("[OK] Confidence within [0, 1]")
    print("[OK] Uncertainty within [0, 1]")
    print("[OK] OOD risk within [0, 1]")
    print("[OK] Trust score within [0, 1]")

    # ============================================================
    # 13. BATCH PREDICTION
    # ============================================================

    print("\n" + "=" * 70)
    print("BATCH PREDICTION TEST")
    print("=" * 70)

    batch = X_test.iloc[:10]

    reports = aegis.predict_batch(batch)

    print(f"\nReports generated: {len(reports)}")

    assert len(reports) == 10

    for index, result in enumerate(reports):
        print(
            f"{index + 1:02d}. "
            f"prediction={result.prediction}, "
            f"confidence={result.confidence:.4f}, "
            f"uncertainty={result.uncertainty:.4f}, "
            f"ood={result.ood}, "
            f"trust={result.trust_score:.4f}, "
            f"risk={result.risk_level}, "
            f"recommendation={result.recommendation}"
        )

    print("\n[OK] Batch prediction returned 10 reports")

    # ============================================================
    # 14. FINAL
    # ============================================================

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    run_telco_test()