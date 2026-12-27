"""
Model evaluation and reliability audit data models.

An AuditReport aggregates sample-level PredictionReports across a dataset
to produce a holistic reliability scorecard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd

from aegis.core.enums import Recommendation
from aegis.core.exceptions import ValidationError
from aegis.core.report import PredictionReport


@dataclass
class AuditReport:
    """Aggregated reliability audit scorecard for an evaluated dataset."""

    total_samples: int
    approved_count: int
    approved_rate: float
    review_count: int
    review_rate: float
    rejected_count: int
    rejected_rate: float
    ood_count: int
    ood_rate: float

    mean_trust_score: float
    mean_confidence: float
    mean_uncertainty: float
    mean_ood_score: float

    # Evaluated when ground truth labels 'y' are provided
    overall_accuracy: float | None = None
    approved_accuracy: float | None = None
    rejected_accuracy: float | None = None
    captured_error_rate: float | None = None

    reports: list[PredictionReport] = field(default_factory=list, repr=False)

    @classmethod
    def from_reports(
        cls,
        reports: list[PredictionReport],
        y_true: Any | None = None,
    ) -> "AuditReport":
        """Compute an audit report from a list of prediction reports.

        Args:
            reports:
                List of individual prediction reports.
            y_true:
                Optional ground truth target labels.

        Returns:
            Computed AuditReport instance.
        """
        n = len(reports)
        if n == 0:
            return cls(
                total_samples=0,
                approved_count=0,
                approved_rate=0.0,
                review_count=0,
                review_rate=0.0,
                rejected_count=0,
                rejected_rate=0.0,
                ood_count=0,
                ood_rate=0.0,
                mean_trust_score=0.0,
                mean_confidence=0.0,
                mean_uncertainty=0.0,
                mean_ood_score=0.0,
                reports=[],
            )

        approved = sum(1 for r in reports if r.recommendation == Recommendation.AUTO_APPROVE)
        review = sum(1 for r in reports if r.recommendation == Recommendation.HUMAN_REVIEW)
        rejected = sum(1 for r in reports if r.recommendation == Recommendation.REJECT)
        ood = sum(1 for r in reports if r.ood)

        mean_trust = float(np.mean([r.trust_score for r in reports]))
        mean_conf = float(np.mean([r.confidence for r in reports]))
        mean_unc = float(np.mean([r.uncertainty for r in reports]))
        mean_ood = float(np.mean([r.ood_score for r in reports]))

        overall_acc: float | None = None
        app_acc: float | None = None
        rej_acc: float | None = None
        captured_errs: float | None = None

        if y_true is not None:
            targets = np.asarray(y_true)
            if targets.shape != (n,):
                raise ValidationError(
                    f"Expected {n} labels, one per sample, "
                    f"got shape {targets.shape}."
                )

            correct = np.array(
                [
                    bool(r.prediction == target)
                    for r, target in zip(reports, targets.tolist(), strict=True)
                ]
            )
            overall_acc = float(np.mean(correct))

            app_mask = np.asarray([r.recommendation == Recommendation.AUTO_APPROVE for r in reports])
            if np.any(app_mask):
                app_acc = float(np.mean(correct[app_mask]))

            rej_mask = np.asarray([r.recommendation == Recommendation.REJECT for r in reports])
            if np.any(rej_mask):
                rej_acc = float(np.mean(correct[rej_mask]))

            # Errors captured: proportion of total incorrect predictions flagged (review or reject)
            incorrect_mask = ~correct
            if np.any(incorrect_mask):
                flagged_mask = ~app_mask
                captured_errs = float(np.sum(flagged_mask & incorrect_mask) / np.sum(incorrect_mask))

        return cls(
            total_samples=n,
            approved_count=approved,
            approved_rate=approved / n,
            review_count=review,
            review_rate=review / n,
            rejected_count=rejected,
            rejected_rate=rejected / n,
            ood_count=ood,
            ood_rate=ood / n,
            mean_trust_score=mean_trust,
            mean_confidence=mean_conf,
            mean_uncertainty=mean_unc,
            mean_ood_score=mean_ood,
            overall_accuracy=overall_acc,
            approved_accuracy=app_acc,
            rejected_accuracy=rej_acc,
            captured_error_rate=captured_errs,
            reports=reports,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert underlying reports to a structured pandas DataFrame."""
        rows = []
        for r in self.reports:
            rows.append(
                {
                    "prediction": r.prediction,
                    "confidence": r.confidence,
                    "uncertainty": r.uncertainty,
                    "ood": r.ood,
                    "ood_score": r.ood_score,
                    "trust_score": r.trust_score,
                    "risk_level": r.risk_level.value,
                    "recommendation": r.recommendation.value,
                }
            )
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        """Return audit scorecard as a dictionary."""
        return {
            "total_samples": self.total_samples,
            "approved": {"count": self.approved_count, "rate": self.approved_rate},
            "review": {"count": self.review_count, "rate": self.review_rate},
            "rejected": {"count": self.rejected_count, "rate": self.rejected_rate},
            "anomalies_ood": {"count": self.ood_count, "rate": self.ood_rate},
            "averages": {
                "trust_score": self.mean_trust_score,
                "confidence": self.mean_confidence,
                "uncertainty": self.mean_uncertainty,
                "ood_score": self.mean_ood_score,
            },
            "accuracy_audit": {
                "overall": self.overall_accuracy,
                "auto_approved": self.approved_accuracy,
                "rejected": self.rejected_accuracy,
                "captured_errors": self.captured_error_rate,
            }
            if self.overall_accuracy is not None
            else None,
        }

    def summary(self) -> str:
        """Generate human-readable audit scorecard summary."""
        lines = [
            "=" * 60,
            "           AEGISAI MODEL RELIABILITY AUDIT SCORECARD",
            "=" * 60,
            f"Total Evaluated Samples : {self.total_samples:,}",
            f"Average Trust Score     : {self.mean_trust_score:.4f}",
            f"Average Confidence      : {self.mean_confidence:.4f}",
            f"Average Uncertainty     : {self.mean_uncertainty:.4f}",
            f"Average OOD Risk        : {self.mean_ood_score:.4f}",
            "-" * 60,
            "DECISION POLICY BREAKDOWN:",
            f"  [+] Auto Approved       : {self.approved_count:,} ({self.approved_rate * 100:.1f}%)",
            f"  [?] Requires Review     : {self.review_count:,} ({self.review_rate * 100:.1f}%)",
            f"  [-] Rejected            : {self.rejected_count:,} ({self.rejected_rate * 100:.1f}%)",
            f"  [!] Anomalies / OOD     : {self.ood_count:,} ({self.ood_rate * 100:.1f}%)",
        ]

        if self.overall_accuracy is not None:
            lines.extend(
                [
                    "-" * 60,
                    "SELECTIVE ACCURACY AUDIT:",
                    f"  Overall Model Accuracy  : {self.overall_accuracy * 100:.2f}%",
                    f"  Approved Sub-cohort Acc : {self.approved_accuracy * 100:.2f}%"
                    if self.approved_accuracy is not None
                    else "  Approved Sub-cohort Acc : N/A",
                    f"  Rejected Sub-cohort Acc : {self.rejected_accuracy * 100:.2f}%"
                    if self.rejected_accuracy is not None
                    else "  Rejected Sub-cohort Acc : N/A",
                    f"  Model Errors Flagged    : {self.captured_error_rate * 100:.2f}%"
                    if self.captured_error_rate is not None
                    else "  Model Errors Flagged    : N/A",
                ]
            )

        lines.append("=" * 60)
        return "\n".join(lines)
