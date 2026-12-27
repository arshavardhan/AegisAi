"""
Statistical distance and divergence metrics.

These utilities are used across:
    - Drift detection
    - Trust scoring
    - Monitoring systems

All functions are designed to be:
    - Numerically stable
    - Dependency-minimal
    - Reusable across the framework
"""

from __future__ import annotations

import numpy as np
from scipy.stats import entropy, wasserstein_distance

from aegis.core.exceptions import ValidationError


# -----------------------------
# Utility helpers
# -----------------------------

def _normalize(p: np.ndarray) -> np.ndarray:
    """
    Normalize array into probability distribution.
    """
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 1e-12, None)
    return p / np.sum(p)


def _finite_sample(values: np.ndarray) -> np.ndarray:
    """Validate a one-dimensional numeric sample."""
    sample = np.asarray(values, dtype=np.float64).ravel()
    if sample.size == 0 or not np.all(np.isfinite(sample)):
        raise ValidationError(
            "Samples must be non-empty and contain only finite values."
        )
    return sample


# -----------------------------
# KL Divergence
# -----------------------------

def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute KL divergence: KL(p || q)

    Args:
        p: Reference distribution
        q: Current distribution

    Returns:
        KL divergence value
    """
    p = _normalize(p)
    q = _normalize(q)

    return float(entropy(p, q))


# -----------------------------
# Jensen-Shannon Divergence
# -----------------------------

def jensen_shannon_divergence(
    p: np.ndarray,
    q: np.ndarray,
) -> float:
    """
    Compute Jensen-Shannon divergence (symmetric KL), in bits.

    Returns:
        Value in [0, 1]
    """

    p = _normalize(p)
    q = _normalize(q)

    m = 0.5 * (p + q)

    return float(
        0.5 * entropy(p, m, base=2) + 0.5 * entropy(q, m, base=2)
    )


# -----------------------------
# Wasserstein Distance
# -----------------------------

def wasserstein(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute Wasserstein (Earth Mover's) distance.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    return float(wasserstein_distance(p, q))


# -----------------------------
# Population Stability Index (PSI)
# -----------------------------

def psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
) -> float:
    """
    Compute Population Stability Index.

    Commonly used in credit risk and production ML monitoring.
    """
    expected = _finite_sample(expected)
    actual = _finite_sample(actual)
    if bins < 2:
        raise ValidationError("PSI requires at least two bins.")

    # Bin edges are quantiles of the reference sample. The outer bins are
    # open-ended so that values outside the reference range still count.
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    n_bins = len(edges) + 1
    # side="left" puts a value equal to an edge below it, so a constant
    # reference still separates "same or lower" from "higher".
    expected_counts = np.bincount(
        np.searchsorted(edges, expected, side="left"), minlength=n_bins
    )
    actual_counts = np.bincount(
        np.searchsorted(edges, actual, side="left"), minlength=n_bins
    )

    expected_dist = expected_counts / len(expected)
    actual_dist = actual_counts / len(actual)

    expected_dist = np.clip(expected_dist, 1e-6, None)
    actual_dist = np.clip(actual_dist, 1e-6, None)

    psi_value = np.sum(
        (actual_dist - expected_dist)
        * np.log(actual_dist / expected_dist)
    )

    return float(psi_value)


# -----------------------------
# Helper summary function
# -----------------------------

def drift_summary(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
) -> dict[str, float]:
    """
    Compute multiple drift metrics between two raw samples.

    The samples may have different sizes. KL and Jensen-Shannon compare
    histograms over a shared set of bins.
    """
    reference = _finite_sample(reference)
    current = _finite_sample(current)
    edges = np.histogram_bin_edges(
        np.concatenate([reference, current]), bins=bins
    )
    ref_hist, _ = np.histogram(reference, bins=edges)
    cur_hist, _ = np.histogram(current, bins=edges)

    return {
        "kl_divergence": kl_divergence(ref_hist, cur_hist),
        "js_divergence": jensen_shannon_divergence(ref_hist, cur_hist),
        "wasserstein": wasserstein(reference, current),
        "psi": psi(reference, current, bins=bins),
    }
