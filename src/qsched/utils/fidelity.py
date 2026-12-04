"""Hellinger fidelity and distance calculation utilities.

References:
    qiskit.quantum_info.hellinger_fidelity
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from qiskit.quantum_info import hellinger_fidelity


def compute_hellinger_fidelity(
    counts_ideal: Mapping[str, float] | None,
    counts_noisy: Mapping[str, float] | None,
) -> float:
    """Calculate Hellinger fidelity between ideal and noisy count distributions.

    Args:
        counts_ideal: Dict of ideal measurement counts or probabilities.
        counts_noisy: Dict of noisy measurement counts or probabilities.

    Returns:
        float: Hellinger fidelity bounded in [0.0, 1.0].

    Raises:
        ValueError: If either side is empty, None, holds a NaN, infinite or negative value, or sums to zero.
    """
    counts_ideal, counts_noisy = _require_counts(counts_ideal, counts_noisy)

    fidelity = float(hellinger_fidelity(counts_ideal, counts_noisy))
    return max(0.0, min(1.0, fidelity))


def compute_total_variation_distance(
    counts_ideal: Mapping[str, float] | None,
    counts_noisy: Mapping[str, float] | None,
) -> float:
    """Calculate Total Variation Distance (TVD) between two count distributions.

    TVD = 0.5 * sum_x |p_ideal(x) - p_noisy(x)| bounded in [0.0, 1.0].

    Args:
        counts_ideal: Dict of ideal measurement counts.
        counts_noisy: Dict of noisy measurement counts.

    Returns:
        float: Total Variation Distance bounded in [0.0, 1.0].

    Raises:
        ValueError: If either side is empty, None, holds a NaN, infinite or negative value, or sums to zero.
    """
    counts_ideal, counts_noisy = _require_counts(counts_ideal, counts_noisy)

    sum_ideal = sum(counts_ideal.values())
    sum_noisy = sum(counts_noisy.values())
    all_keys = set(counts_ideal) | set(counts_noisy)

    tvd = 0.5 * sum(
        abs(counts_ideal.get(k, 0) / sum_ideal - counts_noisy.get(k, 0) / sum_noisy)
        for k in all_keys
    )
    return float(max(0.0, min(1.0, tvd)))


def _require_counts(
    counts_ideal: Mapping[str, float] | None, counts_noisy: Mapping[str, float] | None
) -> tuple[Mapping[str, float], Mapping[str, float]]:
    """Return both sides, or raise ValueError if either is empty, None, holds a NaN, infinite or negative value, or sums to zero.

    A job that ran has counts on both sides, and a count is never negative, so any of
    these is a bug upstream rather than a low fidelity.
    """
    sides = {"ideal": counts_ideal, "noisy": counts_noisy}
    empty = [name for name, counts in sides.items() if not counts]
    if empty:
        raise ValueError(f"Empty counts on {_where(empty)}.")
    assert counts_ideal and counts_noisy  # checked above
    non_finite = [name for name, counts in sides.items() if counts and not all(map(math.isfinite, counts.values()))]
    if non_finite:
        raise ValueError(f"NaN or infinite counts on {_where(non_finite)}.")
    negative = [name for name, counts in sides.items() if counts and any(v < 0 for v in counts.values())]
    if negative:
        raise ValueError(f"Negative counts on {_where(negative)}.")
    zero_sum = [name for name, counts in sides.items() if counts and sum(counts.values()) == 0]
    if zero_sum:
        raise ValueError(f"Counts summing to zero on {_where(zero_sum)}.")
    return counts_ideal, counts_noisy


def _where(sides: list[str]) -> str:
    return "both sides" if len(sides) == 2 else f"the {sides[0]} side"
