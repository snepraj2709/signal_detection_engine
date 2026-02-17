"""Evaluation metrics for the signal detection pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np

from cognitive_signal.changepoint.detector import SCALAR_SIGNALS
from cognitive_signal.models.types import Phase, SignalVector, TemporalSignal


def orthogonality_check(signal_vectors: list[SignalVector]) -> dict[str, Any]:
    """Compute scalar-signal correlation matrix and flag strong coupling."""
    feature_names = list(SCALAR_SIGNALS)
    n_features = len(feature_names)

    if not signal_vectors:
        corr = np.eye(n_features, dtype=np.float32)
    else:
        matrix = np.asarray(
            [
                [float(getattr(vector, name)) for name in feature_names]
                for vector in signal_vectors
            ],
            dtype=np.float32,
        )
        if matrix.shape[0] < 2:
            corr = np.eye(n_features, dtype=np.float32)
        else:
            corr = np.corrcoef(matrix, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 1.0)

    violations: list[tuple[str, str, float]] = []
    for left in range(n_features):
        for right in range(left + 1, n_features):
            score = float(corr[left, right])
            if abs(score) > 0.5:
                violations.append((feature_names[left], feature_names[right], score))

    return {
        "feature_names": feature_names,
        "correlation_matrix": np.asarray(corr, dtype=np.float32),
        "violations": violations,
    }


def temporal_consistency(
    temporal_signals: dict[str, list[TemporalSignal]],
) -> dict[str, Any]:
    """Validate that temporal metrics are finite and in expected ranges."""
    issues: list[dict[str, Any]] = []
    checked_points = 0

    for signal_name, sequence in temporal_signals.items():
        for index, temporal in enumerate(sequence):
            checked_points += 1
            values = [
                float(temporal.delta),
                float(temporal.trend),
                float(temporal.volatility),
                float(temporal.persistence),
            ]
            if not all(np.isfinite(values)):
                issues.append(
                    {
                        "signal": signal_name,
                        "index": index,
                        "reason": "non-finite values",
                    }
                )
                continue
            if temporal.volatility < 0.0:
                issues.append(
                    {
                        "signal": signal_name,
                        "index": index,
                        "reason": "negative volatility",
                    }
                )
            if temporal.persistence < -1.0 or temporal.persistence > 1.0:
                issues.append(
                    {
                        "signal": signal_name,
                        "index": index,
                        "reason": "persistence out of range [-1, 1]",
                    }
                )

    return {
        "is_valid": len(issues) == 0,
        "checked_points": checked_points,
        "issues": issues,
    }


def phase_alignment_score(
    detected_phases: list[Phase], ground_truth_phases: list[Phase]
) -> float:
    """Compute the percentage of entries with matching phase labels."""
    if not detected_phases and not ground_truth_phases:
        return 1.0

    last_detected = max((phase.end for phase in detected_phases), default=-1)
    last_truth = max((phase.end for phase in ground_truth_phases), default=-1)
    n_entries = max(last_detected, last_truth) + 1
    if n_entries <= 0:
        return 1.0

    detected_labels = _phase_labels_by_order(detected_phases, n_entries=n_entries)
    truth_labels = _phase_labels_by_order(ground_truth_phases, n_entries=n_entries)

    matches = sum(1 for left, right in zip(detected_labels, truth_labels) if left == right)
    return float(matches / n_entries)


def _phase_labels_by_order(phases: list[Phase], n_entries: int) -> list[int]:
    labels = [-1] * n_entries
    for ordered_label, phase in enumerate(sorted(phases, key=lambda item: item.start)):
        start = max(0, phase.start)
        end = min(n_entries - 1, phase.end)
        for index in range(start, end + 1):
            labels[index] = ordered_label
    return labels


__all__ = [
    "orthogonality_check",
    "temporal_consistency",
    "phase_alignment_score",
]
