"""Run an end-to-end evaluation report for the signal detection engine."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from evaluation.metrics import (
    orthogonality_check,
    phase_alignment_score,
    temporal_consistency,
)
from cognitive_signal.data.generate_test_data import generate_synthetic_entries
from cognitive_signal.models.types import Phase
from cognitive_signal.pipeline import SignalDetectionPipeline


def _ground_truth_phases(n_entries: int) -> list[Phase]:
    if n_entries <= 0:
        return []

    phases: list[Phase] = []
    phase_id = 0

    first_end = min(19, n_entries - 1)
    phases.append(Phase(start=0, end=first_end, phase_id=phase_id))
    phase_id += 1

    if n_entries > 20:
        second_end = min(39, n_entries - 1)
        phases.append(Phase(start=20, end=second_end, phase_id=phase_id))
        phase_id += 1

    if n_entries > 40:
        phases.append(Phase(start=40, end=n_entries - 1, phase_id=phase_id))

    return phases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pipeline evaluation report.")
    parser.add_argument("--num-entries", type=int, default=60)
    args = parser.parse_args()

    entries = generate_synthetic_entries(num_entries=args.num_entries)
    pipeline = SignalDetectionPipeline()

    started = perf_counter()
    output = pipeline.process_journal(entries)
    elapsed = perf_counter() - started

    orthogonality = orthogonality_check(output.signal_vectors)
    consistency = temporal_consistency(output.temporal_signals)
    alignment = phase_alignment_score(output.phases, _ground_truth_phases(len(entries)))

    matrix = orthogonality["correlation_matrix"]
    print("Signal correlation matrix:")
    print(np.array2string(matrix, precision=3, suppress_small=True))

    print(f"Number of change points detected: {len(output.changepoints.merged_changepoints)}")
    print(f"HMM states found: {len(set(output.segmentation.state_sequence))}")
    print(f"Phase alignment score: {alignment:.3f}")

    violations = orthogonality["violations"]
    print("Any orthogonality violations:")
    if not violations:
        print("- None")
    else:
        for left, right, score in violations:
            print(f"- {left} vs {right}: corr={score:.3f}")

    print(f"Temporal consistency valid: {consistency['is_valid']}")
    if not consistency["is_valid"]:
        print(f"Temporal consistency issues: {len(consistency['issues'])}")

    per_entry = elapsed / len(entries) if entries else 0.0
    print(f"Processing time per entry: {per_entry:.6f} seconds")


if __name__ == "__main__":
    main()
