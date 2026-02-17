"""Pipeline orchestrator stub for the signal detection engine."""

from __future__ import annotations

from signal_engine.models.types import (
    JournalEntry,
    SignalDetectionOutput,
    SignalVector,
    TemporalSignal,
)


def run_pipeline(entry: JournalEntry) -> SignalDetectionOutput:
    """Run the full signal detection pipeline for one journal entry."""
    raise NotImplementedError(
        "Pipeline orchestration is not implemented yet. "
        "This function will connect layers 1-5."
    )
