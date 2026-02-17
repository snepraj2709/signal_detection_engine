from __future__ import annotations

import re
from datetime import timedelta

import numpy as np

from signal_engine.data.generate_test_data import (
    DEFAULT_START_DATE,
    generate_synthetic_entries,
)
from signal_engine.models.types import (
    JournalEntry,
    SignalDetectionOutput,
    SignalVector,
    TemporalSignal,
)


def test_generate_60_entries_with_daily_timestamps() -> None:
    entries = generate_synthetic_entries()
    assert len(entries) == 60
    assert entries[0].timestamp == DEFAULT_START_DATE
    for previous, current in zip(entries, entries[1:]):
        assert current.timestamp - previous.timestamp == timedelta(days=1)


def test_generated_entries_are_non_empty_strings() -> None:
    entries = generate_synthetic_entries()
    for entry in entries:
        assert isinstance(entry.text, str)
        assert entry.text.strip() != ""


def test_generation_is_deterministic_for_defaults() -> None:
    first = generate_synthetic_entries()
    second = generate_synthetic_entries()
    assert [entry.entry_id for entry in first] == [entry.entry_id for entry in second]
    assert [entry.timestamp for entry in first] == [entry.timestamp for entry in second]
    assert [entry.text for entry in first] == [entry.text for entry in second]


def test_generated_entries_are_journal_entries_with_sentence_structure() -> None:
    entries = generate_synthetic_entries()
    for entry in entries:
        assert isinstance(entry, JournalEntry)
        assert any(mark in entry.text for mark in ".!?")
        sentence_parts = [part.strip() for part in re.split(r"[.!?]+", entry.text) if part.strip()]
        assert len(sentence_parts) >= 3


def test_all_dataclasses_instantiate_correctly() -> None:
    entry = JournalEntry(
        text="I sat in silence and reflected.",
        timestamp=DEFAULT_START_DATE,
        entry_id="entry_001",
    )
    signal_vector = SignalVector(
        embedding=np.zeros(8),
        valence=0.2,
        arousal=0.4,
        agency=0.7,
        self_focus=0.6,
        social_orientation=0.3,
        action_ratio=0.5,
    )
    temporal_signal = TemporalSignal(
        delta=0.1,
        trend=-0.2,
        volatility=0.3,
        persistence=0.8,
    )
    output = SignalDetectionOutput(
        journal_entry=entry,
        signal_vector=signal_vector,
        temporal_signal=temporal_signal,
        semantic_motion_score=0.45,
        dissonance_score=0.12,
        latent_state="transitional",
        changepoint_score=0.31,
    )

    assert output.journal_entry.entry_id == "entry_001"
    assert output.signal_vector.embedding.shape == (8,)
    assert output.temporal_signal.persistence == 0.8
    assert output.latent_state == "transitional"
    assert isinstance(output.layer_outputs, dict)
