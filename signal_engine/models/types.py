"""Core data types for the signal detection engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np


@dataclass(slots=True)
class JournalEntry:
    text: str
    timestamp: datetime
    entry_id: str


@dataclass(slots=True)
class SignalVector:
    embedding: np.ndarray
    valence: float
    arousal: float
    agency: float
    self_focus: float
    social_orientation: float
    action_ratio: float


@dataclass(slots=True)
class TemporalSignal:
    delta: float
    trend: float
    volatility: float
    persistence: float


@dataclass(slots=True)
class SegmentationOutput:
    state_sequence: list[int]
    transition_matrix: np.ndarray
    state_means: np.ndarray
    state_covariances: np.ndarray
    log_likelihood: float


@dataclass(slots=True)
class SemanticChangePoint:
    timestep: int
    distance: float
    method: str


@dataclass(slots=True)
class ChangePointOutput:
    signal_changepoints: dict[str, list[int]]
    semantic_changepoints: list[SemanticChangePoint]
    merged_changepoints: list[int]


@dataclass(slots=True)
class Phase:
    start: int
    end: int
    phase_id: int


@dataclass(slots=True)
class SignalDetectionOutput:
    journal_entry: JournalEntry
    signal_vector: SignalVector
    temporal_signal: TemporalSignal
    semantic_motion_score: float
    dissonance_score: float
    latent_state: str
    changepoint_score: float
    layer_outputs: dict[str, Any] = field(default_factory=dict)
