"""L3 On-Device Speech Recognition & Faithful Polish Abstract Contract.

Constitutional Layer: L3 (Abstract Contract — zero upward imports, zero peer adapter imports).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EngineTranscriptResult:
    """Immutable final output and stage telemetry of one dictation session."""

    raw_transcript: str
    final_text: str
    detected_language: str
    asr_elapsed_ms: float
    polish_elapsed_ms: float
    polish_outcome: str  # 'applied' | 'bypassed' | 'fallback_guardrail' | 'fallback_offline' | 'empty'
    audio_duration_sec: float


class EngineSession(ABC):
    """Per-utterance in-memory speech capture & inference session."""

    @abstractmethod
    def push_audio_16k(self, samples_16k: Any) -> None:
        """Append 16kHz mono float32 audio samples into the session's in-memory buffer."""

    @abstractmethod
    def finish(self) -> EngineTranscriptResult:
        """Complete recognition and faithful polish, returning immutable final text + telemetry."""

    @abstractmethod
    def abort(self) -> None:
        """Immediately discard all buffered in-memory audio without running inference."""


class SpeechEngine(ABC):
    """Lifecycle contract for an on-device speech recognition and polish pipeline."""

    @abstractmethod
    def create_session(self) -> EngineSession:
        """Initialize a new per-utterance session (and silently warm loopback connection if enabled)."""

    @abstractmethod
    def release_resources(self) -> None:
        """Release cached unified-memory model weights when unloading or shutting down."""
