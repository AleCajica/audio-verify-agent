"""
Tests for check_edge_cases.

Each test maps to a clause in the docstring of check_edge_cases. The tests
are written BEFORE the implementation so the contract is unambiguous and
executable.
"""

from __future__ import annotations

import numpy as np
import pytest

from audio_verify.tools.edge_cases import check_edge_cases


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_rate() -> int:
    return 48000


@pytest.fixture
def clean_tone(sample_rate: int) -> np.ndarray:
    """A 1-second 440 Hz sine at amplitude 0.5: no clipping, no silence, no jumps."""
    t = np.arange(sample_rate) / sample_rate
    return (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float64)


@pytest.fixture
def clipped_tone(sample_rate: int) -> np.ndarray:
    """A sine at amplitude 1.5: clipped at ±1.0."""
    t = np.arange(sample_rate) / sample_rate
    return np.clip(1.5 * np.sin(2 * np.pi * 440.0 * t), -1.0, 1.0).astype(np.float64)


@pytest.fixture
def tone_with_silence(sample_rate: int) -> np.ndarray:
    """200 ms silence, 600 ms tone, 200 ms silence."""
    silence = np.zeros(int(0.2 * sample_rate))
    t = np.arange(int(0.6 * sample_rate)) / sample_rate
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    return np.concatenate([silence, tone, silence]).astype(np.float64)


# ---------------------------------------------------------------------------
# Happy path: clean signal
# ---------------------------------------------------------------------------

def test_clean_signal_returns_ok(clean_tone, sample_rate):
    """A clean tone must return status='ok' with no flags."""
    result = check_edge_cases(clean_tone, sample_rate)
    assert result["status"] == "ok"
    assert result["clip_detected"] is False
    assert result["denormals_detected"] is False
    assert result["silence_at_start"] is False
    assert result["silence_at_end"] is False
    assert result["discontinuity_count"] == 0


# ---------------------------------------------------------------------------
# Clipping
# ---------------------------------------------------------------------------

def test_clipping_detected(clipped_tone, sample_rate):
    """A clipped signal must set clip_detected=True and clip_count > 0."""
    result = check_edge_cases(clipped_tone, sample_rate)
    assert result["status"] == "ok"
    assert result["clip_detected"] is True
    assert result["clip_count"] > 0


def test_clip_count_matches_actual_clipped_samples(clipped_tone, sample_rate):
    """clip_count must equal the number of samples at or above threshold."""
    result = check_edge_cases(clipped_tone, sample_rate)
    expected = int(np.sum(np.abs(clipped_tone) >= 0.999))
    assert result["clip_count"] == expected


# ---------------------------------------------------------------------------
# Denormals
# ---------------------------------------------------------------------------

def test_denormals_detected(sample_rate):
    """Subnormal values must set denormals_detected=True."""
    signal = np.zeros(sample_rate)
    signal[100] = 1e-40  # subnormal in float32
    signal[200] = 1e-40
    result = check_edge_cases(signal, sample_rate)
    assert result["denormals_detected"] is True


def test_clean_zero_is_not_denormal(sample_rate):
    """Exact zeros are not denormals."""
    signal = np.zeros(sample_rate)
    result = check_edge_cases(signal, sample_rate)
    assert result["denormals_detected"] is False


# ---------------------------------------------------------------------------
# Silence at start and end
# ---------------------------------------------------------------------------

def test_silence_at_start_detected(tone_with_silence, sample_rate):
    """Leading silence >= min_silence_ms must set silence_at_start=True."""
    result = check_edge_cases(tone_with_silence, sample_rate)
    assert result["silence_at_start"] is True


def test_silence_at_end_detected(tone_with_silence, sample_rate):
    """Trailing silence >= min_silence_ms must set silence_at_end=True."""
    result = check_edge_cases(tone_with_silence, sample_rate)
    assert result["silence_at_end"] is True


def test_short_silence_not_flagged(sample_rate):
    """Silence shorter than min_silence_ms must not be flagged."""
    short_silence = np.zeros(int(0.005 * sample_rate))  # 5 ms < 10 ms default
    t = np.arange(int(0.5 * sample_rate)) / sample_rate
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    signal = np.concatenate([short_silence, tone]).astype(np.float64)
    result = check_edge_cases(signal, sample_rate)
    assert result["silence_at_start"] is False


# ---------------------------------------------------------------------------
# Discontinuities
# ---------------------------------------------------------------------------

def test_discontinuity_detected(sample_rate):
    """A large sample-to-sample jump must be flagged."""
    signal = np.zeros(sample_rate)
    signal[1000:2000] = 0.5
    signal[1000] = 0.9  # jump from 0 to 0.9
    result = check_edge_cases(signal, sample_rate)
    assert result["discontinuity_count"] > 0
    assert len(result["discontinuity_indices"]) > 0


def test_clean_tone_has_no_discontinuities(clean_tone, sample_rate):
    """A smooth sine must have no discontinuities."""
    result = check_edge_cases(clean_tone, sample_rate)
    assert result["discontinuity_count"] == 0
    assert result["discontinuity_indices"] == []


def test_discontinuity_indices_capped_at_20(sample_rate):
    """discontinuity_indices must be capped at 20 entries for readability."""
    signal = np.zeros(sample_rate)
    # Create 50 alternating jumps
    for i in range(50):
        signal[i * 100] = 0.9
        signal[i * 100 + 1] = 0.0
    result = check_edge_cases(signal, sample_rate)
    assert result["discontinuity_count"] >= 50
    assert len(result["discontinuity_indices"]) <= 20


# ---------------------------------------------------------------------------
# Contract: errors are data, not exceptions
# ---------------------------------------------------------------------------

def test_empty_signal_returns_error():
    """An empty array must return status='error'."""
    result = check_edge_cases(np.array([], dtype=np.float64), sample_rate=48000)
    assert result["status"] == "error"
    assert result["reason"] == "empty_signal"


def test_invalid_sample_rate_returns_error(clean_tone):
    """A non-positive sample rate must return status='error'."""
    result = check_edge_cases(clean_tone, sample_rate=0)
    assert result["status"] == "error"
    assert result["reason"] == "invalid_sample_rate"


def test_non_1d_signal_returns_error(sample_rate):
    """A 2-D array must return status='error'."""
    signal_2d = np.zeros((100, 2))
    result = check_edge_cases(signal_2d, sample_rate)
    assert result["status"] == "error"
    assert result["reason"] == "signals_must_be_1d"


def test_invalid_threshold_returns_error(clean_tone, sample_rate):
    """A clip threshold outside (0, 1] must return status='error'."""
    result = check_edge_cases(clean_tone, sample_rate, clip_threshold=1.5)
    assert result["status"] == "error"
    assert result["reason"] == "invalid_threshold"


# ---------------------------------------------------------------------------
# Contract: shape and type guarantees
# ---------------------------------------------------------------------------

def test_result_has_required_keys(clean_tone, sample_rate):
    """The returned dict must contain every documented key."""
    result = check_edge_cases(clean_tone, sample_rate)
    required = {
        "status",
        "clip_detected",
        "clip_count",
        "denormals_detected",
        "silence_at_start",
        "silence_at_end",
        "discontinuity_count",
        "discontinuity_indices",
        "notes",
    }
    assert required.issubset(result.keys())


def test_notes_summarizes_flags(tone_with_silence, sample_rate):
    """notes must mention the detected conditions."""
    result = check_edge_cases(tone_with_silence, sample_rate)
    assert "silence at start" in result["notes"].lower()
    assert "silence at end" in result["notes"].lower()