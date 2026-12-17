"""
Tests for align_signals.

These tests define the contract. They are written BEFORE the implementation
(test-first) so that the expected behavior is unambiguous. Each test maps to
a clause in the docstring of align_signals.
"""

from __future__ import annotations

import numpy as np
import pytest

from audio_verify.tools.alignment import align_signals


# ---------------------------------------------------------------------------
# Fixtures: small, deterministic signals so tests are fast and reproducible.
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_rate() -> int:
    return 48000


@pytest.fixture
def sine_sweep(sample_rate: int) -> np.ndarray:
    """A 1-second 440 Hz sine, used as a stand-in for a synthetic sweep."""
    t = np.arange(sample_rate) / sample_rate
    return np.sin(2 * np.pi * 440.0 * t).astype(np.float64)

@pytest.fixture
def broadband_signal(sample_rate: int) -> np.ndarray:
    """A 1-second band-limited noise burst: aperiodic, unique peak."""
    rng = np.random.default_rng(seed=42)  # reproducible
    noise = rng.standard_normal(sample_rate)
    # Filter for limited band
    from scipy.signal import butter, sosfilt
    sos = butter(4, 0.4, output="sos")
    return sosfilt(sos, noise).astype(np.float64)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_align_returns_ok_status(sine_sweep, sample_rate):
    """A clean, identical signal must return status='ok'."""
    result = align_signals(sine_sweep, sine_sweep.copy(), sample_rate)
    assert result["status"] == "ok"


def test_align_detects_known_delay(sine_sweep, sample_rate):
    """A known delay must be recovered within one sample."""
    delay = 128
    out = np.concatenate([np.zeros(delay), sine_sweep[:-delay]])
    result = align_signals(sine_sweep, out, sample_rate)
    assert result["status"] == "ok"
    assert abs(result["offset_samples"] - (-delay)) <= 1


def test_align_returns_trimmed_signals(sine_sweep, sample_rate):
    """Aligned signals must have equal length and match overlap_samples."""
    delay = 64
    out = np.concatenate([np.zeros(delay), sine_sweep[:-delay]])
    result = align_signals(sine_sweep, out, sample_rate)
    assert len(result["ref_aligned"]) == len(result["out_aligned"])
    assert len(result["ref_aligned"]) == result["overlap_samples"]


def test_align_reports_high_confidence_for_clean_signal(broadband_signal, sample_rate):
    """A clean periodic signal should yield high confidence."""
    result = align_signals(broadband_signal, broadband_signal.copy(), sample_rate)
    assert result["status"] == "ok"
    assert result["confidence"] >= 0.9


# ---------------------------------------------------------------------------
# Contract: errors are data, not exceptions
# ---------------------------------------------------------------------------

def test_align_exceeding_max_offset_returns_error(sine_sweep, sample_rate):
    """An offset beyond max_offset_ms must return status='error', not raise."""
    delay = int(0.1 * sample_rate)  # 100 ms, exceeds default 50 ms
    out = np.concatenate([np.zeros(delay), sine_sweep[:-delay]])
    result = align_signals(sine_sweep, out, sample_rate, max_offset_ms=50.0)
    assert result["status"] == "error"
    assert result["reason"] == "offset_exceeds_limit"


def test_align_short_overlap_sets_note(sine_sweep, sample_rate):
    """A short overlap must be flagged in notes, not silently accepted."""
    delay = len(sine_sweep) - int(0.1 * sample_rate)  # leaves ~100 ms overlap
    out = np.concatenate([np.zeros(delay), sine_sweep[:-delay]])
    result = align_signals(sine_sweep, out, sample_rate, max_offset_ms=2000.0)
    if result["status"] == "ok":
        assert "short overlap" in result["notes"].lower()


# ---------------------------------------------------------------------------
# Contract: shape and type guarantees
# ---------------------------------------------------------------------------

def test_align_result_has_required_keys(sine_sweep, sample_rate):
    """The returned dict must contain every documented key."""
    result = align_signals(sine_sweep, sine_sweep.copy(), sample_rate)
    required = {
        "status",
        "offset_samples",
        "offset_ms",
        "confidence",
        "ref_aligned",
        "out_aligned",
        "overlap_samples",
        "notes",
    }
    assert required.issubset(result.keys())


def test_align_offset_ms_matches_samples(sine_sweep, sample_rate):
    """offset_ms must be offset_samples / sample_rate * 1000, within tolerance."""
    delay = 96
    out = np.concatenate([np.zeros(delay), sine_sweep[:-delay]])
    result = align_signals(sine_sweep, out, sample_rate)
    expected_ms = result["offset_samples"] / sample_rate * 1000.0
    assert result["offset_ms"] == pytest.approx(expected_ms, abs=0.01)


def test_align_low_confidence_for_unrelated_signals(sample_rate):
    """Two unrelated noise signals must yield low confidence."""
    rng = np.random.default_rng(seed=1)
    a = rng.standard_normal(sample_rate)
    b = rng.standard_normal(sample_rate)
    result = align_signals(a, b, sample_rate)
    assert result["status"] == "ok"
    assert result["confidence"] < 0.6