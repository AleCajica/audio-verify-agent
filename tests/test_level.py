"""
Tests for match_level.

Each test maps to a clause in the docstring of match_level. The tests are
written BEFORE the implementation (test-first) so the contract is
unambiguous and executable.
"""

from __future__ import annotations

import numpy as np
import pytest

from audio_verify.tools.level import match_level


# ---------------------------------------------------------------------------
# Fixtures: deterministic signals with analytically known levels.
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_rate() -> int:
    return 48000


@pytest.fixture
def sine_reference(sample_rate: int) -> np.ndarray:
    """
    1-second 440 Hz sine with amplitude 0.5.
    RMS = 0.5 / sqrt(2) ≈ 0.3536 → ≈ -9.03 dBFS.
    """
    t = np.arange(sample_rate) / sample_rate
    return (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float64)


@pytest.fixture
def sine_half_amplitude(sample_rate: int) -> np.ndarray:
    """
    Same sine but with amplitude 0.25 (−6 dB relative to sine_reference).
    RMS = 0.25 / sqrt(2) ≈ 0.1768 → ≈ -15.05 dBFS.
    """
    t = np.arange(sample_rate) / sample_rate
    return (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float64)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_match_level_returns_ok_status(sine_reference):
    """A clean pair must return status='ok'."""
    result = match_level(sine_reference, sine_reference.copy())
    assert result["status"] == "ok"


def test_match_level_no_gain_for_identical_signals(sine_reference):
    """Identical signals must require ~0 dB of gain."""
    result = match_level(sine_reference, sine_reference.copy())
    assert result["gain_applied_db"] == pytest.approx(0.0, abs=0.01)


def test_match_level_detects_known_gain(sine_reference, sine_half_amplitude):
    """Half-amplitude output must require +6 dB of gain."""
    result = match_level(sine_reference, sine_half_amplitude)
    assert result["status"] == "ok"
    assert result["gain_applied_db"] == pytest.approx(6.02, abs=0.05)


def test_match_level_applies_gain_correctly(sine_reference, sine_half_amplitude):
    """After matching, the RMS of out_matched must equal the RMS of ref."""
    result = match_level(sine_reference, sine_half_amplitude)
    rms_ref = np.sqrt(np.mean(sine_reference**2))
    rms_matched = np.sqrt(np.mean(result["out_matched"] ** 2))
    assert rms_matched == pytest.approx(rms_ref, rel=1e-6)


def test_match_level_peak_method_works(sine_reference, sine_half_amplitude):
    """The 'peak' method must return the same gain for sine signals as 'rms'."""
    result = match_level(sine_reference, sine_half_amplitude, method="peak")
    assert result["status"] == "ok"
    assert result["method"] == "peak"
    assert result["gain_applied_db"] == pytest.approx(6.02, abs=0.05)


def test_match_level_reports_levels_correctly(sine_reference):
    """ref_level_db and out_level_db must reflect the input levels."""
    result = match_level(sine_reference, sine_reference.copy())
    expected_db = 20.0 * np.log10(0.5 / np.sqrt(2))
    assert result["ref_level_db"] == pytest.approx(expected_db, abs=0.05)
    assert result["out_level_db"] == pytest.approx(expected_db, abs=0.05)


# ---------------------------------------------------------------------------
# Contract: errors are data, not exceptions
# ---------------------------------------------------------------------------

def test_match_level_silent_out_returns_error(sine_reference):
    """A silent output cannot be leveled; must return status='error'."""
    silent = np.zeros_like(sine_reference)
    result = match_level(sine_reference, silent)
    assert result["status"] == "error"
    assert result["reason"] == "silent_signal"


def test_match_level_silent_ref_returns_error(sine_reference):
    """A silent reference has no level to match; must return status='error'."""
    silent = np.zeros_like(sine_reference)
    result = match_level(silent, sine_reference)
    assert result["status"] == "error"
    assert result["reason"] == "silent_signal"


def test_match_level_invalid_method_returns_error(sine_reference):
    """An unknown method must return status='error', not raise."""
    result = match_level(sine_reference, sine_reference.copy(), method="median")
    assert result["status"] == "error"
    assert result["reason"] == "invalid_method"


def test_match_level_length_mismatch_returns_error(sine_reference):
    """Signals of different lengths must return status='error'."""
    short = sine_reference[: len(sine_reference) // 2]
    result = match_level(sine_reference, short)
    assert result["status"] == "error"
    assert result["reason"] == "length_mismatch"


def test_match_level_empty_signal_returns_error(sample_rate):
    """An empty array must return status='error'."""
    empty = np.array([], dtype=np.float64)
    result = match_level(empty, empty)
    assert result["status"] == "error"
    assert result["reason"] == "empty_signal"


# ---------------------------------------------------------------------------
# Contract: large gain is a note, not an error
# ---------------------------------------------------------------------------

def test_match_level_large_gain_sets_note(sample_rate):
    """A gain difference > 3 dB must be flagged in notes, not rejected."""
    t = np.arange(sample_rate) / sample_rate
    ref = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float64)
    out = (0.05 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float64)  # −20 dB
    result = match_level(ref, out)
    assert result["status"] == "ok"
    assert abs(result["gain_applied_db"]) > 3.0
    assert "large gain difference" in result["notes"].lower()


# ---------------------------------------------------------------------------
# Contract: shape and type guarantees
# ---------------------------------------------------------------------------

def test_match_level_result_has_required_keys(sine_reference):
    """The returned dict must contain every documented key."""
    result = match_level(sine_reference, sine_reference.copy())
    required = {
        "status",
        "gain_applied_db",
        "ref_level_db",
        "out_level_db",
        "method",
        "out_matched",
        "notes",
    }
    assert required.issubset(result.keys())


def test_match_level_out_matched_same_length_as_out(sine_reference, sine_half_amplitude):
    """out_matched must have the same length as the input `out`."""
    result = match_level(sine_reference, sine_half_amplitude)
    assert len(result["out_matched"]) == len(sine_half_amplitude)