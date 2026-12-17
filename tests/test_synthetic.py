"""
Tests for run_synthetic_test.

Each test maps to a clause in the docstring of run_synthetic_test. The
tests are written BEFORE the implementation so the contract is
unambiguous and executable.
"""

from __future__ import annotations

import numpy as np
import pytest

from audio_verify.tools.synthetic import run_synthetic_test


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_rate() -> int:
    return 48000


@pytest.fixture
def dummy_pipeline():
    """A minimal pipeline that returns a fixed metrics dict."""
    def _pipeline(ref, out, sample_rate):
        return {
            "status": "ok",
            "rmse": 0.001,
            "null_test_db": -60.0,
            "clip_detected": False,
            "denormals_detected": False,
            "notes": "",
        }
    return _pipeline


# ---------------------------------------------------------------------------
# Happy path: signal generation
# ---------------------------------------------------------------------------

def test_sweep_returns_ok_status(sample_rate):
    """A valid sweep request must return status='ok'."""
    result = run_synthetic_test("sweep", sample_rate)
    assert result["status"] == "ok"
    assert result["test_type"] == "sweep"


def test_sweep_signal_has_expected_length(sample_rate):
    """The generated sweep must have duration_s * sample_rate samples."""
    result = run_synthetic_test("sweep", sample_rate, duration_s=1.0)
    assert len(result["signal"]) == sample_rate


def test_sweep_signal_is_not_silent(sample_rate):
    """A sweep must have non-zero energy."""
    result = run_synthetic_test("sweep", sample_rate)
    assert np.sqrt(np.mean(result["signal"] ** 2)) > 0.01


def test_impulse_returns_ok_status(sample_rate):
    """A valid impulse request must return status='ok'."""
    result = run_synthetic_test("impulse", sample_rate)
    assert result["status"] == "ok"
    assert result["test_type"] == "impulse"


def test_impulse_has_single_peak(sample_rate):
    """An impulse must have exactly one sample at full scale and the rest near zero."""
    result = run_synthetic_test("impulse", sample_rate)
    signal = result["signal"]
    peak_indices = np.where(np.abs(signal) > 0.99)[0]
    assert len(peak_indices) == 1


def test_multitone_returns_ok_status(sample_rate):
    """A valid multitone request must return status='ok'."""
    result = run_synthetic_test("multitone", sample_rate, frequencies=[440.0, 1000.0])
    assert result["status"] == "ok"
    assert result["test_type"] == "multitone"


def test_silence_then_tone_returns_ok_status(sample_rate):
    """A valid silence_then_tone request must return status='ok'."""
    result = run_synthetic_test("silence_then_tone", sample_rate)
    assert result["status"] == "ok"
    assert result["test_type"] == "silence_then_tone"


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

def test_pipeline_result_is_returned(sample_rate, dummy_pipeline):
    """When pipeline_fn is provided, pipeline_result must be populated."""
    result = run_synthetic_test("sweep", sample_rate, pipeline_fn=dummy_pipeline)
    assert result["status"] == "ok"
    assert result["pipeline_result"] is not None
    assert result["pipeline_result"]["null_test_db"] == -60.0


def test_pipeline_result_is_none_without_pipeline(sample_rate):
    """When pipeline_fn is None, pipeline_result must be None."""
    result = run_synthetic_test("sweep", sample_rate, pipeline_fn=None)
    assert result["status"] == "ok"
    assert result["pipeline_result"] is None


def test_pipeline_failure_returns_error(sample_rate):
    """If the pipeline returns an error, the tool must propagate it as error."""
    def failing_pipeline(ref, out, sample_rate):
        return {"status": "error", "reason": "alignment_failed"}

    result = run_synthetic_test("sweep", sample_rate, pipeline_fn=failing_pipeline)
    assert result["status"] == "error"
    assert result["reason"] == "pipeline_failed"


# ---------------------------------------------------------------------------
# Contract: errors are data, not exceptions
# ---------------------------------------------------------------------------

def test_invalid_test_type_returns_error(sample_rate):
    """An unknown test type must return status='error', not raise."""
    result = run_synthetic_test("chirp", sample_rate)
    assert result["status"] == "error"
    assert result["reason"] == "invalid_test_type"


def test_invalid_sample_rate_returns_error():
    """A non-positive sample rate must return status='error'."""
    result = run_synthetic_test("sweep", sample_rate=0)
    assert result["status"] == "error"
    assert result["reason"] == "invalid_sample_rate"


def test_invalid_duration_returns_error(sample_rate):
    """A non-positive duration must return status='error'."""
    result = run_synthetic_test("sweep", sample_rate, duration_s=0)
    assert result["status"] == "error"
    assert result["reason"] == "invalid_duration"


def test_sweep_exceeding_nyquist_returns_error(sample_rate):
    """A sweep with f_end above Nyquist must return status='error'."""
    result = run_synthetic_test("sweep", sample_rate, f_end=30000.0)
    assert result["status"] == "error"
    assert result["reason"] == "sweep_exceeds_nyquist"


# ---------------------------------------------------------------------------
# Contract: shape and type guarantees
# ---------------------------------------------------------------------------

def test_result_has_required_keys(sample_rate):
    """The returned dict must contain every documented key."""
    result = run_synthetic_test("sweep", sample_rate)
    required = {
        "status",
        "test_type",
        "signal",
        "pipeline_result",
        "notes",
    }
    assert required.issubset(result.keys())


def test_signal_is_float_array(sample_rate):
    """The generated signal must be a float ndarray."""
    result = run_synthetic_test("sweep", sample_rate)
    assert isinstance(result["signal"], np.ndarray)
    assert result["signal"].dtype.kind == "f"