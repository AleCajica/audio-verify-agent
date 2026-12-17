"""
Synthetic test signal generation and execution for audio verification.

This module provides the deterministic layer for generating signals with
analytically known properties (sine sweeps, impulses, multitone signals)
and running the full verification pipeline on them. Synthetic signals are
the preferred verification method when the change under test affects
frequency response, phase, or transient behavior, because the expected
output is known a priori.

Design principles:
  - Deterministic only: no LLM, no heuristics beyond signal generation.
  - Errors are data: failures return a dict with status="error", not exceptions.
  - Composition over reimplementation: this module calls align_signals,
    match_level, and compute_metrics; it does NOT duplicate their logic.
  - No judgment: it returns measurements; the agent decides what they mean.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Signal generators
# ---------------------------------------------------------------------------

def _generate_sweep(
    sample_rate: int,
    duration_s: float,
    f_start: float = 20.0,
    f_end: float = 20000.0,
) -> np.ndarray:
    """
    Logarithmic sine sweep (exponential chirp) from f_start to f_end.

    Phase is the integral of instantaneous frequency:
        phi(t) = 2*pi * f_start * T / ln(f_end/f_start) * (exp(t/T * ln(f_end/f_start)) - 1)
    """
    n = int(round(sample_rate * duration_s))
    t = np.arange(n) / sample_rate
    T = duration_s
    k = np.log(f_end / f_start) / T
    phase = 2.0 * np.pi * f_start * (np.exp(k * t) - 1.0) / k
    return np.sin(phase)


def _generate_impulse(
    sample_rate: int,
    duration_s: float = 2.0,
    pad_samples: int = 0,
) -> np.ndarray:
    """
    Single-sample impulse (Dirac delta) with optional zero padding.

    The impulse is placed at index `pad_samples` so that any pre-ringing
    or group-delay shift is observable on both sides. Total length is
    at least 1 sample; if duration_s > 0, the signal is zero-padded to
    `round(sample_rate * duration_s)` samples.
    """
    n = max(1, int(round(sample_rate * duration_s)))
    sig = np.zeros(n, dtype=np.float64)
    idx = min(pad_samples, n - 1)
    sig[idx] = 1.0
    return sig


def _generate_multitone(
    sample_rate: int,
    duration_s: float,
    frequencies: list[float] | None = None,
) -> np.ndarray:
    """
    Sum of fixed-frequency sines with equal amplitude.

    Default frequencies are spread across the audible band. Amplitudes are
    scaled by 1/N so the sum does not clip.
    """
    if frequencies is None:
        frequencies = [100.0, 1000.0, 5000.0, 10000.0]
    n = int(round(sample_rate * duration_s))
    t = np.arange(n) / sample_rate
    sig = np.zeros(n, dtype=np.float64)
    for f in frequencies:
        sig += np.sin(2.0 * np.pi * f * t)
    sig /= max(1, len(frequencies))
    return sig


def _generate_silence_then_tone(
    sample_rate: int,
    duration_s: float,
    silence_fraction: float = 0.5,
    tone_frequency: float = 1000.0,
) -> np.ndarray:
    """
    Silence followed by a tone. Useful for onset detection and buffer
    boundary checks.
    """
    n = int(round(sample_rate * duration_s))
    n_silence = int(round(n * silence_fraction))
    t = np.arange(n - n_silence) / sample_rate
    tone = np.sin(2.0 * np.pi * tone_frequency * t)
    return np.concatenate([np.zeros(n_silence, dtype=np.float64), tone])


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_synthetic_test(
    test_type: str,
    sample_rate: int,
    duration_s: float = 2.0,
    pipeline_fn=None,
    **kwargs,
) -> dict:
    """
        Generate a synthetic test signal, run it through the verification
        pipeline, and return structured measurements.
    
        This is the FIRST tool of the decision layer. It allows the agent to
        choose WHAT to test based on the declared change (e.g., a filter
        coefficient change suggests a sweep; a buffer size change suggests an
        impulse or edge-case test).
    
        Args:
            test_type: Type of synthetic signal to generate. One of:
                - "sweep": logarithmic sine sweep (20 Hz to 20 kHz). Best for
                  frequency response verification. Detects coefficient rounding,
                  filter mis-tuning, and bandwidth issues.
                - "impulse": single-sample impulse (Dirac delta). Best for
                  impulse response and phase verification. Detects group delay
                  shifts and pole displacement.
                - "multitone": sum of fixed-frequency sines. Best for
                  quick per-band level checks. Detects gain staging issues.
                - "silence_then_tone": silence followed by a tone. Best for
                  onset detection and buffer boundary issues.
    
            sample_rate: Sample rate in Hz. Must match the pipeline's rate.
    
            duration_s: Duration of the generated signal in seconds.
                Default 2.0. Ignored for "impulse" (always 1 sample plus padding).
    
            pipeline_fn: Callable that takes (ref, out, sample_rate) and returns
                a metrics dict. Typically a composition of align_signals,
                match_level, and compute_metrics. If None, the function returns
                only the generated signal without running the pipeline.
    
            **kwargs: Additional parameters passed to the signal generator
                (e.g., f_start, f_end for sweep; frequencies for multitone).
    
        Returns:
            dict with the following keys:
    
            status (str):
                "ok" or "error".
    
            test_type (str):
                The test type actually executed.
    
            signal (np.ndarray):
                The generated synthetic signal (the "reference" for this test).
    
            pipeline_result (dict or None):
                The metrics dict returned by pipeline_fn, if provided.
                None if pipeline_fn is None.
    
            notes (str):
                Human-readable warnings (e.g., "sweep exceeds Nyquist",
                "impulse shorter than filter length"). Empty string if none.
    
            reason (str):
                Only present when status="error". Machine-readable failure code:
                - "invalid_test_type"
                - "invalid_sample_rate"
                - "invalid_duration"
                - "sweep_exceeds_nyquist"
                - "pipeline_failed"
    
        What this function does NOT do:
            - It does NOT interpret the pipeline results. It returns them; the
              agent decides if the divergence is acceptable.
            - It does NOT diagnose the cause of any divergence.
            - It does NOT choose the test type. The agent chooses; this tool
              executes.
    
        Example:
            >>> result = run_synthetic_test("sweep", sample_rate=48000,
            ...                             pipeline_fn=my_pipeline)
            >>> result["status"]
            'ok'
            >>> result["test_type"]
            'sweep'
            >>> result["pipeline_result"]["null_test_db"]
            -47.3
        """

    # --- Validation: errors are data, not exceptions ---
    valid_types = ("sweep", "impulse", "multitone", "silence_then_tone")
    if test_type not in valid_types:
        return {
            "status": "error",
            "reason": "invalid_test_type",
            "message": f"test_type={test_type!r}; expected one of {valid_types}",
        }

    if sample_rate <= 0:
        return {
            "status": "error",
            "reason": "invalid_sample_rate",
            "message": f"sample_rate={sample_rate}; must be > 0",
        }

    if duration_s <= 0 and test_type != "impulse":
        return {
            "status": "error",
            "reason": "invalid_duration",
            "message": f"duration_s={duration_s}; must be > 0",
        }

    # --- Generate the signal ---
    notes_parts = []

    if test_type == "sweep":
        f_start = kwargs.get("f_start", 20.0)
        f_end = kwargs.get("f_end", 20000.0)
        nyquist = sample_rate / 2.0
        if f_end > nyquist:
            return {
                "status": "error",
                "reason": "sweep_exceeds_nyquist",
                "message": f"f_end={f_end} Hz > Nyquist={nyquist} Hz",
            }
        if f_start <= 0 or f_end <= f_start:
            return {
                "status": "error",
                "reason": "invalid_duration",  # or a dedicated reason
                "message": f"invalid sweep band: f_start={f_start}, f_end={f_end}",
            }
        signal = _generate_sweep(sample_rate, duration_s, f_start, f_end)

    elif test_type == "impulse":
        pad_samples = kwargs.get("pad_samples", int(round(sample_rate * 0.05)))
        signal = _generate_impulse(sample_rate, duration_s, pad_samples)
        notes_parts.append("impulse placed at pad_samples offset")

    elif test_type == "multitone":
        frequencies = kwargs.get("frequencies", None)
        if frequencies is not None:
            nyquist = sample_rate / 2.0
            if any(f <= 0 or f >= nyquist for f in frequencies):
                return {
                    "status": "error",
                    "reason": "invalid_test_type",  # or a dedicated reason
                    "message": f"multitone frequencies must be in (0, {nyquist}) Hz",
                }
        signal = _generate_multitone(sample_rate, duration_s, frequencies)

    elif test_type == "silence_then_tone":
        silence_fraction = kwargs.get("silence_fraction", 0.5)
        tone_frequency = kwargs.get("tone_frequency", 1000.0)
        nyquist = sample_rate / 2.0
        if tone_frequency <= 0 or tone_frequency >= nyquist:
            return {
                "status": "error",
                "reason": "invalid_test_type",
                "message": f"tone_frequency={tone_frequency} Hz out of range",
            }
        signal = _generate_silence_then_tone(
            sample_rate, duration_s, silence_fraction, tone_frequency
        )

    # --- Run the pipeline if provided ---
    pipeline_result = None
    if pipeline_fn is not None:
        try:
            pipeline_result = pipeline_fn(signal, signal, sample_rate)
        except Exception as exc:  # noqa: BLE001 - errors are data
            return {
                "status": "error",
                "reason": "pipeline_failed",
                "message": f"pipeline_fn raised {type(exc).__name__}: {exc}",
            }

        # Propagate pipeline-reported errors (dict with status="error")
        if isinstance(pipeline_result, dict) and pipeline_result.get("status") == "error":
            return {
                "status": "error",
                "reason": "pipeline_failed",
                "message": (
                    f"pipeline_fn returned error: "
                    f"reason={pipeline_result.get('reason', 'unknown')}"
                ),
                "pipeline_result": pipeline_result,
            }
        
    return {
        "status": "ok",
        "test_type": test_type,
        "signal": signal,
        "pipeline_result": pipeline_result,
        "notes": "; ".join(notes_parts),
    }