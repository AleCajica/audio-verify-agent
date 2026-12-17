"""
Signal alignment utilities for audio verification.

This module provides the deterministic layer for time-aligning a reference
signal against an output signal before any metric is computed. Alignment
MUST happen before level matching and metrics; otherwise, group delay
differences will dominate the error and render all measurements useless.

Design principles:
  - Deterministic only: no LLM, no heuristics beyond cross-correlation.
  - Errors are data: failures return a dict with status="error", not exceptions.
  - No judgment: this module measures offset; it does NOT decide if it's acceptable.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import correlate, correlation_lags

def align_signals(
    ref: np.ndarray,
    out: np.ndarray,
    sample_rate: int,
    max_offset_ms: float = 50.0,
) -> dict:
    """
    Align an output signal to a reference signal via cross-correlation.

    This is the FIRST step of the verification pipeline. It compensates for
    group delay introduced by the C/C++ port (e.g., filter latency, buffer
    lookahead, or block-based processing) so that downstream metrics compare
    like with like.

    Args:
        ref: Reference signal (1-D float array, typically the MATLAB baseline).
        out: Output signal (1-D float array, typically the C/C++ port).
        sample_rate: Sample rate in Hz. Must match for both signals.
        max_offset_ms: Maximum acceptable offset in milliseconds. If the
            detected offset exceeds this, the tool returns status="error"
            with reason "offset_exceeds_limit".

    Returns:
        dict with the following keys:

        status (str):
            "ok" or "error".

        offset_samples (int):
            Shift applied to `out` to align it with `ref`.
            Negative means `out` is dalayed relative to `ref` (i.e., out arrives late).

        offset_ms (float):
            Same offset expressed in milliseconds.

        confidence (float, 0.0-1.0):
            Clarity of the cross-correlation peak.
            Confidence is a normalized z-score of the correlation peak;
            values below 0.6 indicate ambiguity.

        ref_aligned (np.ndarray):
            `ref` trimmed to the overlap region.

        out_aligned (np.ndarray):
            `out` shifted and trimmed to the overlap region.

        overlap_samples (int):
            Number of usable samples after alignment.
            < sample_rate (i.e., < 1 second) means the comparison is unreliable.

        notes (str):
            Human-readable warnings (e.g., "ambiguous peak", "short overlap").
            Empty string if none.

        reason (str):
            Only present when status="error". Machine-readable failure code.

    What this function does NOT do:
        - It does NOT judge whether the offset is acceptable.
        - It does NOT correct gain differences (use match_level for that).
        - It does NOT verify that both signals represent the same content.

    Example:
        >>> result = align_signals(ref, out, sample_rate=48000)
        >>> result["status"]
        'ok'
        >>> result["offset_samples"]
        -128
        >>> result["confidence"]
        0.99
    """
    if ref.ndim != 1 or out.ndim != 1:
        return {"status": "error", "reason": "signals_must_be_1d"}
    if len(ref) == 0 or len(out) == 0:
        return {"status": "error", "reason": "empty_signal"}
    if sample_rate <= 0:
        return {"status": "error", "reason": "invalid_sample_rate"}
    
    corr = correlate(ref, out, mode='full')
    lags = correlation_lags(len(ref), len(out), mode='full')

    peak_idx = int(np.argmax(np.abs(corr)))
    peak_lag = int(lags[peak_idx])

    abs_corr = np.abs(corr)
    peak_value = abs_corr[peak_idx]
    mean_corr = abs_corr.mean()
    std_corr = abs_corr.std() + 1e-12
    z_score = (peak_value - mean_corr) / std_corr

    # Normalize to [0,1]: z=3 → ~0.5, z=10 → ~0.9, z=20 → ~0.95
    confidence = float(z_score / (z_score + 10.0)) if z_score > 0 else 0.0
    max_offset_samples = int(max_offset_ms * sample_rate / 1000.0)
    if abs(peak_lag) > max_offset_samples:
        return {
            "status": "error",
            "reason": "offset_exceeds_limit",
            "offset_samples": peak_lag,
            "offset_ms": peak_lag / sample_rate * 1000.0,
        }

    if peak_lag < 0:
        d = -peak_lag
        ref_aligned = ref[d:]
        out_aligned = out[:len(out) - d]
    else:
        d = peak_lag
        ref_aligned = ref[:len(ref) - d]
        out_aligned = out[d:]

    overlap = min(len(ref_aligned), len(out_aligned))
    ref_aligned = ref_aligned[:overlap]
    out_aligned = out_aligned[:overlap]

    notes_parts = []
    if confidence < 0.6:
        notes_parts.append("ambiguous peak")
    if overlap < sample_rate:
        notes_parts.append("short overlap")
    if np.sign(corr[peak_idx]) < 0:
        notes_parts.append("phase inversion detected")

    return {
        "status": "ok",
        "offset_samples": peak_lag,
        "offset_ms": peak_lag / sample_rate * 1000.0,
        "confidence": confidence,
        "ref_aligned": ref_aligned,
        "out_aligned": out_aligned,
        "overlap_samples": overlap,
        "notes": "; ".join(notes_parts),
    }