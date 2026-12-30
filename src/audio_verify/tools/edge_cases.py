"""
Edge-case detection for audio verification.

This module provides the deterministic layer for detecting conditions that
invalidate or bias downstream metrics: clipping, denormals, leading/trailing
silence, and discontinuities. These conditions do not necessarily indicate
a bug in the implementation under test — they indicate that the measurement
itself may be unreliable unless the condition is accounted for.

Design principles:
  - Deterministic only: no LLM, no heuristics beyond threshold checks.
  - Errors are data: failures return a dict with status="error", not exceptions.
  - No correction: this module detects and reports; it does NOT trim, fade,
    or otherwise modify the signal. Correction is the caller's responsibility.
  - No judgment: it reports flags and magnitudes; the agent decides whether
    each flag is blocking.
"""

from __future__ import annotations

import numpy as np

# Maximum number of discontinuity indices to report (readability cap).
MAX_DISCONTINUITY_INDICES = 20

# Floor to avoid log10(0) on silent regions.
EPS = 1e-12

def _leading_silence_ms(signal: np.ndarray, sample_rate: int,
                        silence_threshold_db: float) -> float:
    """Duration of the leading silent region, in milliseconds."""
    threshold_lin = 10.0 ** (silence_threshold_db / 20.0)
    abs_sig = np.abs(signal)
    # First sample whose magnitude exceeds the silence threshold.
    above = np.flatnonzero(abs_sig > threshold_lin)
    if above.size == 0:
        # Entire signal is silent.
        return len(signal) / sample_rate * 1000.0
    first_sound = int(above[0])
    return first_sound / sample_rate * 1000.0


def _trailing_silence_ms(signal: np.ndarray, sample_rate: int,
                         silence_threshold_db: float) -> float:
    """Duration of the trailing silent region, in milliseconds."""
    threshold_lin = 10.0 ** (silence_threshold_db / 20.0)
    abs_sig = np.abs(signal)
    above = np.flatnonzero(abs_sig > threshold_lin)
    if above.size == 0:
        return len(signal) / sample_rate * 1000.0
    last_sound = int(above[-1])
    trailing = len(signal) - 1 - last_sound
    return trailing / sample_rate * 1000.0

def check_edge_cases(
    signal: np.ndarray,
    sample_rate: int,
    clip_threshold: float = 0.999,
    denormal_threshold: float = 1e-38,
    silence_threshold_db: float = -60.0,
    min_silence_ms: float = 10.0,
    discontinuity_threshold: float = 0.5,
) -> dict:
    """
    Detect edge cases that may invalidate or bias verification metrics.

    This is the LAST tool of the decision layer. It should be run on BOTH
    the reference and the output signal (or on the output alone, if the
    reference is known to be clean). It reports flags; it does NOT modify
    the signal.

    Args:
        signal: Signal to inspect (1-D float array).
        sample_rate: Sample rate in Hz.
        clip_threshold: Absolute amplitude at or above which a sample is
            considered clipped. Default 0.999 (near full scale).
        denormal_threshold: Absolute amplitude below which a sample is
            considered subnormal. Default 1e-38 (float32 subnormal range).
        silence_threshold_db: Level below which a region is considered
            silence. Default -60 dBFS.
        min_silence_ms: Minimum duration of a silent region to be flagged.
            Default 10 ms. Shorter silences are ignored as normal pauses.
        discontinuity_threshold: Absolute sample-to-sample difference above
            which a discontinuity is flagged. Default 0.5 (half full scale).

    Returns:
        dict with the following keys:

        status (str):
            "ok" or "error".

        clip_detected (bool):
            True if any sample exceeds `clip_threshold`.

        clip_count (int):
            Number of samples at or above `clip_threshold`.

        denormals_detected (bool):
            True if any sample is below `denormal_threshold` but non-zero.
            Denormals are slow on most CPUs and often indicate a filter
            state that should be flushed to zero.

        silence_at_start (bool):
            True if the signal begins with a silent region >= min_silence_ms.

        silence_at_end (bool):
            True if the signal ends with a silent region >= min_silence_ms.

        discontinuity_count (int):
            Number of sample-to-sample jumps exceeding `discontinuity_threshold`.
            Non-zero often indicates buffer boundary bugs or missing fades.

        discontinuity_indices (list[int]):
            Sample indices where discontinuities occur (up to 20, for
            readability). Empty list if none.

        notes (str):
            Human-readable warnings summarizing the flags. Empty if clean.

        reason (str):
            Only present when status="error". Machine-readable failure code:
            - "signals_must_be_1d"
            - "empty_signal"
            - "invalid_sample_rate"
            - "invalid_threshold"

    What this function does NOT do:
        - It does NOT trim silence or correct discontinuities.
        - It does NOT judge whether a flag is blocking (a clipped signal
          might be intentional; the agent decides).
        - It does NOT compare against a reference; it inspects one signal
          at a time.

    Example:
        >>> result = check_edge_cases(signal, sample_rate=48000)
        >>> result["status"]
        'ok'
        >>> result["clip_detected"]
        False
        >>> result["silence_at_start"]
        True
        >>> result["notes"]
        'silence at start: 120.0 ms'
    """
    # --- Validation: errors are data, not exceptions ---
    signal = np.asarray(signal)

    if signal.ndim != 1:
        return {
            "status": "error",
            "reason": "signals_must_be_1d",
            "message": f"signal has {signal.ndim} dims; expected 1",
        }
    if signal.size == 0:
        return {
            "status": "error",
            "reason": "empty_signal",
            "message": "signal is empty",
        }
    if sample_rate <= 0:
        return {
            "status": "error",
            "reason": "invalid_sample_rate",
            "message": f"sample_rate={sample_rate}; must be > 0",
        }
    if not (0.0 < clip_threshold <= 1.0):
        return {
            "status": "error",
            "reason": "invalid_threshold",
            "message": f"clip_threshold={clip_threshold}; must be in (0, 1]",
        }
    if denormal_threshold <= 0 or discontinuity_threshold <= 0:
        return {
            "status": "error",
            "reason": "invalid_threshold",
            "message": "denormal/discontinuity thresholds must be > 0",
        }
    if min_silence_ms < 0:
        return {
            "status": "error",
            "reason": "invalid_threshold",
            "message": f"min_silence_ms={min_silence_ms}; must be >= 0",
        }

    abs_sig = np.abs(signal)

    # --- Clipping ---
    clip_mask = abs_sig >= clip_threshold
    clip_count = int(np.count_nonzero(clip_mask))
    clip_detected = clip_count > 0

    # --- Denormals ---
    # Non-zero but below the denormal threshold.
    denormal_mask = (abs_sig > 0.0) & (abs_sig < denormal_threshold)
    denormals_detected = bool(np.any(denormal_mask))

    # --- Leading / trailing silence ---
    lead_ms = _leading_silence_ms(signal, sample_rate, silence_threshold_db)
    trail_ms = _trailing_silence_ms(signal, sample_rate, silence_threshold_db)
    silence_at_start = lead_ms >= min_silence_ms
    silence_at_end = trail_ms >= min_silence_ms

    # --- Discontinuities ---
    # Sample-to-sample absolute difference.
    diffs = np.abs(np.diff(signal))
    disc_mask = diffs > discontinuity_threshold
    discontinuity_count = int(np.count_nonzero(disc_mask))
    # np.diff index i corresponds to the jump between signal[i] and signal[i+1];
    # report the index of the *second* sample of the jump (i+1).
    disc_indices = (np.flatnonzero(disc_mask) + 1).astype(int).tolist()
    disc_indices = disc_indices[:MAX_DISCONTINUITY_INDICES]

    # --- Notes ---
    notes_parts = []
    if clip_detected:
        notes_parts.append(f"clipping: {clip_count} samples at >= {clip_threshold}")
    if denormals_detected:
        n_denorm = int(np.count_nonzero(denormal_mask))
        notes_parts.append(f"denormals: {n_denorm} samples below {denormal_threshold}")
    if silence_at_start:
        notes_parts.append(f"silence at start: {lead_ms:.1f} ms")
    if silence_at_end:
        notes_parts.append(f"silence at end: {trail_ms:.1f} ms")
    if discontinuity_count > 0:
        notes_parts.append(
            f"discontinuities: {discontinuity_count} jumps > {discontinuity_threshold}"
        )

    return {
        "status": "ok",
        "clip_detected": clip_detected,
        "clip_count": clip_count,
        "denormals_detected": denormals_detected,
        "silence_at_start": silence_at_start,
        "silence_at_end": silence_at_end,
        "discontinuity_count": discontinuity_count,
        "discontinuity_indices": disc_indices,
        "notes": "; ".join(notes_parts),
    }