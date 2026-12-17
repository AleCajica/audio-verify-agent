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
    raise NotImplementedError("check_edge_cases: implement edge-case detection")