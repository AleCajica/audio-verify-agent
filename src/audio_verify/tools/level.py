"""
Level matching utilities for audio verification.

This module provides the deterministic layer for matching the gain of an
output signal to a reference signal before metrics are computed. Level
matching MUST happen AFTER alignment and BEFORE metrics; otherwise, a
trivial gain difference (e.g., -3 dB in the C/C++ port) will dominate the
RMSE and mask the actual regressions you're trying to detect.

Design principles:
  - Deterministic only: no LLM, no heuristics.
  - Errors are data: failures return a dict with status="error", not exceptions.
  - No judgment: this module measures and applies gain; it does NOT decide
    if a large gain difference is a bug. It flags it in `notes`, and the
    agent decides what to do with that information.
"""

from __future__ import annotations

import numpy as np

# Threshold above which a gain difference is flagged as suspicious.
LARGE_GAIN_DB = 3.0

# Floor to avoid log10(0) and division by zero on silent signals.
EPS = 1e-12

def _level_db(signal: np.ndarray, method: str) -> float:
    """Measure the level of a 1-D signal in dBFS."""
    if method == "rms":
        level = np.sqrt(np.mean(signal ** 2))
    elif method == "peak":
        level = np.max(np.abs(signal))
    else:
        raise ValueError(f"Unsupported method: {method}")
    return 20.0 * np.log10(level + EPS)

def match_level(
    ref: np.ndarray,
    out: np.ndarray,
    method: str = "rms",
) -> dict:
    """
    Match the gain of `out` to `ref` so that downstream metrics compare
    like with like.

    This is the SECOND step of the verification pipeline. It MUST be called
    on already-aligned signals (output of `align_signals`). If signals are
    not aligned, the computed gain will be meaningless.

    Args:
        ref: Reference signal (1-D float array, already aligned).
        out: Output signal (1-D float array, already aligned).
        method: Level measurement method. "rms" (default) or "peak".
            - "rms": uses root-mean-square; perceptually closer to loudness.
            - "peak": uses absolute maximum; useful for clipping checks.

    Returns:
        dict with the following keys:

        status (str):
            "ok" or "error".

        gain_applied_db (float):
            Gain applied to `out` to match `ref`, in dB.
            Positive means `out` was quieter and was boosted.
            Negative means `out` was louder and was attenuated.
            Magnitude > 3.0 dB is a red flag (see `notes`).

        ref_level_db (float):
            Level of `ref` according to `method`, in dBFS.

        out_level_db (float):
            Level of `out` BEFORE matching, in dBFS.

        method (str):
            The method actually used ("rms" or "peak").

        out_matched (np.ndarray):
            `out` with `gain_applied_db` applied. Same length as `out`.
            This is what downstream metrics should consume.

        notes (str):
            Human-readable warnings. Includes "large gain difference" when
            |gain_applied_db| > 3.0. Empty string if none.

        reason (str):
            Only present when status="error". Machine-readable failure code:
            - "signals_must_be_1d"
            - "empty_signal"
            - "length_mismatch"
            - "invalid_method"
            - "silent_signal"

    What this function does NOT do:
        - It does NOT judge whether the gain difference is a bug.
          It reports the magnitude in `notes`; the agent decides.
        - It does NOT correct phase or delay (use `align_signals` for that).
        - It does NOT normalize peak-to-peak; it uses RMS or peak only.

    Example:
        >>> result = match_level(ref, out, method="rms")
        >>> result["status"]
        'ok'
        >>> result["gain_applied_db"]
        -0.42
        >>> result["notes"]
        ''
    """
    ref = np.asarray(ref)
    out = np.asarray(out)

    if ref.ndim != 1:
        return {"status": "error", "reason": "signals_must_be_1d",
                "message": f"ref has {ref.ndim} dims; expected 1"}
    if out.ndim != 1:
        return {"status": "error", "reason": "signals_must_be_1d",
                "message": f"out has {out.ndim} dims; expected 1"}
    if ref.size == 0:
        return {"status": "error", "reason": "empty_signal",
                "message": "ref is empty"}
    if out.size == 0:
        return {"status": "error", "reason": "empty_signal",
                "message": "out is empty"}
    if ref.shape != out.shape:
        return {"status": "error", "reason": "length_mismatch",
                "message": f"ref len={ref.size}, out len={out.size}"}
    if method not in ("rms", "peak"):
        return {"status": "error", "reason": "invalid_method",
                "message": f"method={method!r}; expected 'rms' or 'peak'"}

    # --- Measure levels ---
    ref_level_lin = np.sqrt(np.mean(ref ** 2)) if method == "rms" else np.max(np.abs(ref))
    out_level_lin = np.sqrt(np.mean(out ** 2)) if method == "rms" else np.max(np.abs(out))

    # Silent signals: gain is undefined; report as error.
    if ref_level_lin <= EPS:
        return {"status": "error", "reason": "silent_signal",
                "message": "ref level is ~0; gain undefined"}
    if out_level_lin <= EPS:
        return {"status": "error", "reason": "silent_signal",
                "message": "out level is ~0; gain undefined"}

    # --- Compute gain in dB ---
    ref_level_db = 20.0 * np.log10(ref_level_lin)
    out_level_db = 20.0 * np.log10(out_level_lin)
    gain_applied_db = ref_level_db - out_level_db

    # --- Apply gain to `out` (linear domain) ---
    gain_lin = 10.0 ** (gain_applied_db / 20.0)
    out_matched = out * gain_lin

    notes_parts = []
    if abs(gain_applied_db) > LARGE_GAIN_DB:
        notes_parts.append(
            f"large gain difference ({gain_applied_db:+.2f} dB > "
            f"{LARGE_GAIN_DB:.1f} dB threshold)"
        )

    return {
        "status": "ok",
        "gain_applied_db": float(gain_applied_db),
        "ref_level_db": float(ref_level_db),
        "out_level_db": float(out_level_db),
        "method": method,
        "out_matched": out_matched,
        "notes": "; ".join(notes_parts),
    }
    