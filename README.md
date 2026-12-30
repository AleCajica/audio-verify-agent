# audio-verify-agent

Agentic verification toolkit for audio DSP implementations.

## What this is

A tool-augmented AI agent that verifies a C/C++ audio DSP port against a
MATLAB reference implementation. The agent plans which tests to run, invokes
deterministic measurement tools, interprets the results, and produces a
diagnostic report - with mandatory human approval before any verdict is final.

The project is built around a strict separation:

- **Deterministic tools** measure and report. They never interpret.
- **The agent** decides what to measure and what the results mean.
- **Guardrails** enforce hard rules the agent cannot override.
- **A human** approves the final verdict.

## Purpose

Porting DSP algorithms from MATLAB to C/C++ (From research environments to productions') introduces subtle regressions:
float precision loss, coefficient rounding, group delay shifts, buffer
boundary bugs, denormals. Catching these requires measurements that are
reproducible, auditable, and correctly ordered (alignment before level
matching before metrics). This project automates that workflow while keeping
a human in the loop for the final call.

## Architecture
manifest.json + audio pairs

tools/ deterministic: align, level, metrics, spectral,
(no LLM) synthetic, edge cases

agent/ plan, act, observe, decide (loop)
(LLM + tools)

## The three questions

**What does the agent decide?**
Which tests to run based on the declared change, when more evidence is
needed, and how to interpret the error signature. It never computes
metrics itself.

**What does the human validate?**
The final verdict. The agent proposes PASS / PASS-with-warning / FAIL with
a diagnosis; the human approves, corrects, or rejects.

**What happens when something fails?**
A tool fails -> single retry -> escalate. Insufficient evidence-> the agent
declares "inconclusive" rather than inventing a conclusion. Budget
exhausted -> verdict "inconclusive" with whatever was measured.

## The verification pipeline

Order is mandatory. Inverting it produces invalid metrics.

1. `align_signals` - cross-correlation to compensate group delay.
   Negative offset = output is delayed relative to reference.
2. `match_level` - RMS or peak gain matching. Flags gain differences > 3 dB.
3. `compute_metrics` - RMSE, null test (dB), peak diff, clip/denormal flags.
   Thresholds: null test < -60 dB = inaudible; > -40 dB = audible.
4. `spectral_diff` - STFT difference by band. Divergence growing with
   frequency suggests float precision loss; concentrated in one band
   suggests a mis-tuned filter.

## Tools

| Tool | Layer | Purpose | Does NOT |
|---|---|---|---|
| `align_signals` | measurement | Compensate group delay via cross-correlation | Judge if offset is acceptable |
| `match_level` | measurement | Match gain via RMS or peak | Judge if gain difference is a bug |
| `compute_metrics` | measurement | RMSE, null test, clipping, denormals | Diagnose the cause |
| `spectral_diff` | measurement | Per-band spectral difference | Decide if divergence is acceptable |
| `run_synthetic_test` | decision | Generate sweep/impulse/multitone and run pipeline | Choose which test to run |
| `check_edge_cases` | decision | Detect clipping, denormals, silence, discontinuities | Correct or trim the signal |

## Project structure

src/audio_verify/
tools/ # deterministic layer (no LLM)
agent/ # loop, prompts, LLM client
guardrails/ # hard rules
reporting/ # report rendering
state/ # run context and artifacts
tests/ # contract tests, one file per tool
runs/ # per-run artifacts (gitignored)


## Status

- [x] `align_signals` - implemented, 9 contract tests passing
- [x] `match_level` - implemented, 13 contract tests passing
- [ ] `compute_metrics`
- [ ] `spectral_diff`
- [x] `run_synthetic_test` - implemented + 17 contract tests passing
- [x] `check_edge_cases` - skeleton + 18 contract tests
- [ ] registry (tool schemas for the LLM)
- [ ] agent loop
- [ ] guardrails
- [ ] reporting + human gate

## Running tests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## Design principles
- Errors are data. Tools return {"status": "error", "reason": "..."}, never raise. The agent must be able to react to failures.
- No judgment in tools. Tools measure and report. The agent decides.
- Thresholds live in the contract, not hidden in code. The agent needs them to reason.
- Order is mandatory. Align -> level -> metrics. Documented, tested, enforced by the agent's plan.
