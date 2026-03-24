# AGENTS.md

This file gives repo-level guidance to coding agents working in this project.

## Start Here

- Read `CLAUDE.md` for the project overview and architecture.
- Read `.github/copilot-instructions.md` for repo-specific coding guidance.
- Read `skills/trading-agent/SKILL.md` before changing trading logic, thresholds, multiagent behavior, MT5 execution, backtest rules, or live-risk controls.

## Project Scope

This repository contains a hybrid trading application built with:

- Streamlit UI
- MetaTrader5 live execution
- LightGBM ML classification
- Backtrader historical validation

Primary entry point:

- `Bot_IA_Hibido.py`

## Critical Rules

- Preserve consistency between training, backtest, and live execution.
- Do not introduce threshold drift between configured and active runtime thresholds.
- Keep feature engineering, `features_cols`, and inference inputs aligned.
- Do not weaken MT5 safety checks, production-live gates, or health gates casually.
- Treat multiagent vote thresholds, scores, and weights as trading-critical config.

## Trading Changes

If a task touches any of the following, consult `skills/trading-agent/SKILL.md` first and follow it as the operating contract:

- ML thresholds
- adaptive thresholds
- multiagent gating
- ATR sizing, SL, TP, trailing stop
- spread filters
- production-live readiness
- internal test reliability
- MT5 order placement and close logic

## Validation Expectations

After meaningful trading changes, verify as applicable:

- model training still works,
- backtest still runs,
- walk-forward data still exists when expected,
- exported metrics remain coherent,
- live feature generation still matches training assumptions,
- production/live gating still reflects the actual rule set.

## Zipline Lessons

Reference: `docs/zipline-comparison.md`

- Use Zipline as an architectural reference, not as a migration target.
- Favor stronger separation between strategy logic, execution planning, reporting, and UI.
- Keep backtest and live under the same decision contract.
- Improve simulation realism gradually without weakening MT5 live-safety controls.
- Prefer reusable modules in `src/` over adding more trading-critical logic directly to `Bot_IA_Hibido.py`.
