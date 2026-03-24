# Zipline Comparison Notes

## Summary

This note summarizes the most relevant lessons from reviewing `quantopian/zipline` and comparing it with this repository.

## What Zipline Does Well

- Uses a clear event-driven lifecycle: `initialize`, `before_trading_start`, `handle_data`, `analyze`.
- Separates strategy logic from execution, data access, slippage, commission, and metrics.
- Treats orders, fills, and performance as first-class components.
- Produces structured performance outputs for analysis instead of mixing research and UI concerns.
- Models slippage and liquidity constraints more formally than a typical UI-first bot.

## How This Repo Differs

- This repo is a hybrid trading application, not just a backtest engine.
- It combines Streamlit UI, MT5 live execution, LightGBM inference, Backtrader validation, and a multiagent vote layer.
- It is more operational and broker-connected than Zipline, but less architecturally separated.
- A large amount of strategy, backtest, reporting, and live logic still converges in `Bot_IA_Hibido.py`.

## Main Takeaways For This Repo

- Do not copy Zipline literally; adapt its design ideas.
- The most valuable takeaway is stronger separation of responsibilities.
- Strategy decisions should come from reusable modules, not only from UI code.
- Execution planning, slippage assumptions, and reporting should become clearer components.
- Backtest and live should continue sharing the same decision contract to avoid drift.

## Improvements Worth Applying

- Extract and reuse a decision engine for ML plus confluence plus multiagent gating.
- Extract execution-plan helpers for sizing, bracket levels, and order metadata.
- Move reporting and result summaries into dedicated modules.
- Keep improving decision traces so every trade explains why it passed or failed.
- Formalize more of the backtest assumptions around fills, spread, and slippage.

## What Not To Copy Blindly

- Zipline's full asset/universe abstraction.
- Its Quantopian-specific workflow and legacy assumptions.
- A complete rewrite toward equities-first architecture.

## Practical Direction

The right path for this repository is a Zipline-inspired refactor, not a Zipline migration:

1. keep MT5 and Streamlit as the operating surface,
2. move strategy logic into reusable modules,
3. move execution planning into reusable modules,
4. move reporting and analytics out of the main app file,
5. improve simulation realism without weakening live safety gates.
