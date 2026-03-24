---
name: trading-agent
description: Use when modifying or analyzing the hybrid forex/crypto trading bot that combines MT5 execution, LightGBM signals, Backtrader validation, and a multiagent voting layer.
version: 1.0.0
---

# Hybrid Trading Agent Skill

## Purpose

This skill helps an agent work safely on the hybrid trading application in this repository.

The application is not a generic trading bot. It is a stateful Streamlit app with three linked layers:

1. historical data ingestion from MT5,
2. feature engineering and ML training,
3. backtest plus live execution with the same decision constraints.

Any change must preserve train/backtest/live consistency.

## When to Use

- Updating signal logic
- Adjusting thresholds or confidence gates
- Modifying multiagent voting behavior
- Changing MT5 execution or position management
- Refining backtest rules
- Reviewing live-risk logic
- Adding new diagnostics, exports, or operating instructions

## Core Operating Principles

1. Protect live-trading safety before improving aggressiveness.
2. Keep threshold behavior consistent between training and live execution.
3. Keep feature names and order synchronized across training, inference, and backtest data feeds.
4. Prefer explicit gates over implicit assumptions.
5. Do not weaken spread, volatility, session, or risk controls without a clear reason.
6. Favor `NO TRADE` behavior over ambiguous or weak entries.

## Repo-Specific Architecture

- Main app: `Bot_IA_Hibido.py`
- Streamlit session state persists critical runtime values.
- MT5 provides market data and live order routing.
- LightGBM produces directional probabilities.
- Backtrader validates execution logic historically.
- Multiagent voting adds a second decision layer on top of technical and ML signals.

## Critical State And Config

Treat these values as high-sensitivity parameters:

- `st.session_state.threshold`
- `use_adaptive_thresholds`
- `short_threshold`
- `features_cols`
- `model`
- `ml_min_confidence`
- `ml_invert_signal`
- `pre_autocalibrate`
- `strict_autocalibration`
- `confluence_min`
- `health_block_red`
- `auto_recovery_on_red`
- `multiagent_enabled`
- `multiagent_require_ml`
- `multiagent_min_votes`
- `multiagent_min_score`
- `multiagent_auto_reweight`
- `multiagent_auto_gate`
- `production_live_mode`
- `production_require_wf`
- `production_min_wf_pf`
- `production_min_wf_folds`
- `production_require_internal_test`
- `production_min_reliability`
- `agent_w_trend`
- `agent_w_momentum`
- `agent_w_structure`
- `agent_w_session`
- `agent_w_regime`
- `agent_w_ml`
- `max_positions`
- `min_spread`
- `sl_atr_mult`
- `tp_atr_mult`
- `risk_per_trade`
- `trailing_enabled`
- `trailing_mult`
- `commission`
- `backtest_fast_mode`
- `backtest_max_bars`
- `backtest_initial_cash`

If a change touches one of these, verify whether the same logic exists in:

- training,
- backtest,
- live trading,
- saved profile config,
- export metrics.

## Actual Runtime Defaults In This Repo

The current profile system uses practical defaults that agents should preserve unless there is a strong trading reason.

- `threshold`: profile default around `0.52`, with market-specific presets
- `short_threshold`: derived from `1 - threshold` when not explicitly set
- `ml_min_confidence`: `0.03`
- `confluence_min`: `2`
- `multiagent_min_votes`: `3`
- `multiagent_min_score`: `0.60`
- `multiagent_require_ml`: `True`
- `multiagent_auto_reweight`: `True`
- `multiagent_auto_gate`: `True`
- `production_min_wf_pf`: `1.10`
- `production_min_wf_folds`: `2`
- `production_min_reliability`: `80.0`
- `max_positions`: `6`
- `min_spread`: `0.00025`
- `slippage_perc`: `0.0001`

Current default multiagent weights:

- `agent_w_trend`: `0.22`
- `agent_w_momentum`: `0.18`
- `agent_w_structure`: `0.18`
- `agent_w_session`: `0.10`
- `agent_w_regime`: `0.10`
- `agent_w_ml`: `0.22`

## Asset-Aware Guardrails

This bot does not use one universal threshold range.

- `CRYPTO`: threshold range is roughly `0.38-0.60`
- `METAL`: threshold range is roughly `0.40-0.58`
- `FOREX_JPY`: threshold range is roughly `0.38-0.58`
- `FOREX_MAJOR`: threshold range is roughly `0.38-0.56`

Default strategy suggestions also vary by detected asset/timeframe through `suggested_market_defaults()`.

When editing defaults or presets, keep the asset-specific nature intact.

## Signal Decision Contract

Before a trade is allowed, confirm as many of these as relevant:

- trend alignment is valid,
- momentum is not contradictory,
- volatility is acceptable,
- session filter permits trading,
- spread is acceptable for the instrument,
- ML confidence passes threshold,
- multiagent vote passes score and vote gates,
- risk sizing is computable,
- stop-loss and take-profit levels are defined.

If these conditions are not satisfied, prefer rejecting the trade.

In this repo, that usually means the final decision flow should stay compatible with these layers:

1. technical regime filters,
2. ML probability thresholds,
3. confluence gate,
4. multiagent score and vote gate,
5. production-live gate when enabled.

## Hard Rules

- Never introduce train/live threshold drift.
- Never break `features_cols` compatibility with inference.
- Never allow live entry without a defined SL/TP or exit logic.
- Never remove MT5 safety checks for `symbol_info`, `tick`, or retcodes.
- Never reduce clarity around whether a signal comes from ML, technicals, or multiagent voting.
- Never treat an order submission as proof of a valid position state without checking MT5 result/position context.

## MT5 Safety Rules

- Detect broker filling mode dynamically.
- Handle AutoTrading-disabled scenarios gracefully.
- Use opposite order with `position` ticket for explicit closes.
- Respect symbol-specific spread logic for forex vs crypto vs metals.
- Validate that live features are computed from the same feature pipeline assumptions as training.

## Backtest And Live Consistency Rules

Any strategy change should be checked against these invariants:

- backtest entry logic and live entry logic should remain conceptually aligned,
- adaptive thresholds must update the active profile consistently,
- sizing math should use the same risk assumptions,
- bar-based exits should not silently diverge from live management behavior,
- exported metrics should still describe the true gating logic.

Also keep these repo-specific consistency points aligned:

- adaptive thresholds must not overwrite UI/profile state in only one place,
- `short_threshold` behavior must stay coherent with long-threshold changes,
- health assessment and production readiness must match the same backtest artifacts,
- internal-test reliability gating must remain visible in the UI and respected in live mode.

## Multiagent Rules

The multiagent layer should be treated as a gated vote engine, not cosmetic scoring.

When editing it:

- keep vote thresholds explicit,
- keep score thresholds explicit,
- preserve ML-required mode if configured,
- document weight changes,
- ensure metrics and UI still reflect the actual rule set.

If `multiagent_auto_gate` is enabled, changes must not silently bypass learned walk-forward gating.

If `multiagent_auto_reweight` is enabled, keep exported metrics interpretable so the user can still understand why a vote passed.

## Adaptive Threshold Rules

This repo can activate `adaptive_threshold` and `adaptive_short_threshold` from training metrics.

When touching threshold logic:

- distinguish configured thresholds from effective thresholds,
- preserve `use_adaptive_thresholds` behavior,
- make sure `st.session_state.threshold` reflects the active long threshold,
- keep profile persistence and runtime behavior synchronized,
- do not break the fallback when no adaptive solution is found.

## Health And Production-Live Rules

The app has two different but related gates:

- model/pipeline health,
- production-live readiness.

Production-live readiness currently checks:

- recent backtest exists,
- symbol/timeframe match the active profile,
- walk-forward gate source is valid when required,
- walk-forward profit factor meets minimum,
- required fold count is met,
- internal safety self-test reliability meets minimum when required.

Do not relax these checks casually. If you change them, update:

- UI labels,
- runtime enforcement,
- internal self-tests,
- exported metrics and readiness summaries.

## Recommended Output Style For Agent Work

When proposing or implementing changes, describe them in this order:

1. what changed,
2. why it affects trading behavior,
3. whether it changes training, backtest, live trading, or all three,
4. what should be tested manually.

## MT5 Operational Checklist

Before approving MT5-related changes, verify:

- symbol lookup still succeeds,
- tick lookup still succeeds,
- spread logic still differs correctly by asset class,
- broker filling mode detection still falls back safely,
- `TRADE_RETCODE_10027` remains handled gracefully,
- explicit close-by-ticket flow still works,
- no new path can open a live trade without valid market data.

## Backtest Validation Checklist

After changing strategy or gating logic, verify at minimum:

- model trains successfully,
- top features are produced and usable,
- walk-forward rows still generate,
- adaptive threshold search still returns sane output,
- backtest metrics still include health and gate context,
- long/short trade counts are not accidentally collapsed to one side,
- confluence and multiagent gates still affect entries as intended.

## Production-Live Checklist

Before considering the profile ready for live trading in production mode, confirm:

- `production_live_mode` configuration is intentional,
- latest backtest matches current symbol and timeframe,
- walk-forward gate source is present when required,
- `WF PF >= production_min_wf_pf`,
- `folds >= production_min_wf_folds`,
- internal self-test has run if required,
- reliability score meets `production_min_reliability`,
- health status is not blocked by `health_block_red`.

## Safe Change Examples

Usually safe with verification:

- adding observability around thresholds, scores, and gates,
- improving messages, tables, and exports without changing decision math,
- refactoring duplicated config handling while preserving field names,
- tightening validation around impossible runtime states.

Higher-risk changes that require careful review:

- changing threshold formulas,
- changing multiagent scoring or vote semantics,
- changing ATR sizing or SL/TP math,
- changing production readiness requirements,
- changing how adaptive thresholds override configured thresholds,
- changing MT5 order placement behavior.

## High-Value Manual Checks

After meaningful trading logic changes, verify:

- model training still completes,
- selected features still load,
- backtest still runs,
- multiagent metrics still export,
- live loop can build fresh features,
- no obvious session-state key mismatch appears,
- profile persistence still works.

## Done Criteria

Work is only complete when:

- the updated logic is internally consistent,
- critical risk gates remain intact,
- train/backtest/live behavior is still aligned,
- and the change is understandable to the next agent reading the repo.
