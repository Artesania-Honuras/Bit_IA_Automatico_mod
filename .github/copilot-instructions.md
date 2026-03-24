# Hybrid Trading Bot - AI Agent Instructions

## Project Overview
Streamlit-based hybrid trading system integrating MetaTrader5 (MT5) live execution, LightGBM machine learning, and Backtrader backtesting for forex/crypto scalping strategies. Single-file architecture (`Bot_IA_Hibido.py`) with 1400+ lines.

## Repo-Local Skill

For trading-specific modifications, consult `skills/trading-agent/SKILL.md` first.

That skill is the repo-local operating contract for agents and summarizes:
- hybrid train/backtest/live consistency rules,
- multiagent vote gating expectations,
- threshold and feature synchronization constraints,
- adaptive-threshold and production-live gates,
- and MT5 safety boundaries.

Additional architectural reference: `docs/zipline-comparison.md`

- Use it to understand which Zipline ideas are worth adapting here.
- Do not treat it as justification for rewriting the app into a Zipline clone.

## Critical Architecture

### Three-Layer Execution Model
1. **Historical Analysis**: MT5 → Pandas → TA-Lib feature engineering
2. **ML Training**: LightGBM binary classifier (20 top features, custom threshold)
3. **Dual Execution**: 
   - Backtrader for historical validation with equity curve
   - MT5 live trading with position management GUI

### State Management Pattern
Session state (`st.session_state`) persists across Streamlit reruns:
- `connected`: MT5 connection status (auto-connects on first load)
- `df`: Historical OHLCV data with 28+ engineered features
- `model`/`features_cols`: Trained LightGBM model + selected feature names
- `threshold`: ML probability threshold (0.40-0.70, default 0.50) - **CRITICAL**: Used for both training and live execution
- `backtest_metrics`/`backtest_trades`/`backtest_equity`: Results persistence for export

## Execution Workflow (Sequential, UI-Driven)
Users must follow this **exact order** (enforced by sidebar instructions):
1. Connect to MT5 (auto-attempts on load, manual reconnect available)
2. Download historical bars (`fetch_rates()` → pandas DataFrame)
3. Calculate features (`add_features()` → 28 technical indicators)
4. Train/load ML model (`train_lightgbm()` → joblib-persisted)
5. Run backtest (`HybridStrategy` in Backtrader Cerebro)
6. Export metrics/trades to CSV (manual download + auto-save to `exports/`)
7. Start live trading loop (60s intervals, position monitoring GUI)

## Key Technical Patterns

### Feature Engineering (`add_features()`)
**28 features** from TA-Lib + custom indicators:
- Momentum: RSI(14), MACD, Stochastic(14,3,3)
- Trend: EMA(9,21), SMA(5,10,20,50,200), ADX(14)
- Volatility: ATR(14), atr_ratio, volatility_ratio (5-bar vs 20-bar), Bollinger Bands
- Time: `is_asian`/`is_london`/`is_ny` (UTC hour-based sessions)
- Regime: `trending`/`ranging` (ADX + MA cross + BB width thresholds)
- Price Action: `bullish_candle`, `body_size`, `bb_position`

### LightGBM Training (`train_lightgbm()`)
- **Dynamic parameters by timeframe**: M1/M5 vs M15/M30 vs H1/H4 (horizon, threshold, learning rate, n_estimators)
- **Two-stage training**: 
  1. Train on all 28 features → feature importance
  2. Retrain on top-20 features only → final model
- **Class imbalance handling**: `scale_pos_weight = neg/pos`
- **Target**: `future_ret_h > thr` (binary classification, horizon 3-5 bars ahead)
- **Threshold persistence**: Uses `st.session_state.threshold` from slider to ensure train/live consistency

### Backtrader Strategy (`HybridStrategy`)
**Entry conditions** (ALL must pass):
- ADX ≥ min_adx (default 18) AND volatility_ratio ≤ max_vol_ratio (3.2)
- Session filter: `is_london==1` or `is_ny==1` (if enabled)
- BB width ≥ 0.01 AND bb_position outside 0.35-0.65 (avoid chop)
- Cooldown: 2+ bars since last trade, max 12 trades/hour
- **Technical**: EMA(9) > EMA(21) for long, opposite for short
- **ML**: `model.predict_proba(X)[0,1] >= threshold` for long, `<= 1-(threshold-0.5)` for short

**Position management**:
- **Size**: Risk-based sizing: `(equity * risk_pct) / sl_distance`, clamped 0.01-100 lots
- **Exit triggers** (checked EVERY bar using high/low):
  - SL/TP: Long SL at `entry - atr*1.3`, TP at `entry + atr*3.8` (checks `low <= sl` or `high >= tp`)
  - Trailing stop: Dynamically adjusts SL by `atr*1.1` (only improves, never worsens)
  - Time-based: Closes after 48 bars (4h @ M5, 2 days @ H1)
- **Slippage**: `set_slippage_perc(0.0001)` for realistic fills
- **Commission**: Configurable (default 0.0002 = 2 pips)
- **Close-On-Candle**: `broker.set_coc(True)` closes positions at bar close price

### Live Trading Loop (`if st.session_state.live_running`)
**60-second cycle**:
1. `get_live_features()`: Fetch 400 bars → add_features() → return latest row
2. `risk_ok()`: Validate spread (2.5 pips forex, $50 BTC, $5 ETH), ADX, volatility, session
3. Check existing positions: Display P&L table with individual/mass close buttons
4. ML prediction: `model.predict_proba()` on latest row features
5. `place_order()`: MT5 order_send with dynamic filling mode detection (FOK/IOC/RETURN)
6. **Position GUI**: Real-time table showing ticket, direction, entry, current price, SL/TP, P&L with ❌ close buttons

**Critical MT5 integration**:
- Auto-detect filling mode: `symbol_info.filling_mode & 2` (IOC) or `& 1` (FOK) else RETURN
- `close_position()`: Opens opposite order with `"position": ticket` to close specific trade
- Error handling: Detects `TRADE_RETCODE_10027` (AutoTrading disabled) and shows MT5 UI instruction

## File Organization
- **Single-file**: All logic in `Bot_IA_Hibido.py` (1432 lines)
- **Persisted files**: `hybrid_model.pkl`, `hybrid_features.pkl` (joblib), `exports/*.csv`
- **No separate modules**: Strategy, datafeed, UI, ML all inline

## Common Pitfalls
1. **Threshold mismatch**: Always use `st.session_state.threshold` (slider value) in both `train_lightgbm()` and live loop to avoid train/test distribution shift
2. **SL/TP logic**: Must check high/low per bar, not just close price (line 730-751 demonstrates correct implementation)
3. **Rerun timing**: Use `st.rerun()` sparingly - only after position close/open to refresh GUI (causes 60s loop restart)
4. **Spread calculation**: Detect symbol type (BTC/ETH/forex) - crypto spread in USD, forex in pips
5. **Feature sync**: Backtrader `PandasDataWithFeatures` must match `add_features()` column names exactly (params tuple lines 408-457)
6. **Position GUI**: Each close button needs unique `key=f"close_{pos.ticket}"` to avoid widget ID collisions
7. **Multiagent drift**: If vote thresholds, score thresholds, or agent weights change, keep UI, saved profile config, metrics export, and live/backtest decision paths aligned

## Development Commands
```powershell
# Run app (requires MT5 running + logged in)
streamlit run Bot_IA_Hibido.py

# Install dependencies
pip install streamlit MetaTrader5 backtrader pandas numpy talib plotly scikit-learn lightgbm joblib
```

## Testing Strategy
- **Backtest first**: Always run backtest before live to validate strategy logic
- **Session filter**: Test with/without session filter - London session typically best for forex
- **Threshold sweep**: Try 0.45, 0.50, 0.55 - lower = more trades, higher = fewer but higher quality
- **Timeframe comparison**: M5 for scalping (3-5 pips), H1 for swing (10-20 pips)

## Code Style Conventions
- **No classes for features**: All feature engineering via DataFrame column operations
- **Streamlit containers**: Use `st.columns()` for horizontal layout, `st.status()` for progress feedback
- **MT5 error checking**: Always verify `info is not None` and `tick is not None` before order operations
- **Float conversion**: Cast all metrics to `float()` before storing in session state (avoids numpy type issues)
