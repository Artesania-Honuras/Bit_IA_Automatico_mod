# Migracion V2: estructura modular + trazabilidad completa

Este documento contiene bloques listos para integrar en tu bot actual.

## 1) Inicializacion por run (backtest/train/live)

```python
from src.core.run_logger import RunLogger, RunMeta
from src.features.used_features import get_used_features_for_run
from src.results.save_features import save_features_parquet
from src.backtest.decision_recorder import DecisionRecorder

symbol = symbol.upper()
timeframe = timeframe_str
run_type = "backtest"  # "train" | "backtest" | "live"
mode = "research_minimal"

meta = RunMeta(
    symbol=symbol,
    timeframe=timeframe,
    run_type=run_type,
    horizon=int(time_stop_bars),
    mode=mode,
    notes="Pipeline incremental con trazabilidad total",
)

run_logger = RunLogger(
    project_root=".",
    symbol=symbol,
    timeframe=timeframe,
    run_type=run_type,
    meta=meta,
)

used_cols = get_used_features_for_run(mode=mode)
# df_feat debe ser tu DataFrame despues de add_features(...).dropna()
save_features_parquet(run_logger, df_feat, used_cols)

decision_recorder = DecisionRecorder()
```

## 2) Guardado de trades y metricas al final

```python
# trades_df: DataFrame con operaciones cerradas/abiertas
# metrics_dict: dict con PF, DD, winrate, etc.
run_logger.save_csv("trades.csv", trades_df)
run_logger.save_json("metrics.json", metrics_dict)

# Guarda las decisiones por vela
# decision_recorder.save(run_logger, "decisions.parquet")

run_logger.finish("OK")
```

## 3) ModelBundle: candidato -> approved

```python
from src.ml.model_bundle import ModelBundleManager, ModelBundleMeta

mb = ModelBundleManager(project_root=".", symbol=symbol, timeframe=timeframe)

bundle_meta = ModelBundleMeta(
    symbol=symbol,
    timeframe=timeframe,
    model_type="lightgbm",
    run_id=run_logger.run_id,
    mode=mode,
    features=used_cols,
    thresholds={"long": 0.55, "short": 0.45},
    metrics=metrics_dict,
)

candidate_path = mb.save_candidate(
    model=model,
    calibrator=None,
    preprocessor=None,
    meta=bundle_meta,
)

# Cuando validacion OOS apruebe el modelo:
# mb.promote_candidate(candidate_path.name)
```

## 4) Ejemplo real para HybridStrategy.next() (Backtrader)

Bloque listo para pegar y adaptar dentro de tu clase HybridStrategy.
Usa nombres reales del proyecto: ema_9, volume, indice time.

```python
from src.backtest.decision_recorder import DecisionRow

class HybridStrategy(bt.Strategy):
    params = dict(...)

    def __init__(self):
        d = self.datas[0]
        self.ema_9 = d.ema_9
        self.ema_21 = d.ema_21
        self.adx = d.adx
        self.volatility_ratio = d.volatility_ratio
        self.volume = d.volume
        self.ml_prob_line = d.ml_prob

        # Inyectar estos objetos al crear la estrategia desde cerebro:
        # cerebro.addstrategy(HybridStrategy, run_logger=run_logger, decision_recorder=decision_recorder)
        self.run_logger = getattr(self.params, "run_logger", None)
        self.decision_recorder = getattr(self.params, "decision_recorder", None)

    def next(self):
        dt = self.datas[0].datetime.datetime(0)  # tiempo de la vela actual
        close = float(self.datas[0].close[0])
        vol = float(self.volume[0])
        ml_prob = float(self.ml_prob_line[0]) if self.ml_prob_line[0] == self.ml_prob_line[0] else None

        gates_passed = []
        gates_failed = []
        reason_codes = []
        raw_signal = "NONE"
        decision_final = "HOLD"

        # Gate 1: tendencia tecnica
        tech_long = self.ema_9[0] > self.ema_21[0]
        tech_short = self.ema_9[0] < self.ema_21[0]
        if tech_long or tech_short:
            gates_passed.append("tech_trend")
        else:
            gates_failed.append("tech_trend")
            reason_codes.append("NO_TREND")

        # Gate 2: ADX minimo
        min_adx = float(getattr(self.params, "min_adx", 18.0))
        if float(self.adx[0]) >= min_adx:
            gates_passed.append("adx")
        else:
            gates_failed.append("adx")
            reason_codes.append("ADX_LOW")

        # Gate 3: volatilidad maxima
        max_vol = float(getattr(self.params, "max_vol_ratio", 3.2))
        if float(self.volatility_ratio[0]) <= max_vol:
            gates_passed.append("volatility")
        else:
            gates_failed.append("volatility")
            reason_codes.append("VOL_HIGH")

        # Gate 4: ML
        thr_long = float(getattr(self.params, "threshold", 0.55))
        thr_short = float(getattr(self.params, "short_threshold", 0.45))
        ml_long = ml_prob is not None and ml_prob >= thr_long
        ml_short = ml_prob is not None and ml_prob <= thr_short

        if ml_long or ml_short:
            gates_passed.append("ml")
        else:
            gates_failed.append("ml")
            reason_codes.append("ML_NEUTRAL")

        # Senal cruda y decision final
        if tech_long and ml_long:
            raw_signal = "ML_LONG"
        elif tech_short and ml_short:
            raw_signal = "ML_SHORT"

        if len(gates_failed) == 0:
            if raw_signal == "ML_LONG" and not self.position:
                self.buy()
                decision_final = "BUY"
            elif raw_signal == "ML_SHORT" and not self.position:
                self.sell()
                decision_final = "SELL"
            else:
                decision_final = "HOLD"
        else:
            decision_final = "HOLD"

        position_state = "LONG" if self.position.size > 0 else "SHORT" if self.position.size < 0 else "FLAT"

        if self.decision_recorder is not None:
            self.decision_recorder.add(
                DecisionRow(
                    time=dt,
                    decision_final=decision_final,
                    raw_signal=raw_signal,
                    reason_codes=reason_codes,
                    gates_passed=gates_passed,
                    gates_failed=gates_failed,
                    position_state=position_state,
                    risk_state="OK",
                    ml_prob=ml_prob,
                    price=close,
                    volume=vol,
                    extra={
                        "ema_9": float(self.ema_9[0]),
                        "ema_21": float(self.ema_21[0]),
                        "adx": float(self.adx[0]),
                        "volatility_ratio": float(self.volatility_ratio[0]),
                    },
                )
            )

        if self.run_logger is not None and decision_final != "HOLD":
            self.run_logger.log(
                f"DECISION time={dt.isoformat()} final={decision_final} raw={raw_signal} "
                f"ml_prob={ml_prob} close={close} volume={vol} "
                f"passed={gates_passed} failed={gates_failed} reasons={reason_codes}"
            )
```

## 5) Cierre de estrategia/backtest

```python
# Al terminar cerebro.run() o cuando cierres el ciclo principal:
if decision_recorder is not None:
    decision_recorder.save(run_logger, "decisions.parquet")

run_logger.save_csv("trades.csv", trades_df)
run_logger.save_json("metrics.json", metrics_dict)
run_logger.finish("OK")
```

## 6) Regla clave de aislamiento por activo/timeframe

Usa siempre esta llave:

```python
asset_key = f"{symbol.upper()}__{timeframe_str}"
```

Y guarda estado con prefijo:

```python
st.session_state[f"{asset_key}__df_feat"] = df_feat
st.session_state[f"{asset_key}__model_bundle"] = "approved_bundle.joblib"
st.session_state[f"{asset_key}__thresholds"] = {"long": 0.55, "short": 0.45}
```
