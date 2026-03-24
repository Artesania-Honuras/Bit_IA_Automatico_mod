# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Start Here

- Read `AGENTS.md` first for repo-level agent rules and trading-change guardrails.
- Then read `.github/copilot-instructions.md` and `skills/trading-agent/SKILL.md` when touching trading logic.

## Resumen del Proyecto

Sistema de trading híbrido basado en Streamlit para scalping en forex/crypto. Integra ejecución en vivo con MetaTrader5 (MT5), machine learning con LightGBM y backtesting con Backtrader.

**Punto de entrada principal:** `Bot_IA_Hibido.py` (aplicación Streamlit de archivo único, ~6000+ líneas)

**Estructura modular:** Directorio `src/` con utilidades refactorizadas (en desarrollo):
- `src/core/df_utils.py` - Utilidades para DataFrames
- `src/core/run_logger.py` - Registro de ejecuciones de experimentos
- `src/ml/model_bundle.py` - Versionado y almacenamiento de modelos
- `src/features/used_features.py` - Definición de lista de features
- `src/backtest/decision_recorder.py` - Registro de decisiones en backtest
- `src/results/save_features.py` - Persistencia de features

## Comandos

```powershell
# Ejecutar la app (requiere MT5 abierto y logueado)
streamlit run Bot_IA_Hibido.py

# Alternativa con venv explícito
.\.venv\Scripts\python.exe -m streamlit run Bot_IA_Hibido.py --server.port 8501 --server.headless true

# Instalar dependencias
pip install -r requirements.txt
```

## Arquitectura

### Modelo de Ejecución en Tres Capas
1. **Análisis Histórico**: MT5 → Pandas → Ingeniería de features con TA-Lib (28+ indicadores)
2. **Entrenamiento ML**: Clasificador binario LightGBM con parámetros dinámicos por timeframe
3. **Ejecución Dual**: Backtesting con Backtrader + Trading en vivo con MT5

## Aprendizajes de Zipline

Referencia interna: `docs/zipline-comparison.md`

- Zipline confirma el valor de separar estrategia, ejecución, slippage, métricas y reporting.
- Este repo debe seguir siendo un sistema híbrido MT5 + Streamlit, no una copia de Zipline.
- La mejora correcta es una refactorización inspirada en Zipline:
  - motor de decisión reusable,
  - plan de ejecución reusable,
  - reporting modular,
  - backtest/live alineados bajo el mismo contrato de decisión.

### Gestión del Estado de Sesión
El estado de sesión de Streamlit persiste entre reruns:
- `connected`: Estado de conexión a MT5
- `df`: Datos históricos OHLCV con features calculados
- `model`/`features_cols`: Modelo LightGBM entrenado + nombres de features seleccionados
- `threshold`: Umbral de probabilidad ML (0.40-0.70) - **CRÍTICO**: Debe ser consistente para entrenamiento/live
- `backtest_metrics`/`backtest_trades`/`backtest_equity`: Resultados para exportar

### Funciones Principales (Archivo Principal)
- `fetch_rates()` - Descargar barras históricas de MT5
- `add_features()` - Calcular 28+ indicadores técnicos (RSI, MACD, EMA, ATR, ADX, sesiones, etc.)
- `train_lightgbm()` - Entrenamiento en dos etapas: todos los features → top-20 features
- `HybridStrategy` - Estrategia Backtrader con lógica de entrada/salida
- `get_live_features()` - Cálculo de features en tiempo real para trading en vivo
- `place_order()` - Ejecución de órdenes MT5 con detección de filling mode

### Ingeniería de Features
28+ features de TA-Lib + indicadores personalizados:
- Momentum: RSI(14), MACD, Stochastic(14,3,3)
- Tendencia: EMA(9,21), SMA(5,10,20,50,200), ADX(14)
- Volatilidad: ATR(14), atr_ratio, volatility_ratio, Bollinger Bands
- Sesiones temporales: `is_asian`/`is_london`/`is_ny` (basado en hora UTC)
- Régimen: detección de `trending`/`ranging`
- Acción del precio: `bullish_candle`, `body_size`, `bb_position`

### Tipos de Activos
- `CRYPTO`: BTC, ETH - umbrales más bajos (0.38+), lógica SL/TP diferente
- `METAL`: XAU, XAG - umbrales medios (0.40+)
- `FOREX_JPY`: Pares con JPY - valores de pip ajustados
- `FOREX_MAJOR`: EURUSD, GBPUSD, etc. - configuración estándar forex

## Patrones Críticos

### Consistencia del Threshold
Siempre usar `st.session_state.threshold` tanto en entrenamiento como en trading en vivo para evitar desviación train/test.

### Integración con MT5
- Auto-detectar filling mode: IOC vs FOK vs RETURN según el broker
- `close_position()`: Abre orden opuesta con `"position": ticket`
- Manejar `TRADE_RETCODE_10027` (AutoTrading deshabilitado) gracefully

### Gestión de Posiciones
- Sizing basado en riesgo: `(equity * risk_pct) / sl_distance`
- SL en `entry - atr*1.3`, TP en `entry + atr*3.8`
- Trailing stop: Ajusta dinámicamente el SL por `atr*1.1`
- Salida por tiempo: Cierra después de 48 barras

## Archivos de Salida
- `hybrid_model.pkl` / `hybrid_features.pkl` - Artefactos de modelo persistidos
- `exports/*.csv` - Métricas de backtest, operaciones, resultados de tests internos
- `assets/{symbol}/{timeframe}/models/` - Almacenamiento versionado de modelos (candidates/approved)

## Dependencias
Core: streamlit, MetaTrader5, backtrader, pandas, numpy, TA-Lib, plotly, scikit-learn, lightgbm, joblib, optuna
