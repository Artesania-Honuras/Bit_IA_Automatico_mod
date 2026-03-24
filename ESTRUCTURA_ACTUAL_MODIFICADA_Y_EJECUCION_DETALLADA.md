# Estructura actual modificada y ejecucion detallada

Fecha: 2026-03-15
Workspace: Bit_IA_Automatico_mod

## 1) Resumen ejecutivo

Este proyecto hoy corre principalmente desde un script monolitico (`Bot_IA_Hibido.py`) pero ya tiene una capa modular nueva en `src/` para trazabilidad, logging por corrida, registro de decisiones por vela y versionado de modelos.

En otras palabras:
- Runtime principal actual: monolito Streamlit + MT5 + Backtrader + LightGBM.
- Migracion en progreso: estructura modular por activo/timeframe en `assets/` + utilidades en `src/`.
- Estado operativo: ejecutable, dependencias instaladas y con conectividad MT5 verificada en esta sesion.

## 2) Estructura de carpetas actual (detallada)

```text
Bit_IA_Automatico_mod/
|-- .env.example
|-- .github/
|   `-- copilot-instructions.md
|-- .venv/                               # entorno virtual local
|-- assets/
|   `-- BTCUSD/
|       `-- M5/
|           `-- config.yaml              # config base por activo/timeframe
|-- src/
|   |-- __init__.py
|   |-- main.py                          # entrypoint scaffold para migracion
|   |-- orchestrator.py                  # orchestrator placeholder
|   |
|   |-- backtest/
|   |   |-- __init__.py
|   |   `-- decision_recorder.py         # DecisionRow + DecisionRecorder
|   |
|   |-- config/                          # scaffold
|   |-- data/                            # scaffold
|   |
|   |-- core/
|   |   |-- __init__.py
|   |   |-- df_utils.py                  # ensure_time_column(...)
|   |   `-- run_logger.py                # RunMeta + RunLogger
|   |
|   |-- features/
|   |   |-- __init__.py
|   |   `-- used_features.py             # lista oficial de features usadas
|   |
|   |-- labeling/                        # scaffold
|   |-- live/                            # scaffold
|   |
|   |-- ml/
|   |   |-- __init__.py
|   |   `-- model_bundle.py              # candidate/approved model bundles
|   |
|   |-- results/
|   |   |-- __init__.py
|   |   `-- save_features.py             # persistencia de features por run
|   |
|   |-- strategy/                        # scaffold
|   `-- validation/                      # scaffold
|-- ui/
|   `-- streamlit_app.py                 # wrapper que lanza Bot_IA_Hibido.py
|-- exports/                             # salida historica masiva de CSVs
|-- __pycache__/
|
|-- Bot_IA_Hibido.py                     # app principal actual
|-- Bot_IA_Hibrido_1-1-2025_BACKUP_20260103_115117.py
|-- reporte_operaciones_addon.py
|-- requirements.txt
|-- hybrid_model.pkl
|-- hybrid_features.pkl
|-- CAMBIOS_REALIZADOS.md
|-- ESTRUCTURA_MIGRACION_V2.md
|-- ESTRUCTURA_Y_EJECUCION_APP.md
`-- ESTRUCTURA_ACTUAL_MODIFICADA_Y_EJECUCION_DETALLADA.md
```

## 3) Que hace cada modulo nuevo (src)

### 3.1 `src/core/run_logger.py`
Objetivo: trazabilidad fuerte por corrida (train/backtest/live).

Implementa:
- `RunMeta`: metadatos estructurados de corrida (`symbol`, `timeframe`, `run_type`, `mode`, etc.).
- `RunLogger`: crea un `run_id` unico y una carpeta por corrida en:
  - `assets/<SYMBOL>/<TIMEFRAME>/runs/<run_id>/`

Artefactos que guarda:
- `meta.json` (metadata completa + host info)
- `logs.txt` (eventos secuenciales)
- `status.json` (estado final y duracion)
- archivos adicionales via helper:
  - `save_json(...)`
  - `save_csv(...)`
  - `save_parquet(...)` (con fallback a CSV si falla parquet)
  - `save_text(...)`

### 3.2 `src/backtest/decision_recorder.py`
Objetivo: eliminar comportamiento de caja negra guardando decision por vela.

Implementa:
- `DecisionRow`: estructura de una decision individual.
- `DecisionRecorder`: acumulador de decisiones con:
  - normalizacion de `time` a ISO UTC
  - serializacion de listas de gates y razones
  - export via `save(...)` a parquet/csv usando `RunLogger`

Campos clave de decision:
- `decision_final`, `raw_signal`
- `reason_codes`
- `gates_passed`, `gates_failed`
- `position_state`, `risk_state`
- `ml_prob`, `price`, `volume`
- `extra` (contexto tecnico adicional)

### 3.3 `src/ml/model_bundle.py`
Objetivo: gobernanza de modelos con flujo candidate -> approved.

Implementa:
- `ModelBundleMeta`: metadata del bundle (features, thresholds, metrics, etc.).
- `ModelBundleManager`: almacenamiento versionado bajo:
  - `assets/<SYMBOL>/<TIMEFRAME>/models/candidates/`
  - `assets/<SYMBOL>/<TIMEFRAME>/models/approved/`

Funciones principales:
- `save_candidate(...)`: guarda bundle `.joblib` + sidecar `.json` con hash sha256.
- `promote_candidate(...)`: promueve a `approved_bundle.joblib`.
- `load_candidate(...)`, `load_approved(...)`
- `active_approved_path(...)` con puntero `ACTIVE_MODEL.json`.

### 3.4 `src/results/save_features.py`
Objetivo: persistir exactamente las features usadas en una corrida.

Funcion principal:
- `save_features_parquet(run_logger, df_feat, used_feature_cols, filename="features.parquet")`

Comportamiento:
- asegura columna temporal con `ensure_time_column(...)`
- guarda OHLCV + subconjunto real de features usadas
- loggea faltantes si alguna feature solicitada no existe en `df_feat`

### 3.5 `src/core/df_utils.py`
- `ensure_time_column(df, time_col="time")`
- Garantiza columna `time` en UTC para exportes y joins estables.

### 3.6 `src/features/used_features.py`
- `get_used_features_for_run(mode="research_minimal")`
- Devuelve lista oficial de features operativas para un run.

## 4) Estado real de la app principal

### 4.1 Archivo de ejecucion principal
- `Bot_IA_Hibido.py`

### 4.2 Wrapper alternativo
- `ui/streamlit_app.py`
- Ejecuta internamente `Bot_IA_Hibido.py` via `runpy`.

### 4.3 Runtime funcional actual
- UI: Streamlit
- Data y trading: MetaTrader5
- Backtest: Backtrader
- Modelo: LightGBM
- Features: pandas + TA-Lib + calculos propios

## 5) Flujo funcional de alto nivel

1. Inicializacion de Streamlit y `st.session_state`.
2. Conexion a MT5 y validacion de cuenta/terminal.
3. Descarga de historicos (OHLCV).
4. Feature engineering.
5. Entrenamiento/carga de modelo.
6. Backtest con estrategia hibrida.
7. Registro y export de metricas/trades/diagnosticos.
8. Ejecucion live (si habilitada) con gestion de riesgo y ordenes MT5.

En el estado actual de migracion, parte de la trazabilidad modular ya esta integrada en el flujo de backtest del monolito.

## 6) Activos y configuracion por activo/timeframe

Ejemplo activo actualmente sembrado:
- `assets/BTCUSD/M5/config.yaml`

Contenido funcional actual de esa config:
- `data`: historia, spread mode
- `labeling`: horizons y target
- `ml`: modelo, calibracion, thresholds
- `strategy`: modo, gates, riesgo, SL/TP ATR, time stop
- `backtest`: costos simulados
- `validation`: criterios minimos

## 7) Dependencias y entorno

Dependencias en `requirements.txt`:
- streamlit
- MetaTrader5
- backtrader
- pandas
- numpy
- TA-Lib
- plotly
- scikit-learn
- lightgbm
- joblib
- optuna

Entorno recomendado:
- usar siempre `.venv` del proyecto
- mantener MT5 abierto y logueado antes de operar live

## 8) Como ejecutar la app (paso a paso)

### 8.1 Activar entorno virtual

```powershell
.\.venv\Scripts\Activate.ps1
```

### 8.2 Instalar/actualizar dependencias

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 8.3 Smoke test de imports

```powershell
.\.venv\Scripts\python.exe -c "import streamlit, MetaTrader5, backtrader, pandas, numpy, talib, plotly, sklearn, lightgbm, joblib, optuna; print('imports_ok')"
```

### 8.4 Verificar conectividad MT5 antes de lanzar UI

```powershell
.\.venv\Scripts\python.exe -c "import MetaTrader5 as mt5; ok=mt5.initialize(); print('mt5_initialize=', ok); print('mt5_last_error=', mt5.last_error()); acc=mt5.account_info(); print('mt5_account=', acc.login if acc else None); term=mt5.terminal_info(); print('mt5_terminal_connected=', getattr(term,'connected',None) if term else None); mt5.shutdown()"
```

Resultado esperado:
- `mt5_initialize= True`
- `mt5_terminal_connected= True`
- `mt5_account` con numero de cuenta

### 8.5 Ejecutar Streamlit (puerto estandar)

```powershell
.\.venv\Scripts\python.exe -m streamlit run Bot_IA_Hibido.py --server.port 8501 --server.headless true
```

Abrir en navegador:
- `http://localhost:8501`

### 8.6 Si 8501 esta ocupado, usar 8502

```powershell
.\.venv\Scripts\python.exe -m streamlit run Bot_IA_Hibido.py --server.port 8502 --server.headless true
```

Abrir:
- `http://localhost:8502`

## 9) Comandos de diagnostico operativo

### 9.1 Ver que puerto esta en escucha

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen
Get-NetTCPConnection -LocalPort 8502 -State Listen
```

### 9.2 Ver que proceso ocupa un puerto

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen | Select-Object -First 1 OwningProcess
Get-Process -Id <PID>
```

### 9.3 Cerrar proceso que bloquea un puerto

```powershell
Stop-Process -Id <PID> -Force
```

## 10) Salidas y artefactos de ejecucion

### 10.1 Artefactos historicos/globales
- `exports/metrics_*.csv`
- `exports/trades_*.csv`
- `exports/internal_test_*.csv`
- y otros CSVs acumulados

### 10.2 Artefactos por corrida (nuevo esquema)
Bajo `assets/<SYMBOL>/<TIMEFRAME>/runs/<run_id>/`:
- `meta.json`
- `logs.txt`
- `status.json`
- `features.parquet` (o fallback csv)
- `decisions.parquet` (o fallback csv)
- `trades.csv`
- `metrics.json`
- otros adjuntos de corrida

### 10.3 Artefactos de modelos (nuevo esquema)
Bajo `assets/<SYMBOL>/<TIMEFRAME>/models/`:
- `candidates/*.joblib`
- `candidates/*.json` (sha256 + meta)
- `approved/approved_bundle.joblib`
- `approved/ACTIVE_MODEL.json`

## 11) Notas de migracion y estado

- La app productiva sigue siendo `Bot_IA_Hibido.py`.
- `src/main.py` y `src/orchestrator.py` estan como base de migracion incremental.
- Ya existe infraestructura modular lista para ampliar:
  - logging por corrida
  - trazabilidad por vela
  - versionado/promocion de modelos
- Esto permite pasar de una arquitectura monolitica a una arquitectura auditable por etapas sin romper el flujo actual.

## 12) Checklist rapido para correr sin errores

1. MT5 abierto y logueado.
2. `.venv` activo.
3. `pip install -r requirements.txt` ejecutado en `.venv`.
4. `imports_ok` en smoke test.
5. `mt5_initialize=True` y terminal conectado.
6. Puerto Streamlit libre (8501 o 8502).
7. Streamlit levantado y accesible por navegador.

---

Si necesitas, este archivo puede convertirse en la fuente oficial de operacion (Runbook) y ampliarse con seccion de SOP para live trading, recovery y monitoreo.
