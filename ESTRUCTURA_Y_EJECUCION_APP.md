# Estructura y ejecucion de la app

Fecha de generacion: 2026-03-15
Workspace: Bit_IA_Automatico

## 1) Estructura principal del proyecto

Archivos raiz:
- Bot_IA_Hibido.py
- Bot_IA_Hibrido_1-1-2025_BACKUP_20260103_115117.py
- reporte_operaciones_addon.py
- requirements.txt
- hybrid_model.pkl
- hybrid_features.pkl
- CAMBIOS_REALIZADOS.md
- nul

Directorios raiz relevantes:
- .github/ (files=1, dirs=0)
  - copilot-instructions.md
- exports/ (files=2802, dirs=0)
  - Ejemplos: internal_test_*.csv, metrics_*.csv, trades_*.csv
- .git/ (files=162, dirs=116)

Nota:
- El entorno virtual .venv/ y __pycache__/ existen pero no forman parte de la logica funcional de negocio.

## 2) Dependencias de la app

Definidas en requirements.txt:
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

## 3) Como se ejecuta la app (runtime)

Comando de arranque recomendado:

```powershell
.\.venv\Scripts\python.exe -m streamlit run Bot_IA_Hibido.py --server.port 8501 --server.headless true
```

Estado observado durante esta sesion:
- Puerto en escucha: 8501
- Proceso: python (PID 20540)
- Ejecutable del proceso: C:\Users\DELL\AppData\Local\Programs\Python\Python313\python.exe
- Health check HTTP: 200 en http://localhost:8501

## 4) Flujo interno de ejecucion (en el script principal)

### 4.1 Inicializacion UI y estado
- Configuracion Streamlit y titulo
- Inicializacion de session_state
- Conexion/reconexion a MT5

### 4.2 Pipeline de datos y ML
- Descarga historica de velas (MT5 -> DataFrame)
- Feature engineering tecnico
- Entrenamiento ML (LightGBM)
- Optimizacion y pruebas rapidas de parametros

### 4.3 Backtest y reportes
- Backtest con reglas hibridas
- Tablas/metricas en UI
- Exportacion CSV de metricas y operaciones a exports/

### 4.4 Ejecucion en vivo
- Loop de trading live con validaciones de riesgo
- Generacion de features en tiempo real
- Prediccion ML y envio de ordenes
- Gestion/cierre de posiciones abiertas

## 5) Mapeo de bloques clave en codigo

Archivo: Bot_IA_Hibido.py

- Inicio UI:
  - st.set_page_config (linea ~29)
  - st.title (linea ~30)
- Data y features:
  - fetch_rates (linea ~1293)
  - add_features (linea ~1325)
- ML:
  - train_lightgbm (linea ~1720)
- Barridos:
  - run_quick_parameter_health_scan (linea ~2021)
  - run_quick_parameter_sweep (linea ~2800)
- Secciones UI relevantes:
  - Pipeline automatico (linea ~2195)
  - Pruebas rapidas (linea ~3527)
  - Salud del modelo (linea ~4672)
  - Trading en vivo (linea ~5567)
  - Loop live (linea ~5950)
- Live ops:
  - get_live_features (linea ~5623)
  - place_order (linea ~5644)

## 6) Artefactos que produce la app

- Modelo y features serializados:
  - hybrid_model.pkl
  - hybrid_features.pkl
- Exportaciones de ejecucion/backtest/live:
  - exports/metrics_*.csv
  - exports/trades_*.csv
  - exports/internal_test_*.csv

## 7) Comandos utiles de operacion

Verificar puerto Streamlit:

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen
```

Probar endpoint:

```powershell
(Invoke-WebRequest -Uri http://localhost:8501 -UseBasicParsing).StatusCode
```

Detener proceso por PID:

```powershell
Stop-Process -Id 20540 -Force
```
