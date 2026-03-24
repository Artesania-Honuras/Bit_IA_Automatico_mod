# revisar: comentario inicial (evita NameError)
# Ejecuta: streamlit run app.py
# Dependencias:
# pip install streamlit MetaTrader5 backtrader pandas numpy talib plotly scikit-learn lightgbm joblib

import streamlit as st
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import talib
import backtrader as bt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    brier_score_loss,
)
from sklearn.calibration import CalibratedClassifierCV
import optuna
from datetime import datetime, timezone
from pathlib import Path
import time
import json
import threading
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.run_logger import RunLogger, RunMeta
from src.features.used_features import get_used_features_for_run
from src.results.save_features import save_features_parquet
from src.backtest.decision_recorder import DecisionRecorder, DecisionRow
from src.live.decision_insights import (
    build_decision_trace,
    build_multiagent_health_table,
    build_threshold_state,
    summarize_blocked_gate,
    summarize_gate_counts,
)
from src.strategy.execution_plan import (
    build_bracket_levels,
    calculate_backtest_position_size,
    calculate_live_order_lot,
)
from src.strategy.hybrid_decision import evaluate_hybrid_decision

# =========================
# Configuración de Streamlit
# =========================
st.set_page_config(page_title="Trading híbrido MT5 + ML + Backtest", layout="wide")
st.title("Trading híbrido: MT5 + ML + Backtest + Sesiones mercado")

# -------------------------
# Estado de la sesión
# -------------------------
defaults = {
    "connected": False,
    "df": None,
    "model": None,
    "features_cols": None,
    "threshold": 0.55,  # default
    "live_running": False,
    "backtest_metrics": None,
    "backtest_trades": None,
    "backtest_decisions": None,
    "backtest_equity": None,
    "timeframe_str": "M5",
    "auto_connect_attempted": False,
    "live_trades_history": [],
    "asset_configs": {},
    "import_history": [],
    "ml_train_metrics": None,
    "ml_walkforward": None,
    "optuna_last_result": None,
    "quick_sweep_result": None,
    "auto_pipeline_last_result": None,
    "last_applied_scenario": None,
    "last_precalibration": None,
    "internal_test_last_result": None,
    "current_threshold_state": None,
    "last_live_decision_trace": None,
    "live_decision_history": [],
    "force_backtest_once": False,
    "symbol": "EURUSD",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def append_live_decision_trace(trace, max_rows=250):
    history = list(st.session_state.get("live_decision_history", []))
    history.append(dict(trace))
    if len(history) > int(max_rows):
        history = history[-int(max_rows) :]
    st.session_state.live_decision_history = history
    st.session_state.last_live_decision_trace = dict(trace)


# -------------------------
# Conexión automática a MT5
# -------------------------
if not st.session_state.auto_connect_attempted:
    if mt5.initialize():
        account_info = mt5.account_info()
        if account_info:
            st.session_state.connected = True
            st.session_state.account_login = account_info.login
            st.session_state.account_server = account_info.server
            st.session_state.account_balance = account_info.balance
    st.session_state.auto_connect_attempted = True

# -------------------------
# Sidebar: índice, conexión y parámetros
# -------------------------
with st.sidebar:
    st.markdown("## 📌 Índice de ejecución")
    st.markdown("1️⃣ Conectar a MT5")
    st.markdown("2️⃣ Descargar datos históricos")
    st.markdown("3️⃣ Calcular features avanzados")
    st.markdown("4️⃣ Entrenar o cargar modelo ML")
    st.markdown("5️⃣ Ejecutar backtest híbrido")
    st.markdown("6️⃣ Exportar métricas y operaciones")
    st.markdown("7️⃣ Iniciar ejecución en vivo")

    st.header("🔌 Conexión MT5")
    if st.session_state.connected:
        st.success("✅ CONECTADO A MT5")
        st.info(f"👤 Cuenta: {st.session_state.get('account_login', '-')}")
        st.info(f"🏦 Servidor: {st.session_state.get('account_server', '-')}")
        st.info(f"💰 Balance: ${st.session_state.get('account_balance', 0):,.2f}")
        if st.button("🔄 Reconectar"):
            mt5.shutdown()
            st.session_state.auto_connect_attempted = False
            st.rerun()
    else:
        st.error("❌ MT5 NO CONECTADO")
        st.warning("⚠️ Asegúrate de que MT5 esté abierto y logueado")
        if st.button("🔌 CONECTAR A MT5", type="primary", use_container_width=True):
            mt5.shutdown()
            if mt5.initialize():
                account_info = mt5.account_info()
                if account_info:
                    st.session_state.connected = True
                    st.session_state.account_login = account_info.login
                    st.session_state.account_server = account_info.server
                    st.session_state.account_balance = account_info.balance
                    st.success("✅ Conectado exitosamente!")
                    st.rerun()
                else:
                    st.error("❌ MT5 está abierto pero no hay cuenta logueada")
            else:
                st.error("❌ No se pudo inicializar MT5. Verifica que esté abierto.")

    st.header("Datos y símbolo")
    symbol = st.text_input("Símbolo", value=st.session_state.get("symbol", "EURUSD"))
    symbol = symbol.strip()
    st.session_state.symbol = symbol
    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
    }
    tf_options = list(tf_map.keys())
    tf_default = st.session_state.get("timeframe_str", "M5")
    tf_index = tf_options.index(tf_default) if tf_default in tf_options else 1
    timeframe_str = st.selectbox("Timeframe", tf_options, index=tf_index)
    st.session_state.timeframe_str = timeframe_str
    profile_symbol = symbol.upper() if symbol else "UNKNOWN"
    profile_key = f"{profile_symbol}__{timeframe_str}"
    asset_configs = st.session_state.asset_configs
    profile_cfg = asset_configs.get(profile_key, {})

    def is_crypto_symbol(symbol_name):
        s = str(symbol_name).upper()
        return ("BTC" in s) or ("ETH" in s) or ("XBT" in s)

    def is_xau_symbol(symbol_name):
        s = str(symbol_name).upper()
        return ("XAU" in s) or ("XAG" in s)

    def get_asset_type(symbol_name):
        s = str(symbol_name).upper()
        if ("BTC" in s) or ("ETH" in s) or ("XBT" in s):
            return "CRYPTO"
        elif ("XAU" in s) or ("XAG" in s):
            return "METAL"
        elif "JPY" in s:
            return "FOREX_JPY"
        else:
            return "FOREX_MAJOR"

    def get_min_threshold(asset_type):
        thresholds = {
            "CRYPTO": 0.38,
            "METAL": 0.40,
            "FOREX_JPY": 0.38,
            "FOREX_MAJOR": 0.38,
        }
        return thresholds.get(asset_type, 0.38)

    def validate_threshold(threshold, symbol):
        asset_type = get_asset_type(symbol)
        min_thr = get_min_threshold(asset_type)
        if threshold < min_thr:
            return (
                False,
                f"Threshold muy bajo para {asset_type}. Mínimo recomendado: {min_thr}",
            )
        return True, "OK"

    def target_setup_for_symbol(symbol_name, tf_name):
        tf = str(tf_name).upper()
        if is_crypto_symbol(symbol_name):
            if tf == "M5":
                return 10, 0.0015, 0.015, 600, 900
            if tf == "M15":
                return 6, 0.0020, 0.02, 500, 700
            if tf == "M30":
                return 5, 0.0025, 0.02, 500, 700
            return 4, 0.0030, 0.02, 500, 700

        # XAU/XAG (Oro/Plata) - requiere horizontes más largos y umbrales diferentes
        if is_xau_symbol(symbol_name):
            if tf == "M5":
                return 15, 0.0020, 0.02, 500, 700
            if tf == "M15":
                return 10, 0.0025, 0.025, 400, 600
            if tf == "M30":
                return 8, 0.0030, 0.03, 350, 500
            return 6, 0.0035, 0.035, 300, 450

        if tf in ["M1", "M5"]:
            return 3, 0.0005, 0.015, 600, 900
        if tf in ["M15", "M30"]:
            return 5, 0.0008, 0.02, 500, 700
        return 5, 0.0010, 0.02, 500, 700

    def suggested_market_defaults(symbol_name, tf_name):
        is_crypto = is_crypto_symbol(symbol_name)
        is_xau = is_xau_symbol(symbol_name)
        is_jpy = "JPY" in symbol_name

        if is_crypto:
            if tf_name in ["M5", "M15"]:
                return (
                    {
                        "adx": 14,
                        "vol": 5.0,
                        "sl": 1.4,
                        "tp": 3.0,
                        "risk": 0.35,
                        "thr": 0.52,
                    },
                    "Criptomoneda Scalping",
                )
            return (
                {
                    "adx": 16,
                    "vol": 5.5,
                    "sl": 1.8,
                    "tp": 3.6,
                    "risk": 0.30,
                    "thr": 0.50,
                },
                "Criptomoneda Swing",
            )

        # XAU/XAG (Oro/Plata) - parámetros específicos para metales
        if is_xau:
            if tf_name in ["M5", "M15"]:
                return (
                    {
                        "adx": 22,
                        "vol": 4.0,
                        "sl": 1.5,
                        "tp": 3.0,
                        "risk": 0.30,
                        "thr": 0.54,
                        "commission": 0.0002,
                    },
                    "Oro (XAUUSD) Scalping",
                )
            return (
                {
                    "adx": 24,
                    "vol": 4.5,
                    "sl": 2.0,
                    "tp": 4.0,
                    "risk": 0.25,
                    "thr": 0.52,
                    "commission": 0.0002,
                },
                "Oro (XAUUSD) Swing",
            )

        if is_jpy:
            if tf_name in ["M5", "M15"]:
                return (
                    {
                        "adx": 20,
                        "vol": 3.0,
                        "sl": 1.2,
                        "tp": 2.2,
                        "risk": 0.70,
                        "thr": 0.52,
                    },
                    "Forex JPY Scalping",
                )
            return (
                {
                    "adx": 22,
                    "vol": 3.2,
                    "sl": 2.0,
                    "tp": 4.0,
                    "risk": 0.60,
                    "thr": 0.50,
                },
                "Forex JPY Swing",
            )

        if tf_name in ["M5", "M15"]:
            return (
                {
                    "adx": 20,
                    "vol": 3.2,
                    "sl": 1.3,
                    "tp": 2.5,
                    "risk": 0.70,
                    "thr": 0.52,
                },
                "Forex Mayor Scalping",
            )

        return (
            {
                "adx": 22,
                "vol": 3.2,
                "sl": 2.0,
                "tp": 4.5,
                "risk": 0.60,
                "thr": 0.50,
            },
            "Forex Mayor Swing",
        )

    st.caption(f"Perfil activo: {profile_key}")

    def apply_profile_config(config, sync_widget_state=True):
        st.session_state.asset_configs[profile_key] = config

        if sync_widget_state:
            st.session_state[f"n_bars_{profile_key}"] = config["n_bars"]
            st.session_state[f"session_filter_enabled_{profile_key}"] = config[
                "session_filter_enabled"
            ]
            st.session_state[f"active_session_{profile_key}"] = config["active_session"]
            st.session_state[f"auto_params_{profile_key}"] = config["auto_params"]
            st.session_state[f"min_adx_{profile_key}"] = config["min_adx"]
            st.session_state[f"max_vol_ratio_{profile_key}"] = config["max_vol_ratio"]
            st.session_state[f"bb_width_min_{profile_key}"] = config["bb_width_min"]
            st.session_state[f"sl_atr_mult_{profile_key}"] = config["sl_atr_mult"]
            st.session_state[f"tp_atr_mult_{profile_key}"] = config["tp_atr_mult"]
            st.session_state[f"risk_per_trade_{profile_key}"] = config["risk_per_trade"]
            st.session_state[f"trailing_enabled_{profile_key}"] = config[
                "trailing_enabled"
            ]
            st.session_state[f"trailing_mult_{profile_key}"] = config["trailing_mult"]
            st.session_state[f"commission_{profile_key}"] = config["commission"]
            st.session_state[f"threshold_{profile_key}"] = config["threshold"]
            st.session_state[f"short_threshold_{profile_key}"] = config[
                "short_threshold"
            ]
            st.session_state[f"ml_min_conf_{profile_key}"] = config["ml_min_confidence"]
            st.session_state[f"ml_invert_signal_{profile_key}"] = config[
                "ml_invert_signal"
            ]
            st.session_state[f"pre_autocalibrate_{profile_key}"] = config[
                "pre_autocalibrate"
            ]
            st.session_state[f"strict_autocalibration_{profile_key}"] = config[
                "strict_autocalibration"
            ]
            st.session_state[f"confluence_min_{profile_key}"] = config["confluence_min"]
            st.session_state[f"health_block_red_{profile_key}"] = config[
                "health_block_red"
            ]
            st.session_state[f"auto_recovery_on_red_{profile_key}"] = config[
                "auto_recovery_on_red"
            ]
            st.session_state[f"multiagent_enabled_{profile_key}"] = config[
                "multiagent_enabled"
            ]
            st.session_state[f"multiagent_require_ml_{profile_key}"] = config[
                "multiagent_require_ml"
            ]
            st.session_state[f"multiagent_min_votes_{profile_key}"] = config[
                "multiagent_min_votes"
            ]
            st.session_state[f"multiagent_min_score_{profile_key}"] = config[
                "multiagent_min_score"
            ]
            st.session_state[f"multiagent_auto_reweight_{profile_key}"] = config[
                "multiagent_auto_reweight"
            ]
            st.session_state[f"multiagent_auto_gate_{profile_key}"] = config[
                "multiagent_auto_gate"
            ]
            st.session_state[f"production_live_mode_{profile_key}"] = config[
                "production_live_mode"
            ]
            st.session_state[f"production_require_wf_{profile_key}"] = config[
                "production_require_wf"
            ]
            st.session_state[f"production_min_wf_pf_{profile_key}"] = config[
                "production_min_wf_pf"
            ]
            st.session_state[f"production_min_wf_folds_{profile_key}"] = config[
                "production_min_wf_folds"
            ]
            st.session_state[f"production_require_internal_test_{profile_key}"] = (
                config["production_require_internal_test"]
            )
            st.session_state[f"production_min_reliability_{profile_key}"] = config[
                "production_min_reliability"
            ]
            st.session_state[f"max_positions_{profile_key}"] = config["max_positions"]
            st.session_state[f"min_spread_{profile_key}"] = config["min_spread"]
            st.session_state[f"coc_enabled_{profile_key}"] = config["coc_enabled"]
            st.session_state[f"slippage_perc_{profile_key}"] = config["slippage_perc"]
            st.session_state[f"backtest_fast_{profile_key}"] = config[
                "backtest_fast_mode"
            ]
            st.session_state[f"backtest_bars_{profile_key}"] = config[
                "backtest_max_bars"
            ]
            st.session_state[f"backtest_use_fixed_cash_{profile_key}"] = config[
                "backtest_use_fixed_cash"
            ]
            st.session_state[f"backtest_initial_cash_{profile_key}"] = config[
                "backtest_initial_cash"
            ]
            st.session_state[f"auto_save_local_{profile_key}"] = config[
                "auto_save_local"
            ]
        st.session_state.threshold = config["threshold"]

    def current_profile_config():
        # Usar suggested_market_defaults como fallback para valores apropiados por tipo de activo
        _defaults, _ = suggested_market_defaults(profile_symbol, timeframe_str)
        default_session_filter_enabled = not is_crypto_symbol(profile_symbol)

        # Obtener commission por defecto según tipo de activo
        if is_xau_symbol(profile_symbol):
            default_commission = 0.0002
        elif is_crypto_symbol(profile_symbol):
            default_commission = 0.001
        else:
            default_commission = 0.00002

        return {
            "symbol": symbol,
            "timeframe": timeframe_str,
            "n_bars": int(profile_cfg.get("n_bars", 80000)),
            "session_filter_enabled": bool(
                profile_cfg.get(
                    "session_filter_enabled", default_session_filter_enabled
                )
            ),
            "active_session": profile_cfg.get("active_session", "London"),
            "auto_params": bool(profile_cfg.get("auto_params", True)),
            "min_adx": int(profile_cfg.get("min_adx", _defaults.get("adx", 18))),
            "max_vol_ratio": float(
                profile_cfg.get("max_vol_ratio", _defaults.get("vol", 3.2))
            ),
            "bb_width_min": float(profile_cfg.get("bb_width_min", 0.0015)),
            "sl_atr_mult": float(
                profile_cfg.get("sl_atr_mult", _defaults.get("sl", 1.3))
            ),
            "tp_atr_mult": float(
                profile_cfg.get("tp_atr_mult", _defaults.get("tp", 2.5))
            ),
            "risk_per_trade": float(
                profile_cfg.get("risk_per_trade", _defaults.get("risk", 0.60))
            ),
            "trailing_enabled": bool(profile_cfg.get("trailing_enabled", True)),
            "trailing_mult": float(profile_cfg.get("trailing_mult", 1.1)),
            "commission": float(profile_cfg.get("commission", default_commission)),
            "threshold": float(
                profile_cfg.get("threshold", _defaults.get("thr", 0.52))
            ),
            "short_threshold": float(
                profile_cfg.get(
                    "short_threshold",
                    max(
                        0.35,
                        min(
                            0.90,
                            1.0
                            - float(
                                profile_cfg.get("threshold", _defaults.get("thr", 0.52))
                            ),
                        ),
                    ),
                )
            ),
            "ml_min_confidence": float(profile_cfg.get("ml_min_confidence", 0.03)),
            "ml_invert_signal": bool(profile_cfg.get("ml_invert_signal", False)),
            "pre_autocalibrate": bool(profile_cfg.get("pre_autocalibrate", True)),
            "strict_autocalibration": bool(
                profile_cfg.get("strict_autocalibration", True)
            ),
            "confluence_min": int(profile_cfg.get("confluence_min", 2)),
            "health_block_red": bool(profile_cfg.get("health_block_red", True)),
            "auto_recovery_on_red": bool(profile_cfg.get("auto_recovery_on_red", True)),
            "multiagent_enabled": bool(profile_cfg.get("multiagent_enabled", True)),
            "multiagent_require_ml": bool(
                profile_cfg.get("multiagent_require_ml", True)
            ),
            "multiagent_min_votes": int(profile_cfg.get("multiagent_min_votes", 3)),
            "multiagent_min_score": float(
                profile_cfg.get("multiagent_min_score", 0.60)
            ),
            "multiagent_auto_reweight": bool(
                profile_cfg.get("multiagent_auto_reweight", True)
            ),
            "multiagent_auto_gate": bool(profile_cfg.get("multiagent_auto_gate", True)),
            "production_live_mode": bool(
                profile_cfg.get("production_live_mode", False)
            ),
            "production_require_wf": bool(
                profile_cfg.get("production_require_wf", True)
            ),
            "production_min_wf_pf": float(
                profile_cfg.get("production_min_wf_pf", 1.10)
            ),
            "production_min_wf_folds": int(
                profile_cfg.get("production_min_wf_folds", 2)
            ),
            "production_require_internal_test": bool(
                profile_cfg.get("production_require_internal_test", False)
            ),
            "production_min_reliability": float(
                profile_cfg.get("production_min_reliability", 80.0)
            ),
            "agent_w_trend": float(profile_cfg.get("agent_w_trend", 0.22)),
            "agent_w_momentum": float(profile_cfg.get("agent_w_momentum", 0.18)),
            "agent_w_structure": float(profile_cfg.get("agent_w_structure", 0.18)),
            "agent_w_session": float(profile_cfg.get("agent_w_session", 0.10)),
            "agent_w_regime": float(profile_cfg.get("agent_w_regime", 0.10)),
            "agent_w_ml": float(profile_cfg.get("agent_w_ml", 0.22)),
            "max_positions": int(profile_cfg.get("max_positions", 6)),
            "min_spread": float(profile_cfg.get("min_spread", 0.00025)),
            "coc_enabled": bool(profile_cfg.get("coc_enabled", True)),
            "slippage_perc": float(profile_cfg.get("slippage_perc", 0.0001)),
            "backtest_fast_mode": bool(profile_cfg.get("backtest_fast_mode", True)),
            "backtest_max_bars": int(profile_cfg.get("backtest_max_bars", 25000)),
            "backtest_use_fixed_cash": bool(
                profile_cfg.get("backtest_use_fixed_cash", True)
            ),
            "backtest_initial_cash": float(
                profile_cfg.get("backtest_initial_cash", 10000.0)
            ),
            "auto_save_local": bool(profile_cfg.get("auto_save_local", True)),
        }

    with st.expander("🎛️ Presets rápidos", expanded=False):
        # Generar opciones de preset según el tipo de activo
        asset_type = get_asset_type(profile_symbol)

        if asset_type == "CRYPTO":
            preset_options = [
                "BTCUSD M5 Crypto agresivo",
                "BTCUSD M5 Crypto balanceado",
                "BTCUSD M5 Crypto conservador",
            ]
        elif asset_type == "METAL":
            preset_options = [
                "XAUUSD M5 Oro agresivo",
                "XAUUSD M5 Oro balanceado",
                "XAUUSD M5 Oro conservador",
            ]
        elif asset_type == "FOREX_JPY":
            preset_options = [
                "USDJPY M5 JPY agresivo",
                "USDJPY M5 JPY balanceado",
                "USDJPY M5 JPY conservador",
            ]
        else:  # FOREX_MAJOR
            preset_options = [
                "EURUSD M5 Scalping agresivo",
                "EURUSD M5 Scalping balanceado",
                "EURUSD M5 Scalping conservador",
            ]

        preset_name = st.selectbox(
            "Preset",
            preset_options,
            key=f"preset_name_{profile_key}",
        )
        if st.button(
            "Aplicar preset",
            key=f"apply_preset_{profile_key}",
            use_container_width=True,
        ):
            preset_cfg = current_profile_config()

            # Presets FOREX_MAJOR
            if preset_name == "EURUSD M5 Scalping agresivo":
                preset_cfg.update(
                    {
                        "min_adx": 16,
                        "max_vol_ratio": 3.5,
                        "bb_width_min": 0.0010,
                        "sl_atr_mult": 1.0,
                        "tp_atr_mult": 2.0,
                        "risk_per_trade": 0.45,
                        "threshold": 0.51,
                        "short_threshold": 0.49,
                        "ml_min_confidence": 0.01,
                        "max_positions": 8,
                        "trailing_mult": 0.9,
                        "backtest_max_bars": 20000,
                    }
                )
            elif preset_name == "EURUSD M5 Scalping balanceado":
                preset_cfg.update(
                    {
                        "min_adx": 18,
                        "max_vol_ratio": 3.2,
                        "bb_width_min": 0.0015,
                        "sl_atr_mult": 1.2,
                        "tp_atr_mult": 2.4,
                        "risk_per_trade": 0.35,
                        "threshold": 0.53,
                        "short_threshold": 0.47,
                        "ml_min_confidence": 0.02,
                        "max_positions": 6,
                        "trailing_mult": 1.0,
                        "backtest_max_bars": 25000,
                    }
                )
            elif preset_name == "EURUSD M5 Scalping conservador":
                preset_cfg.update(
                    {
                        "min_adx": 20,
                        "max_vol_ratio": 3.0,
                        "bb_width_min": 0.0020,
                        "sl_atr_mult": 1.3,
                        "tp_atr_mult": 2.6,
                        "risk_per_trade": 0.25,
                        "threshold": 0.55,
                        "short_threshold": 0.45,
                        "ml_min_confidence": 0.03,
                        "max_positions": 4,
                        "trailing_mult": 1.1,
                        "backtest_max_bars": 30000,
                    }
                )
            # Presets CRYPTO
            elif preset_name == "BTCUSD M5 Crypto agresivo":
                preset_cfg.update(
                    {
                        "min_adx": 12,
                        "max_vol_ratio": 5.0,
                        "bb_width_min": 0.0010,
                        "sl_atr_mult": 1.2,
                        "tp_atr_mult": 2.5,
                        "risk_per_trade": 0.20,
                        "threshold": 0.48,
                        "short_threshold": 0.52,
                        "ml_min_confidence": 0.01,
                        "max_positions": 6,
                        "trailing_mult": 0.8,
                        "backtest_max_bars": 15000,
                    }
                )
            elif preset_name == "BTCUSD M5 Crypto balanceado":
                preset_cfg.update(
                    {
                        "min_adx": 14,
                        "max_vol_ratio": 4.5,
                        "bb_width_min": 0.0015,
                        "sl_atr_mult": 1.4,
                        "tp_atr_mult": 3.0,
                        "risk_per_trade": 0.15,
                        "threshold": 0.50,
                        "short_threshold": 0.50,
                        "ml_min_confidence": 0.02,
                        "max_positions": 4,
                        "trailing_mult": 1.0,
                        "backtest_max_bars": 20000,
                    }
                )
            elif preset_name == "BTCUSD M5 Crypto conservador":
                preset_cfg.update(
                    {
                        "min_adx": 16,
                        "max_vol_ratio": 4.0,
                        "bb_width_min": 0.0020,
                        "sl_atr_mult": 1.6,
                        "tp_atr_mult": 3.5,
                        "risk_per_trade": 0.10,
                        "threshold": 0.52,
                        "short_threshold": 0.48,
                        "ml_min_confidence": 0.03,
                        "max_positions": 2,
                        "trailing_mult": 1.2,
                        "backtest_max_bars": 25000,
                    }
                )
            # Presets METAL (XAU)
            elif preset_name == "XAUUSD M5 Oro agresivo":
                preset_cfg.update(
                    {
                        "min_adx": 18,
                        "max_vol_ratio": 4.0,
                        "bb_width_min": 0.0015,
                        "sl_atr_mult": 1.3,
                        "tp_atr_mult": 2.5,
                        "risk_per_trade": 0.25,
                        "threshold": 0.50,
                        "short_threshold": 0.50,
                        "ml_min_confidence": 0.01,
                        "max_positions": 6,
                        "trailing_mult": 0.9,
                        "backtest_max_bars": 18000,
                    }
                )
            elif preset_name == "XAUUSD M5 Oro balanceado":
                preset_cfg.update(
                    {
                        "min_adx": 20,
                        "max_vol_ratio": 3.5,
                        "bb_width_min": 0.0020,
                        "sl_atr_mult": 1.5,
                        "tp_atr_mult": 3.0,
                        "risk_per_trade": 0.20,
                        "threshold": 0.52,
                        "short_threshold": 0.48,
                        "ml_min_confidence": 0.02,
                        "max_positions": 4,
                        "trailing_mult": 1.0,
                        "backtest_max_bars": 22000,
                    }
                )
            elif preset_name == "XAUUSD M5 Oro conservador":
                preset_cfg.update(
                    {
                        "min_adx": 22,
                        "max_vol_ratio": 3.0,
                        "bb_width_min": 0.0025,
                        "sl_atr_mult": 1.8,
                        "tp_atr_mult": 3.5,
                        "risk_per_trade": 0.15,
                        "threshold": 0.54,
                        "short_threshold": 0.46,
                        "ml_min_confidence": 0.03,
                        "max_positions": 3,
                        "trailing_mult": 1.2,
                        "backtest_max_bars": 28000,
                    }
                )
            # Presets JPY
            elif "JPY" in preset_name and "agresivo" in preset_name:
                preset_cfg.update(
                    {
                        "min_adx": 18,
                        "max_vol_ratio": 3.0,
                        "bb_width_min": 0.0010,
                        "sl_atr_mult": 1.0,
                        "tp_atr_mult": 2.0,
                        "risk_per_trade": 0.50,
                        "threshold": 0.50,
                        "short_threshold": 0.50,
                        "ml_min_confidence": 0.01,
                        "max_positions": 6,
                        "trailing_mult": 0.8,
                        "backtest_max_bars": 18000,
                    }
                )
            elif "JPY" in preset_name and "balanceado" in preset_name:
                preset_cfg.update(
                    {
                        "min_adx": 20,
                        "max_vol_ratio": 2.5,
                        "bb_width_min": 0.0015,
                        "sl_atr_mult": 1.2,
                        "tp_atr_mult": 2.4,
                        "risk_per_trade": 0.35,
                        "threshold": 0.52,
                        "short_threshold": 0.48,
                        "ml_min_confidence": 0.02,
                        "max_positions": 4,
                        "trailing_mult": 1.0,
                        "backtest_max_bars": 22000,
                    }
                )
            elif "JPY" in preset_name and "conservador" in preset_name:
                preset_cfg.update(
                    {
                        "min_adx": 22,
                        "max_vol_ratio": 2.0,
                        "bb_width_min": 0.0020,
                        "sl_atr_mult": 1.5,
                        "tp_atr_mult": 3.0,
                        "risk_per_trade": 0.25,
                        "threshold": 0.54,
                        "short_threshold": 0.46,
                        "ml_min_confidence": 0.03,
                        "max_positions": 3,
                        "trailing_mult": 1.2,
                        "backtest_max_bars": 28000,
                    }
                )

            apply_profile_config(preset_cfg)
            st.success(f"✅ Preset aplicado: {preset_name}")
            st.rerun()

    if st.button(
        "♻️ Reset perfil activo a sugeridos",
        key=f"reset_btn_{profile_key}",
        use_container_width=True,
    ):
        reset_defaults, _ = suggested_market_defaults(profile_symbol, timeframe_str)
        default_session_filter_enabled = not is_crypto_symbol(profile_symbol)
        reset_cfg = {
            "symbol": symbol,
            "timeframe": timeframe_str,
            "n_bars": int(profile_cfg.get("n_bars", 80000)),
            "session_filter_enabled": bool(
                profile_cfg.get(
                    "session_filter_enabled", default_session_filter_enabled
                )
            ),
            "active_session": profile_cfg.get("active_session", "London"),
            "auto_params": True,
            "min_adx": int(reset_defaults["adx"]),
            "max_vol_ratio": float(reset_defaults["vol"]),
            "bb_width_min": float(profile_cfg.get("bb_width_min", 0.0015)),
            "sl_atr_mult": float(reset_defaults["sl"]),
            "tp_atr_mult": float(reset_defaults["tp"]),
            "risk_per_trade": float(reset_defaults["risk"]),
            "trailing_enabled": bool(profile_cfg.get("trailing_enabled", True)),
            "trailing_mult": float(profile_cfg.get("trailing_mult", 1.1)),
            "commission": float(profile_cfg.get("commission", 0.0002)),
            "threshold": float(reset_defaults["thr"]),
            "short_threshold": float(
                profile_cfg.get(
                    "short_threshold",
                    max(0.35, min(0.90, 1.0 - float(reset_defaults["thr"]))),
                )
            ),
            "ml_min_confidence": float(profile_cfg.get("ml_min_confidence", 0.03)),
            "ml_invert_signal": bool(profile_cfg.get("ml_invert_signal", False)),
            "pre_autocalibrate": bool(profile_cfg.get("pre_autocalibrate", True)),
            "strict_autocalibration": bool(
                profile_cfg.get("strict_autocalibration", True)
            ),
            "confluence_min": int(profile_cfg.get("confluence_min", 2)),
            "health_block_red": bool(profile_cfg.get("health_block_red", True)),
            "auto_recovery_on_red": bool(profile_cfg.get("auto_recovery_on_red", True)),
            "multiagent_enabled": bool(profile_cfg.get("multiagent_enabled", True)),
            "multiagent_require_ml": bool(
                profile_cfg.get("multiagent_require_ml", True)
            ),
            "multiagent_min_votes": int(profile_cfg.get("multiagent_min_votes", 3)),
            "multiagent_min_score": float(
                profile_cfg.get("multiagent_min_score", 0.60)
            ),
            "multiagent_auto_reweight": bool(
                profile_cfg.get("multiagent_auto_reweight", True)
            ),
            "multiagent_auto_gate": bool(profile_cfg.get("multiagent_auto_gate", True)),
            "production_live_mode": bool(
                profile_cfg.get("production_live_mode", False)
            ),
            "production_require_wf": bool(
                profile_cfg.get("production_require_wf", True)
            ),
            "production_min_wf_pf": float(
                profile_cfg.get("production_min_wf_pf", 1.10)
            ),
            "production_min_wf_folds": int(
                profile_cfg.get("production_min_wf_folds", 2)
            ),
            "production_require_internal_test": bool(
                profile_cfg.get("production_require_internal_test", False)
            ),
            "production_min_reliability": float(
                profile_cfg.get("production_min_reliability", 80.0)
            ),
            "agent_w_trend": float(profile_cfg.get("agent_w_trend", 0.22)),
            "agent_w_momentum": float(profile_cfg.get("agent_w_momentum", 0.18)),
            "agent_w_structure": float(profile_cfg.get("agent_w_structure", 0.18)),
            "agent_w_session": float(profile_cfg.get("agent_w_session", 0.10)),
            "agent_w_regime": float(profile_cfg.get("agent_w_regime", 0.10)),
            "agent_w_ml": float(profile_cfg.get("agent_w_ml", 0.22)),
            "max_positions": int(profile_cfg.get("max_positions", 6)),
            "min_spread": float(profile_cfg.get("min_spread", 0.00025)),
            "coc_enabled": bool(profile_cfg.get("coc_enabled", True)),
            "slippage_perc": float(profile_cfg.get("slippage_perc", 0.0001)),
            "backtest_fast_mode": bool(profile_cfg.get("backtest_fast_mode", True)),
            "backtest_max_bars": int(profile_cfg.get("backtest_max_bars", 25000)),
            "backtest_use_fixed_cash": bool(
                profile_cfg.get("backtest_use_fixed_cash", True)
            ),
            "backtest_initial_cash": float(
                profile_cfg.get("backtest_initial_cash", 10000.0)
            ),
            "auto_save_local": bool(profile_cfg.get("auto_save_local", True)),
        }
        apply_profile_config(reset_cfg)
        st.success("✅ Perfil reseteado a parámetros sugeridos")
        st.rerun()

    available_profiles = sorted([k for k in asset_configs.keys() if k != profile_key])
    if available_profiles:
        source_profile = st.selectbox(
            "Copiar configuración desde",
            available_profiles,
            key=f"copy_source_{profile_key}",
        )
        if st.button(
            "📥 Copiar configuración al perfil activo",
            key=f"copy_btn_{profile_key}",
            use_container_width=True,
        ):
            source_cfg = asset_configs.get(source_profile, {})
            copied_cfg = {
                "symbol": symbol,
                "timeframe": timeframe_str,
                "n_bars": int(source_cfg.get("n_bars", 80000)),
                "session_filter_enabled": bool(
                    source_cfg.get("session_filter_enabled", True)
                ),
                "active_session": source_cfg.get("active_session", "London"),
                "auto_params": bool(source_cfg.get("auto_params", False)),
                "min_adx": int(source_cfg.get("min_adx", 18)),
                "max_vol_ratio": float(source_cfg.get("max_vol_ratio", 3.2)),
                "bb_width_min": float(source_cfg.get("bb_width_min", 0.0015)),
                "sl_atr_mult": float(source_cfg.get("sl_atr_mult", 1.3)),
                "tp_atr_mult": float(source_cfg.get("tp_atr_mult", 3.8)),
                "risk_per_trade": float(source_cfg.get("risk_per_trade", 0.60)),
                "trailing_enabled": bool(source_cfg.get("trailing_enabled", True)),
                "trailing_mult": float(source_cfg.get("trailing_mult", 1.1)),
                "commission": float(source_cfg.get("commission", 0.0002)),
                "threshold": float(source_cfg.get("threshold", 0.50)),
                "short_threshold": float(
                    source_cfg.get(
                        "short_threshold",
                        max(
                            0.35,
                            min(0.90, 1.0 - float(source_cfg.get("threshold", 0.50))),
                        ),
                    )
                ),
                "ml_min_confidence": float(source_cfg.get("ml_min_confidence", 0.03)),
                "ml_invert_signal": bool(source_cfg.get("ml_invert_signal", False)),
                "pre_autocalibrate": bool(source_cfg.get("pre_autocalibrate", True)),
                "strict_autocalibration": bool(
                    source_cfg.get("strict_autocalibration", True)
                ),
                "confluence_min": int(source_cfg.get("confluence_min", 2)),
                "health_block_red": bool(source_cfg.get("health_block_red", True)),
                "auto_recovery_on_red": bool(
                    source_cfg.get("auto_recovery_on_red", True)
                ),
                "multiagent_enabled": bool(source_cfg.get("multiagent_enabled", True)),
                "multiagent_require_ml": bool(
                    source_cfg.get("multiagent_require_ml", True)
                ),
                "multiagent_min_votes": int(source_cfg.get("multiagent_min_votes", 3)),
                "multiagent_min_score": float(
                    source_cfg.get("multiagent_min_score", 0.60)
                ),
                "multiagent_auto_reweight": bool(
                    source_cfg.get("multiagent_auto_reweight", True)
                ),
                "multiagent_auto_gate": bool(
                    source_cfg.get("multiagent_auto_gate", True)
                ),
                "production_live_mode": bool(
                    source_cfg.get("production_live_mode", False)
                ),
                "production_require_wf": bool(
                    source_cfg.get("production_require_wf", True)
                ),
                "production_min_wf_pf": float(
                    source_cfg.get("production_min_wf_pf", 1.10)
                ),
                "production_min_wf_folds": int(
                    source_cfg.get("production_min_wf_folds", 2)
                ),
                "production_require_internal_test": bool(
                    source_cfg.get("production_require_internal_test", False)
                ),
                "production_min_reliability": float(
                    source_cfg.get("production_min_reliability", 80.0)
                ),
                "agent_w_trend": float(source_cfg.get("agent_w_trend", 0.22)),
                "agent_w_momentum": float(source_cfg.get("agent_w_momentum", 0.18)),
                "agent_w_structure": float(source_cfg.get("agent_w_structure", 0.18)),
                "agent_w_session": float(source_cfg.get("agent_w_session", 0.10)),
                "agent_w_regime": float(source_cfg.get("agent_w_regime", 0.10)),
                "agent_w_ml": float(source_cfg.get("agent_w_ml", 0.22)),
                "max_positions": int(source_cfg.get("max_positions", 6)),
                "min_spread": float(source_cfg.get("min_spread", 0.00025)),
                "coc_enabled": bool(source_cfg.get("coc_enabled", True)),
                "slippage_perc": float(source_cfg.get("slippage_perc", 0.0001)),
                "backtest_fast_mode": bool(source_cfg.get("backtest_fast_mode", True)),
                "backtest_max_bars": int(source_cfg.get("backtest_max_bars", 25000)),
                "backtest_use_fixed_cash": bool(
                    source_cfg.get("backtest_use_fixed_cash", True)
                ),
                "backtest_initial_cash": float(
                    source_cfg.get("backtest_initial_cash", 10000.0)
                ),
                "auto_save_local": bool(source_cfg.get("auto_save_local", True)),
            }
            apply_profile_config(copied_cfg)

            st.success(f"✅ Configuración copiada desde {source_profile}")
            st.rerun()
    else:
        st.info("ℹ️ Crea otro perfil (símbolo/timeframe) para habilitar copia rápida.")

    st.markdown("---")
    st.subheader("💾 Perfiles (JSON)")
    export_payload = {
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "profiles": st.session_state.asset_configs,
        "import_history": st.session_state.get("import_history", []),
    }
    st.download_button(
        "⬇️ Exportar perfiles JSON",
        data=json.dumps(export_payload, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="asset_profiles.json",
        mime="application/json",
        use_container_width=True,
        key=f"export_profiles_{profile_key}",
    )

    import_file = st.file_uploader(
        "Importar perfiles JSON",
        type=["json"],
        key=f"import_profiles_file_{profile_key}",
    )
    import_mode = st.radio(
        "Modo de importación",
        ["Combinar (mantener existentes)", "Sobrescribir (reemplazar todo)"],
        index=0,
        key=f"import_mode_{profile_key}",
    )
    overwrite_confirmed = False
    if import_mode == "Sobrescribir (reemplazar todo)":
        st.warning(
            "⚠️ Sobrescribir eliminará perfiles actuales no incluidos en el JSON."
        )
        overwrite_confirmed = st.checkbox(
            "Confirmo sobrescribir todos los perfiles actuales",
            value=False,
            key=f"overwrite_confirm_{profile_key}",
        )
    if st.button(
        "📤 Importar perfiles",
        key=f"import_profiles_btn_{profile_key}",
        use_container_width=True,
    ):
        if import_file is None:
            st.warning("⚠️ Selecciona un archivo JSON antes de importar.")
        else:
            try:
                imported_data = json.loads(import_file.getvalue().decode("utf-8"))
                profiles_in = imported_data.get("profiles", imported_data)
                imported_history = imported_data.get("import_history", None)
                if not isinstance(profiles_in, dict):
                    st.error(
                        "❌ Formato inválido: se esperaba un objeto JSON con perfiles."
                    )
                else:
                    cleaned_profiles = {}
                    for k, v in profiles_in.items():
                        if isinstance(k, str) and isinstance(v, dict):
                            cleaned_profiles[k] = v

                    if not cleaned_profiles:
                        st.error("❌ No se encontraron perfiles válidos para importar.")
                    else:
                        before_count = len(st.session_state.asset_configs)
                        imported_count = len(cleaned_profiles)

                        if import_mode == "Sobrescribir (reemplazar todo)":
                            if not overwrite_confirmed:
                                st.error(
                                    "❌ Debes confirmar el sobrescrito para continuar."
                                )
                                st.stop()
                            st.session_state.asset_configs = cleaned_profiles
                            replaced_count = before_count
                            added_count = max(0, imported_count - replaced_count)
                        else:
                            existing_keys = set(st.session_state.asset_configs.keys())
                            incoming_keys = set(cleaned_profiles.keys())
                            replaced_count = len(
                                existing_keys.intersection(incoming_keys)
                            )
                            added_count = len(incoming_keys - existing_keys)
                            st.session_state.asset_configs.update(cleaned_profiles)

                        if isinstance(imported_history, list):
                            cleaned_history = [
                                item
                                for item in imported_history
                                if isinstance(item, dict)
                            ]
                            if import_mode == "Sobrescribir (reemplazar todo)":
                                st.session_state.import_history = cleaned_history
                            else:
                                st.session_state.import_history.extend(cleaned_history)

                        after_count = len(st.session_state.asset_configs)
                        st.session_state.import_history.append(
                            {
                                "timestamp_utc": datetime.now(timezone.utc).strftime(
                                    "%Y-%m-%d %H:%M:%S"
                                ),
                                "mode": (
                                    "sobrescribir"
                                    if import_mode == "Sobrescribir (reemplazar todo)"
                                    else "combinar"
                                ),
                                "active_profile": profile_key,
                                "before": before_count,
                                "imported": imported_count,
                                "replaced": replaced_count,
                                "added": added_count,
                                "after": after_count,
                            }
                        )
                        st.success(
                            f"✅ Importados {imported_count} perfiles correctamente ({'sobrescribir' if import_mode == 'Sobrescribir (reemplazar todo)' else 'combinar'})."
                        )
                        st.info(
                            f"📊 Resumen importación: antes={before_count} | reemplazados={replaced_count} | nuevos={added_count} | total final={after_count}"
                        )
                        st.rerun()
            except Exception as e:
                st.error(f"❌ Error al importar JSON: {str(e)}")

    with st.expander("🧾 Historial de importaciones", expanded=False):
        history = st.session_state.get("import_history", [])
        if history:
            for item in reversed(history[-10:]):
                st.caption(
                    f"{item['timestamp_utc']} UTC | modo={item['mode']} | perfil={item['active_profile']} | antes={item['before']} | importados={item['imported']} | reemplazados={item['replaced']} | nuevos={item['added']} | final={item['after']}"
                )
            if st.button(
                "🗑️ Limpiar historial importaciones",
                key=f"clear_import_history_{profile_key}",
                use_container_width=True,
            ):
                st.session_state.import_history = []
                st.success("✅ Historial de importaciones limpiado")
                st.rerun()
        else:
            st.caption("Sin importaciones registradas todavía.")

    n_bars = st.number_input(
        "Nº barras históricas",
        min_value=5000,
        max_value=300000,
        value=int(profile_cfg.get("n_bars", 80000)),
        step=5000,
        key=f"n_bars_{profile_key}",
    )

    st.header("Sesiones de mercado (UTC)")
    default_session_filter_enabled = not is_crypto_symbol(profile_symbol)
    session_filter_enabled = st.checkbox(
        "Filtrar por sesión activa",
        value=bool(
            profile_cfg.get("session_filter_enabled", default_session_filter_enabled)
        ),
        key=f"session_filter_enabled_{profile_key}",
    )
    if is_crypto_symbol(profile_symbol) and session_filter_enabled:
        st.warning("⚠️ Para crypto (24/7) se recomienda desactivar filtro de sesión.")
    active_sessions = ["Asian", "London", "NY"]
    active_session_default = profile_cfg.get("active_session", "London")
    active_session_idx = (
        active_sessions.index(active_session_default)
        if active_session_default in active_sessions
        else 1
    )
    active_session = st.selectbox(
        "Sesión activa",
        active_sessions,
        index=active_session_idx,
        key=f"active_session_{profile_key}",
    )

    st.header("Estrategia y riesgo (scalping)")

    # auto_params True por defecto para nuevos símbolos
    # Si ya existe un perfil guardado, usar ese valor
    is_new_profile = not profile_cfg or len(profile_cfg) == 0
    auto_params_default = (
        profile_cfg.get("auto_params", True)
        if is_new_profile
        else profile_cfg.get("auto_params", True)
    )

    auto_params = st.checkbox(
        "⚙️ Aplicar parámetros automáticos según mercado",
        value=bool(auto_params_default),
        key=f"auto_params_{profile_key}",
    )

    suggested_defaults, market_type = suggested_market_defaults(
        profile_symbol, timeframe_str
    )
    if auto_params:
        st.success(f"✅ **{market_type}** detectado: {symbol} {timeframe_str}")
        st.info("📊 Parámetros sugeridos cargados (puedes modificarlos abajo)")
    else:
        suggested_defaults = {
            "adx": 18,
            "vol": 3.2,
            "sl": 1.3,
            "tp": 3.8,
            "risk": 0.60,
            "thr": 0.50,
        }

    # Definir rangos dinámicos según tipo de activo (rangos más amplios para permitir más trades)
    asset_type = get_asset_type(profile_symbol)
    if asset_type == "CRYPTO":
        adx_range = (8, 25)
        vol_range = (3.0, 8.0)
        thr_min, thr_max = 0.38, 0.60
    elif asset_type == "METAL":
        adx_range = (12, 30)
        vol_range = (2.5, 6.0)
        thr_min, thr_max = 0.40, 0.58
    elif asset_type == "FOREX_JPY":
        adx_range = (12, 30)
        vol_range = (2.0, 6.0)
        thr_min, thr_max = 0.38, 0.58
    else:  # FOREX_MAJOR
        adx_range = (12, 28)
        vol_range = (2.0, 5.5)
        thr_min, thr_max = 0.38, 0.56

    min_adx = st.slider(
        "ADX mínimo",
        adx_range[0],
        adx_range[1],
        int(profile_cfg.get("min_adx", suggested_defaults["adx"])),
        1,
        key=f"min_adx_{profile_key}",
    )
    max_vol_ratio = st.slider(
        "Volatility ratio máx",
        vol_range[0],
        vol_range[1],
        float(profile_cfg.get("max_vol_ratio", suggested_defaults["vol"])),
        0.1,
        key=f"max_vol_ratio_{profile_key}",
    )
    bb_width_min = st.number_input(
        "BB width mínimo",
        min_value=0.0001,
        max_value=0.02,
        value=float(profile_cfg.get("bb_width_min", 0.0015)),
        step=0.0001,
        format="%.4f",
        key=f"bb_width_min_{profile_key}",
    )
    sl_atr_mult = st.slider(
        "SL (ATR x)",
        1.0,
        5.0,
        float(profile_cfg.get("sl_atr_mult", suggested_defaults["sl"])),
        0.1,
        key=f"sl_atr_mult_{profile_key}",
    )
    tp_atr_mult = st.slider(
        "TP (ATR x)",
        2.0,
        12.0,
        float(profile_cfg.get("tp_atr_mult", suggested_defaults["tp"])),
        0.2,
        key=f"tp_atr_mult_{profile_key}",
    )
    risk_per_trade = st.slider(
        "Riesgo por trade (%)",
        0.2,
        2.0,
        float(profile_cfg.get("risk_per_trade", suggested_defaults["risk"])),
        0.05,
        key=f"risk_per_trade_{profile_key}",
    )

    trailing_enabled = st.checkbox(
        "Usar trailing stop",
        value=bool(profile_cfg.get("trailing_enabled", True)),
        key=f"trailing_enabled_{profile_key}",
    )
    trailing_mult = st.slider(
        "Trailing (ATR x)",
        0.5,
        3.0,
        float(profile_cfg.get("trailing_mult", 1.1)),
        0.1,
        key=f"trailing_mult_{profile_key}",
    )
    commission = st.number_input(
        "Comisión (decimal)",
        value=float(profile_cfg.get("commission", 0.0002)),
        format="%.6f",
        key=f"commission_{profile_key}",
    )

    with st.expander("💡 Parámetros recomendados"):
        st.markdown("""
        **Para EURUSD/GBPUSD M15 (Scalping):**
        - **SL**: 1.0-1.5 ATR (10-15 pips típicos)
        - **TP**: 1.5-2.5 ATR (15-25 pips típicos)
        - **Ratio R:R**: Mínimo 1.5:1 (TP/SL > 1.5)
        - **ADX mínimo**: 18-25 (tendencias claras)
        - **Threshold ML**: 0.50-0.55 (balance señales/calidad)
        - **Risk per trade**: 0.5-1.0% (conservador)
        
        **Para EURUSD M5 (Scalping agresivo):**
        - **SL**: 0.8-1.2 ATR (5-10 pips)
        - **TP**: 1.2-2.0 ATR (8-15 pips)
        - **Threshold ML**: 0.52-0.56 (más selectivo)
        
        **Para EURUSD H1 (Swing):**
        - **SL**: 1.5-2.5 ATR (30-50 pips)
        - **TP**: 3.0-5.0 ATR (60-100 pips)
        - **Threshold ML**: 0.48-0.52 (más señales)
        
        **Para BTCUSD/ETHUSD M15 (Cripto):**
        - **SL**: 1.5-2.5 ATR ($200-400 típicos para BTC)
        - **TP**: 3.0-5.0 ATR ($500-800 típicos para BTC)
        - **Threshold ML**: 0.48-0.52 (volatilidad alta)
        - **ADX mínimo**: 15-20 (cripto más volátil)
        - **Risk per trade**: 0.3-0.7% (MUY conservador)
        - **Nota**: Sistema detecta automáticamente cripto y ajusta sizing
        
        **Sesiones recomendadas:**
        - **London** (08:00-16:00 UTC): Mayor volatilidad EUR/GBP
        - **NY** (13:00-21:00 UTC): Overlap + mayor volumen
        - **Cripto**: 24/7, mejor volatilidad en horas NY/London
        
        **Win rate esperado:** 
        - Forex: 40-55% con R:R ≥ 1.5:1
        - Cripto: 35-50% con R:R ≥ 2.0:1 (mayor volatilidad)
        """)

    st.header("Umbral ML (agresividad)")
    ml_threshold = st.slider(
        "Threshold ML",
        thr_min,
        thr_max,
        float(profile_cfg.get("threshold", suggested_defaults["thr"])),
        0.01,
        key=f"threshold_{profile_key}",
    )
    short_threshold = st.slider(
        "Threshold SHORT (prob UP <=)",
        0.30,
        0.90,
        float(
            profile_cfg.get(
                "short_threshold",
                max(0.35, min(0.90, 1.0 - float(ml_threshold))),
            )
        ),
        0.01,
        key=f"short_threshold_{profile_key}",
    )
    st.caption(
        "Tip: si SHORT=0, sube este valor (ej. 0.55-0.70) para permitir más ventas."
    )
    ml_min_confidence = st.slider(
        "Confianza mínima ML (|prob-50%|)",
        0.00,
        0.20,
        float(profile_cfg.get("ml_min_confidence", 0.03)),
        0.01,
        key=f"ml_min_conf_{profile_key}",
    )
    auto_invert_hint = False
    if st.session_state.ml_train_metrics is not None:
        tm = st.session_state.ml_train_metrics
        auto_invert_hint = bool(
            float(tm.get("auc", 0.5)) < 0.50
            and float(tm.get("cv_auc_mean", 0.0)) >= 0.55
        )
    ml_invert_signal = st.checkbox(
        "Invertir señal ML (usar 1-prob)",
        value=bool(profile_cfg.get("ml_invert_signal", auto_invert_hint)),
        key=f"ml_invert_signal_{profile_key}",
    )
    pre_autocalibrate = st.checkbox(
        "Autocalibración previa (backtest/live)",
        value=bool(profile_cfg.get("pre_autocalibrate", True)),
        key=f"pre_autocalibrate_{profile_key}",
    )
    strict_autocalibration = st.checkbox(
        "Bloquear si autocalibración falla",
        value=bool(profile_cfg.get("strict_autocalibration", True)),
        key=f"strict_autocalibration_{profile_key}",
    )
    confluence_min = st.slider(
        "Confluencia mínima (0-4)",
        0,
        4,
        int(profile_cfg.get("confluence_min", 2)),
        1,
        key=f"confluence_min_{profile_key}",
    )
    health_block_red = st.checkbox(
        "Bloquear ejecución con salud roja",
        value=bool(profile_cfg.get("health_block_red", True)),
        key=f"health_block_red_{profile_key}",
    )
    auto_recovery_on_red = st.checkbox(
        "Auto-recuperación en salud roja",
        value=bool(profile_cfg.get("auto_recovery_on_red", True)),
        key=f"auto_recovery_on_red_{profile_key}",
    )
    multiagent_enabled = st.checkbox(
        "Motor multiagente (votación)",
        value=bool(profile_cfg.get("multiagent_enabled", True)),
        key=f"multiagent_enabled_{profile_key}",
    )
    multiagent_require_ml = st.checkbox(
        "Multiagente requiere confirmación ML",
        value=bool(profile_cfg.get("multiagent_require_ml", True)),
        key=f"multiagent_require_ml_{profile_key}",
    )
    multiagent_min_votes = st.slider(
        "Votos mínimos multiagente",
        1,
        6,
        int(profile_cfg.get("multiagent_min_votes", 3)),
        1,
        key=f"multiagent_min_votes_{profile_key}",
    )
    multiagent_min_score = st.slider(
        "Score mínimo multiagente",
        0.40,
        0.90,
        float(profile_cfg.get("multiagent_min_score", 0.60)),
        0.01,
        key=f"multiagent_min_score_{profile_key}",
    )
    multiagent_auto_reweight = st.checkbox(
        "Autoajustar pesos multiagente",
        value=bool(profile_cfg.get("multiagent_auto_reweight", True)),
        key=f"multiagent_auto_reweight_{profile_key}",
    )
    multiagent_auto_gate = st.checkbox(
        "Autoajustar compuerta (votos/score)",
        value=bool(profile_cfg.get("multiagent_auto_gate", True)),
        key=f"multiagent_auto_gate_{profile_key}",
    )
    production_live_mode = st.checkbox(
        "Modo producción para LIVE",
        value=bool(profile_cfg.get("production_live_mode", False)),
        key=f"production_live_mode_{profile_key}",
    )
    production_require_wf = st.checkbox(
        "Modo producción exige compuerta Walk-Forward",
        value=bool(profile_cfg.get("production_require_wf", True)),
        key=f"production_require_wf_{profile_key}",
    )
    production_min_wf_pf = st.slider(
        "PF mínimo Walk-Forward para LIVE",
        0.80,
        2.00,
        float(profile_cfg.get("production_min_wf_pf", 1.10)),
        0.05,
        key=f"production_min_wf_pf_{profile_key}",
    )
    production_min_wf_folds = st.slider(
        "Folds mínimos Walk-Forward",
        1,
        4,
        int(profile_cfg.get("production_min_wf_folds", 2)),
        1,
        key=f"production_min_wf_folds_{profile_key}",
    )
    production_require_internal_test = st.checkbox(
        "Modo producción exige test interno",
        value=bool(profile_cfg.get("production_require_internal_test", False)),
        key=f"production_require_internal_test_{profile_key}",
    )
    production_min_reliability = st.slider(
        "Confiabilidad mínima test interno",
        50.0,
        100.0,
        float(profile_cfg.get("production_min_reliability", 80.0)),
        1.0,
        key=f"production_min_reliability_{profile_key}",
    )
    if auto_invert_hint and not ml_invert_signal:
        st.warning(
            "AUC test < 0.50 con CV temporal sólido: considera activar inversión de señal ML para evitar operar invertido."
        )
    use_adaptive_thresholds = st.checkbox(
        "Usar umbrales adaptativos automáticos",
        value=bool(profile_cfg.get("use_adaptive_thresholds", True)),
        key=f"use_adaptive_thresholds_{profile_key}",
    )

    effective_ml_threshold = float(ml_threshold)
    effective_short_threshold = float(short_threshold)
    if (
        use_adaptive_thresholds
        and st.session_state.ml_train_metrics is not None
        and bool(st.session_state.ml_train_metrics.get("adaptive_found", False))
    ):
        effective_ml_threshold = float(
            st.session_state.ml_train_metrics["adaptive_threshold"]
        )
        effective_short_threshold = float(
            st.session_state.ml_train_metrics["adaptive_short_threshold"]
        )
        st.info(
            f"🧠 Umbrales activos (adaptativos): LONG {effective_ml_threshold:.2f} | SHORT {effective_short_threshold:.2f}"
        )

    st.session_state.threshold = effective_ml_threshold
    threshold_state = build_threshold_state(
        configured_long=ml_threshold,
        configured_short=short_threshold,
        active_long=effective_ml_threshold,
        active_short=effective_short_threshold,
        ml_min_confidence=ml_min_confidence,
        adaptive_enabled=use_adaptive_thresholds,
        adaptive_found=bool(
            st.session_state.ml_train_metrics is not None
            and st.session_state.ml_train_metrics.get("adaptive_found", False)
        ),
        source=(
            "adaptive_threshold"
            if (
                use_adaptive_thresholds
                and st.session_state.ml_train_metrics is not None
                and st.session_state.ml_train_metrics.get("adaptive_found", False)
            )
            else "profile"
        ),
    )
    st.session_state.current_threshold_state = threshold_state

    with st.expander("🧭 Estado de umbrales activos", expanded=False):
        col_thr1, col_thr2, col_thr3, col_thr4 = st.columns(4)
        with col_thr1:
            st.metric("LONG config", f"{threshold_state['configured_long']:.2f}")
        with col_thr2:
            st.metric("LONG activo", f"{threshold_state['active_long']:.2f}")
        with col_thr3:
            st.metric("SHORT config", f"{threshold_state['configured_short']:.2f}")
        with col_thr4:
            st.metric("SHORT activo", f"{threshold_state['active_short']:.2f}")
        st.caption(
            f"Fuente activa: {threshold_state['source']} | Confianza minima ML: {threshold_state['ml_min_confidence']:.2f} | "
            f"Adaptativos habilitados: {'Si' if threshold_state['adaptive_enabled'] else 'No'} | "
            f"Adaptativos encontrados: {'Si' if threshold_state['adaptive_found'] else 'No'}"
        )

    st.header("Control de exposición")
    max_positions = st.slider(
        "Máx posiciones abiertas",
        1,
        20,
        int(profile_cfg.get("max_positions", 6)),
        1,
        key=f"max_positions_{profile_key}",
    )
    st.info(f"ℹ️ El bot no abrirá más de {max_positions} operaciones simultáneas")

    st.header("Ejecución realista")
    min_spread = st.number_input(
        "Spread máximo permitido",
        value=float(profile_cfg.get("min_spread", 0.00025)),
        format="%.6f",
        key=f"min_spread_{profile_key}",
    )
    coc_enabled = st.checkbox(
        "Cerrar en la misma vela (Close-On-Candle)",
        value=bool(profile_cfg.get("coc_enabled", True)),
        key=f"coc_enabled_{profile_key}",
    )
    slippage_perc = st.number_input(
        "Slippage perc (0.0001 = 0.01%)",
        value=float(profile_cfg.get("slippage_perc", 0.0001)),
        format="%.6f",
        key=f"slippage_perc_{profile_key}",
    )
    backtest_fast_mode = st.checkbox(
        "Backtest rápido (limitar barras)",
        value=bool(profile_cfg.get("backtest_fast_mode", True)),
        key=f"backtest_fast_{profile_key}",
    )
    backtest_max_bars = st.number_input(
        "Máx barras para backtest",
        min_value=3000,
        max_value=120000,
        value=int(profile_cfg.get("backtest_max_bars", 25000)),
        step=1000,
        key=f"backtest_bars_{profile_key}",
    )
    backtest_use_fixed_cash = st.checkbox(
        "Backtest con capital fijo (no usar balance MT5)",
        value=bool(profile_cfg.get("backtest_use_fixed_cash", True)),
        key=f"backtest_use_fixed_cash_{profile_key}",
    )
    backtest_initial_cash = st.number_input(
        "Capital inicial backtest",
        min_value=1000.0,
        max_value=1000000.0,
        value=float(profile_cfg.get("backtest_initial_cash", 10000.0)),
        step=1000.0,
        key=f"backtest_initial_cash_{profile_key}",
    )

    st.header("Exportación local")
    auto_save_local = st.checkbox(
        "Guardar CSV en carpeta exports/ automáticamente",
        value=bool(profile_cfg.get("auto_save_local", True)),
        key=f"auto_save_local_{profile_key}",
    )

    st.session_state.asset_configs[profile_key] = {
        "symbol": symbol,
        "timeframe": timeframe_str,
        "n_bars": int(n_bars),
        "session_filter_enabled": bool(session_filter_enabled),
        "active_session": active_session,
        "auto_params": bool(auto_params),
        "min_adx": int(min_adx),
        "max_vol_ratio": float(max_vol_ratio),
        "bb_width_min": float(bb_width_min),
        "sl_atr_mult": float(sl_atr_mult),
        "tp_atr_mult": float(tp_atr_mult),
        "risk_per_trade": float(risk_per_trade),
        "trailing_enabled": bool(trailing_enabled),
        "trailing_mult": float(trailing_mult),
        "commission": float(commission),
        "threshold": float(ml_threshold),
        "short_threshold": float(short_threshold),
        "use_adaptive_thresholds": bool(use_adaptive_thresholds),
        "ml_min_confidence": float(ml_min_confidence),
        "ml_invert_signal": bool(ml_invert_signal),
        "pre_autocalibrate": bool(pre_autocalibrate),
        "strict_autocalibration": bool(strict_autocalibration),
        "confluence_min": int(confluence_min),
        "health_block_red": bool(health_block_red),
        "auto_recovery_on_red": bool(auto_recovery_on_red),
        "multiagent_enabled": bool(multiagent_enabled),
        "multiagent_require_ml": bool(multiagent_require_ml),
        "multiagent_min_votes": int(multiagent_min_votes),
        "multiagent_min_score": float(multiagent_min_score),
        "multiagent_auto_reweight": bool(multiagent_auto_reweight),
        "multiagent_auto_gate": bool(multiagent_auto_gate),
        "production_live_mode": bool(production_live_mode),
        "production_require_wf": bool(production_require_wf),
        "production_min_wf_pf": float(production_min_wf_pf),
        "production_min_wf_folds": int(production_min_wf_folds),
        "production_require_internal_test": bool(production_require_internal_test),
        "production_min_reliability": float(production_min_reliability),
        "agent_w_trend": float(profile_cfg.get("agent_w_trend", 0.22)),
        "agent_w_momentum": float(profile_cfg.get("agent_w_momentum", 0.18)),
        "agent_w_structure": float(profile_cfg.get("agent_w_structure", 0.18)),
        "agent_w_session": float(profile_cfg.get("agent_w_session", 0.10)),
        "agent_w_regime": float(profile_cfg.get("agent_w_regime", 0.10)),
        "agent_w_ml": float(profile_cfg.get("agent_w_ml", 0.22)),
        "max_positions": int(max_positions),
        "min_spread": float(min_spread),
        "coc_enabled": bool(coc_enabled),
        "slippage_perc": float(slippage_perc),
        "backtest_fast_mode": bool(backtest_fast_mode),
        "backtest_max_bars": int(backtest_max_bars),
        "backtest_use_fixed_cash": bool(backtest_use_fixed_cash),
        "backtest_initial_cash": float(backtest_initial_cash),
        "auto_save_local": bool(auto_save_local),
    }


# -------------------------
# Descarga de datos MT5
# -------------------------
def fetch_rates(symbol, timeframe, n_bars):
    if not st.session_state.connected:
        st.error("❌ MT5 no conectado.")
        return None
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n_bars)
    if rates is None or len(rates) == 0:
        st.error(f"❌ Error al obtener datos de {symbol}.")
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.set_index("time", inplace=True)
    df.rename(
        columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "tick_volume": "volume",
        },
        inplace=True,
    )
    return df


colA, colB = st.columns(2)
with colA:
    st.info("ℹ️ Descarga de datos incluida en el pipeline automático 1-click.")


# -------------------------
# Features avanzados + sesiones
# -------------------------
def add_features(df):
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)

    # RSI, EMAs, ATR
    df["rsi"] = talib.RSI(close, timeperiod=14)
    df["ema_9"] = talib.EMA(close, timeperiod=9)
    df["ema_21"] = talib.EMA(close, timeperiod=21)
    df["atr"] = talib.ATR(high, low, close, timeperiod=14)
    df["atr_ratio"] = df["atr"] / df["close"]

    # MACD
    macd, macd_signal, macd_hist = talib.MACD(close, 12, 26, 9)
    df["macd"] = macd
    df["macd_signal"] = macd_signal
    df["macd_hist"] = macd_hist

    # Bollinger
    bb_up, bb_mid, bb_low = talib.BBANDS(
        close, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0
    )
    df["bb_upper"] = bb_up
    df["bb_middle"] = bb_mid
    df["bb_lower"] = bb_low
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (df["bb_middle"] + 1e-8)
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (
        df["bb_upper"] - df["bb_lower"] + 1e-8
    )

    # Stochastic
    k, d = talib.STOCH(
        high, low, close, fastk_period=14, slowk_period=3, slowd_period=3
    )
    df["stoch_k"] = k
    df["stoch_d"] = d

    # ADX
    df["adx"] = talib.ADX(high, low, close, timeperiod=14)

    # MAs múltiples
    for p in [5, 10, 20, 50, 200]:
        df[f"ma_{p}"] = df["close"].rolling(p).mean()

    # Volatility ratio (5 vs 20)
    df["volatility_5"] = df["close"].pct_change().rolling(5).std().fillna(0) * np.sqrt(
        252
    )
    df["volatility_20"] = df["close"].pct_change().rolling(20).std().fillna(
        0
    ) * np.sqrt(252)
    df["volatility_ratio"] = (df["volatility_5"] / (df["volatility_20"] + 1e-8)).clip(
        0, 10
    )

    # Sesiones UTC
    hours = df.index.hour
    df["is_asian"] = ((hours >= 0) & (hours < 8)).astype(int)
    df["is_london"] = ((hours >= 8) & (hours < 16)).astype(int)
    df["is_ny"] = ((hours >= 13) & (hours < 22)).astype(int)

    # Regímenes
    df["ma_cross_up"] = (
        (df["ma_10"] > df["ma_50"]) & (df["ma_10"].shift(1) <= df["ma_50"].shift(1))
    ).astype(int)
    df["ma_cross_down"] = (
        (df["ma_10"] < df["ma_50"]) & (df["ma_10"].shift(1) >= df["ma_50"].shift(1))
    ).astype(int)
    df["trending"] = (
        (df["adx"] > 25) & ((df["ma_cross_up"] == 1) | (df["ma_cross_down"] == 1))
    ).astype(int)
    df["ranging"] = ((df["adx"] < 20) & (df["bb_width"] < 0.02)).astype(int)

    # Price action simple
    df["bullish_candle"] = (df["close"] > df["open"]).astype(int)
    df["body_size"] = (df["close"] - df["open"]).abs() / (df["open"] + 1e-8)

    return df


with colB:
    if st.session_state.df is not None and st.button("Calcular features"):
        with st.status("🔧 Calculando features...", expanded=True) as status:
            df_temp = st.session_state.df.copy()
            st.session_state.df = add_features(df_temp).dropna()
            st.write(f"✅ {len(st.session_state.df)} velas con features completos")
            status.update(label="✅ Features calculados", state="complete")


def evaluate_signal_quality(
    proba,
    future_ret,
    atr_ratio,
    adx,
    threshold,
    min_conf,
    sl_mult,
    tp_mult,
    min_adx,
    tech_long=None,
    tech_short=None,
    base_filter=None,
    ml_invert=False,
    short_threshold=None,
):
    proba = np.asarray(proba, dtype=float)
    future_ret = np.asarray(future_ret, dtype=float)
    atr_ratio = np.asarray(atr_ratio, dtype=float)
    adx = np.asarray(adx, dtype=float)

    valid = np.isfinite(proba) & np.isfinite(future_ret) & np.isfinite(atr_ratio)
    valid &= np.isfinite(adx) & (atr_ratio > 0) & (adx >= min_adx)
    if base_filter is not None:
        valid &= np.asarray(base_filter, dtype=bool)

    if not np.any(valid):
        return {
            "trades": 0,
            "long_trades": 0,
            "short_trades": 0,
            "expectancy_pct": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
        }

    p = proba[valid]
    if ml_invert:
        p = 1.0 - p
    ret = future_ret[valid]
    atrp = atr_ratio[valid]

    if tech_long is not None:
        tech_long = np.asarray(tech_long, dtype=bool)[valid]
    else:
        tech_long = np.ones_like(p, dtype=bool)

    if tech_short is not None:
        tech_short = np.asarray(tech_short, dtype=bool)[valid]
    else:
        tech_short = np.ones_like(p, dtype=bool)

    long_mask = (p >= threshold) & (np.abs(p - 0.5) >= min_conf) & tech_long
    if short_threshold is None:
        short_thr = max(0.0, min(1.0, 1.0 - threshold))
    else:
        short_thr = max(0.0, min(1.0, float(short_threshold)))
    short_mask = (p <= short_thr) & (np.abs(p - 0.5) >= min_conf) & tech_short
    short_effective = short_mask & (~long_mask)
    active = long_mask | short_effective

    if not np.any(active):
        return {
            "trades": 0,
            "long_trades": 0,
            "short_trades": 0,
            "expectancy_pct": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
        }

    side = np.where(long_mask, 1.0, -1.0)
    signed_ret = ret * side
    cap_up = tp_mult * atrp
    cap_dn = sl_mult * atrp
    pnl = np.clip(signed_ret, -cap_dn, cap_up)
    pnl = pnl[active]

    gross_profit = float(np.sum(pnl[pnl > 0]))
    gross_loss = float(np.abs(np.sum(pnl[pnl < 0])))
    pf = gross_profit / gross_loss if gross_loss > 0 else 0.0
    win_rate = float(np.mean(pnl > 0) * 100.0)
    expectancy_pct = float(np.mean(pnl) * 100.0)

    return {
        "trades": int(len(pnl)),
        "long_trades": int(np.sum(long_mask)),
        "short_trades": int(np.sum(short_effective)),
        "expectancy_pct": expectancy_pct,
        "profit_factor": float(pf),
        "win_rate": win_rate,
    }


def optimize_parameters_optuna(df, model, features_cols, timeframe, n_trials=30):
    df_opt = df.copy().dropna().copy()
    if len(df_opt) > 40000:
        df_opt = df_opt.tail(40000).copy()
    if timeframe in ["M1", "M5"]:
        horizon = 3
    else:
        horizon = 5

    df_opt["future_ret_h"] = df_opt["close"].shift(-horizon) / df_opt["close"] - 1.0
    df_opt = df_opt.dropna()

    X_all = df_opt[features_cols].fillna(0.0)
    proba_all = model.predict_proba(X_all)[:, 1]

    mean_proba = np.mean(proba_all)
    invert_signal = mean_proba < 0.48 or mean_proba > 0.52

    future_ret = df_opt["future_ret_h"].values
    atr_ratio = df_opt["atr_ratio"].values
    adx_vals = df_opt["adx"].values
    tech_long = df_opt["ema_9"].values > df_opt["ema_21"].values
    tech_short = df_opt["ema_9"].values < df_opt["ema_21"].values

    base_filter = (
        (df_opt["volatility_ratio"].values <= max_vol_ratio)
        & (df_opt["bb_width"].values >= bb_width_min)
        & (
            (df_opt["bb_position"].values <= 0.35)
            | (df_opt["bb_position"].values >= 0.65)
        )
    )
    if session_filter_enabled:
        if active_session == "London":
            base_filter &= df_opt["is_london"].values == 1
        elif active_session == "NY":
            base_filter &= df_opt["is_ny"].values == 1

    def objective(trial):
        threshold = trial.suggest_float("threshold", 0.40, 0.55)
        short_threshold = trial.suggest_float("short_threshold", 0.35, 0.60)
        min_conf = trial.suggest_float("ml_min_confidence", 0.00, 0.08)
        sl_mult = trial.suggest_float("sl_atr_mult", 0.8, 2.5)
        tp_mult = trial.suggest_float("tp_atr_mult", 1.2, 4.0)
        min_adx_trial = trial.suggest_int("min_adx", 10, 25)

        use_invert = (
            trial.suggest_categorical("invert_signal", [False, True])
            if invert_signal
            else False
        )
        proba_use = 1.0 - proba_all if use_invert else proba_all

        quality = evaluate_signal_quality(
            proba_use,
            future_ret,
            atr_ratio,
            adx_vals,
            threshold,
            min_conf,
            sl_mult,
            tp_mult,
            min_adx_trial,
            tech_long=tech_long,
            tech_short=tech_short,
            base_filter=base_filter,
            short_threshold=short_threshold,
        )

        trades = quality["trades"]
        if trades < 10:
            return -10.0

        score = (
            quality["expectancy_pct"] * 100
            + (quality["profit_factor"] - 1.0) * 50
            + (quality["win_rate"] - 45.0) * 0.5
            + min(1.0, trades / 50.0)
        )
        return float(score)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=int(n_trials), show_progress_bar=False)

    best = study.best_params
    use_invert = best.get("invert_signal", False)
    proba_final = 1.0 - proba_all if use_invert else proba_all

    best_quality = evaluate_signal_quality(
        proba_final,
        future_ret,
        atr_ratio,
        adx_vals,
        best["threshold"],
        best["ml_min_confidence"],
        best["sl_atr_mult"],
        best["tp_atr_mult"],
        best["min_adx"],
        tech_long=tech_long,
        tech_short=tech_short,
        base_filter=base_filter,
        short_threshold=best.get("short_threshold"),
    )

    return {
        "best_params": best,
        "best_score": float(study.best_value),
        "quality": best_quality,
        "trials": int(n_trials),
    }


def find_adaptive_thresholds(
    proba,
    future_ret,
    atr_ratio,
    adx,
    min_conf,
    sl_mult,
    tp_mult,
    min_adx,
    tech_long,
    tech_short,
    base_filter=None,
    ml_invert=False,
):
    long_candidates = np.round(np.arange(0.48, 0.67, 0.01), 2)
    short_candidates = np.round(np.arange(0.35, 0.81, 0.01), 2)

    best = None
    best_score = -1e9

    for long_thr in long_candidates:
        for short_thr in short_candidates:
            if short_thr >= long_thr - 0.01:
                continue

            q = evaluate_signal_quality(
                proba,
                future_ret,
                atr_ratio,
                adx,
                threshold=float(long_thr),
                min_conf=min_conf,
                sl_mult=sl_mult,
                tp_mult=tp_mult,
                min_adx=min_adx,
                tech_long=tech_long,
                tech_short=tech_short,
                base_filter=base_filter,
                ml_invert=ml_invert,
                short_threshold=float(short_thr),
            )

            trades = int(q["trades"])
            long_trades = int(q.get("long_trades", 0))
            short_trades = int(q.get("short_trades", 0))
            if trades < 120:
                continue
            if long_trades < 25 or short_trades < 25:
                continue

            side_balance = min(long_trades, short_trades) / max(
                long_trades, short_trades
            )
            score = (
                float(q["expectancy_pct"])
                + (float(q["profit_factor"]) - 1.0) * 0.35
                + (float(q["win_rate"]) - 50.0) * 0.015
                + min(0.6, trades / 2000.0)
                + side_balance * 0.20
            )

            if score > best_score:
                best_score = score
                best = {
                    "threshold": float(long_thr),
                    "short_threshold": float(short_thr),
                    "score": float(score),
                    "trades": trades,
                    "long_trades": long_trades,
                    "short_trades": short_trades,
                    "expectancy_pct": float(q["expectancy_pct"]),
                    "profit_factor": float(q["profit_factor"]),
                    "win_rate": float(q["win_rate"]),
                }

    if best is None:
        return {
            "found": False,
            "threshold": 0.52,
            "short_threshold": 0.48,
            "score": 0.0,
            "trades": 0,
            "long_trades": 0,
            "short_trades": 0,
            "expectancy_pct": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
        }

    best["found"] = True
    return best


def run_walk_forward_analysis(
    X,
    y,
    future_ret,
    atr_ratio,
    adx,
    trending,
    threshold,
    min_conf,
    sl_mult,
    tp_mult,
    min_adx,
    lr,
    n_estimators,
    ml_invert=False,
):
    fold_rows = []
    if len(X) < 800 or y.nunique() < 2:
        return fold_rows

    tscv = TimeSeriesSplit(n_splits=4)
    for fold_id, (tr_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        if y_tr.nunique() < 2 or y_val.nunique() < 2:
            continue

        pos = (y_tr == 1).sum()
        neg = (y_tr == 0).sum()
        spw = max(1.0, neg / max(pos, 1))

        fold_model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            max_depth=7,
            learning_rate=lr,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=1.0,
            scale_pos_weight=spw,
            random_state=42,
            n_jobs=-1,
        )
        fold_model.fit(X_tr, y_tr)
        p_val = fold_model.predict_proba(X_val)[:, 1]
        pred_val = (p_val >= threshold).astype(int)

        auc_val = float(roc_auc_score(y_val, p_val)) if y_val.nunique() > 1 else 0.5
        acc_val = float((pred_val == y_val).mean())

        quality_all = evaluate_signal_quality(
            p_val,
            future_ret.iloc[val_idx].values,
            atr_ratio.iloc[val_idx].values,
            adx.iloc[val_idx].values,
            threshold,
            min_conf,
            sl_mult,
            tp_mult,
            min_adx,
            ml_invert=ml_invert,
        )

        trend_mask = trending.iloc[val_idx].values == 1
        if np.any(trend_mask):
            q_trend = evaluate_signal_quality(
                p_val[trend_mask],
                future_ret.iloc[val_idx].values[trend_mask],
                atr_ratio.iloc[val_idx].values[trend_mask],
                adx.iloc[val_idx].values[trend_mask],
                threshold,
                min_conf,
                sl_mult,
                tp_mult,
                min_adx,
                ml_invert=ml_invert,
            )
            trend_expectancy = q_trend["expectancy_pct"]
        else:
            trend_expectancy = 0.0

        range_mask = trending.iloc[val_idx].values == 0
        if np.any(range_mask):
            q_range = evaluate_signal_quality(
                p_val[range_mask],
                future_ret.iloc[val_idx].values[range_mask],
                atr_ratio.iloc[val_idx].values[range_mask],
                adx.iloc[val_idx].values[range_mask],
                threshold,
                min_conf,
                sl_mult,
                tp_mult,
                min_adx,
                ml_invert=ml_invert,
            )
            range_expectancy = q_range["expectancy_pct"]
        else:
            range_expectancy = 0.0

        fold_rows.append(
            {
                "fold": fold_id,
                "auc": auc_val,
                "accuracy": acc_val,
                "trades": quality_all["trades"],
                "expectancy_pct": quality_all["expectancy_pct"],
                "pf": quality_all["profit_factor"],
                "win_rate": quality_all["win_rate"],
                "trend_expectancy_pct": trend_expectancy,
                "range_expectancy_pct": range_expectancy,
            }
        )

    return fold_rows


# -------------------------
# Entrenamiento LightGBM (top-20 features) con threshold ajustable
# -------------------------
def train_lightgbm(df):
    df = df.copy().dropna()
    tf = st.session_state.get("timeframe_str", "H1")
    # Usa el threshold del slider para fijar tuned_thr
    tuned_thr = st.session_state.threshold
    symbol_name = st.session_state.get("symbol", "EURUSD")
    horizon, thr, lr, n_est1, n_est2 = target_setup_for_symbol(symbol_name, tf)

    df["future_ret_h"] = df["close"].shift(-horizon) / df["close"] - 1.0
    df["target"] = (df["future_ret_h"] > thr).astype(int)
    df = df.dropna()

    pos_rate_thr = float(df["target"].mean()) if len(df) > 0 else 0.0
    target_mode = "threshold"
    # Balancear target si hay pocos positivos
    if pos_rate_thr < 0.10 or pos_rate_thr > 0.90:
        st.warning(
            "⚠️ Target desbalanceado. Ajustando horizonte y umbral para balancear clases."
        )
        thr_adj = (
            np.percentile(df["future_ret_h"], 90)
            if pos_rate_thr < 0.10
            else np.percentile(df["future_ret_h"], 10)
        )
        df["target"] = (df["future_ret_h"] > thr_adj).astype(int)
        target_mode = "auto-balanced"
    elif pos_rate_thr < 0.15 or pos_rate_thr > 0.85:
        df["target"] = (df["future_ret_h"] > 0.0).astype(int)
        target_mode = "directional"

    base_cols = [
        "rsi",
        "ema_9",
        "ema_21",
        "atr",
        "atr_ratio",
        "macd",
        "macd_signal",
        "macd_hist",
        "bb_width",
        "bb_position",
        "stoch_k",
        "stoch_d",
        "adx",
        "ma_5",
        "ma_10",
        "ma_20",
        "ma_50",
        "ma_200",
        "volatility_ratio",
        "is_asian",
        "is_london",
        "is_ny",
        "ma_cross_up",
        "ma_cross_down",
        "trending",
        "ranging",
        "bullish_candle",
        "body_size",
    ]
    X = df[base_cols]
    y = df["target"]
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos_weight = max(1.0, neg / max(pos, 1))
    target_positive_rate = float(y.mean()) if len(y) > 0 else 0.0

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_est1,
        max_depth=7,
        learning_rate=lr,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    importances = pd.Series(model.feature_importances_, index=base_cols).sort_values(
        ascending=False
    )
    top_cols = importances.head(20).index.tolist()

    base_model2 = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_est2,
        max_depth=7,
        learning_rate=lr,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
    )
    model2 = CalibratedClassifierCV(base_model2, method="sigmoid", cv=3)
    model2.fit(X_train[top_cols], y_train)
    test_proba = model2.predict_proba(X_test[top_cols])[:, 1]
    test_pred = (test_proba >= tuned_thr).astype(int)
    test_acc = float((test_pred == y_test).mean())
    test_precision = float(precision_score(y_test, test_pred, zero_division=0))
    test_recall = float(recall_score(y_test, test_pred, zero_division=0))
    test_brier = float(brier_score_loss(y_test, test_proba))
    if y_test.nunique() > 1:
        test_auc = float(roc_auc_score(y_test, test_proba))
    else:
        test_auc = 0.5

    cv_auc_scores = []
    cv_precision_scores = []
    if len(X_train) > 500 and y_train.nunique() > 1:
        tscv = TimeSeriesSplit(n_splits=3)
        for tr_idx, val_idx in tscv.split(X_train):
            X_tr = X_train.iloc[tr_idx][top_cols]
            y_tr = y_train.iloc[tr_idx]
            X_val = X_train.iloc[val_idx][top_cols]
            y_val = y_train.iloc[val_idx]

            if y_tr.nunique() < 2 or y_val.nunique() < 2:
                continue

            pos_cv = (y_tr == 1).sum()
            neg_cv = (y_tr == 0).sum()
            spw_cv = max(1.0, neg_cv / max(pos_cv, 1))

            cv_model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=max(300, int(n_est2 * 0.6)),
                max_depth=7,
                learning_rate=lr,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=1.0,
                scale_pos_weight=spw_cv,
                random_state=42,
                n_jobs=-1,
            )
            cv_model.fit(X_tr, y_tr)
            val_proba = cv_model.predict_proba(X_val)[:, 1]
            val_pred = (val_proba >= tuned_thr).astype(int)

            cv_auc_scores.append(float(roc_auc_score(y_val, val_proba)))
            cv_precision_scores.append(
                float(precision_score(y_val, val_pred, zero_division=0))
            )

    cv_auc_mean = float(np.mean(cv_auc_scores)) if cv_auc_scores else 0.0
    ml_invert_auto = bool(test_auc < 0.50 and cv_auc_mean >= 0.55)

    holdout_quality = evaluate_signal_quality(
        test_proba,
        df.loc[X_test.index, "future_ret_h"].values,
        df.loc[X_test.index, "atr_ratio"].values,
        df.loc[X_test.index, "adx"].values,
        tuned_thr,
        ml_min_confidence,
        sl_atr_mult,
        tp_atr_mult,
        min_adx,
        ml_invert=ml_invert_auto,
    )
    # Autoajuste si holdout sin trades
    if holdout_quality["trades"] == 0:
        st.warning(
            "⚠️ Holdout sin trades. Relajando filtros y threshold automáticamente."
        )
        # Límites mínimos para relajación (evitar señales aleatorias)
        # NO relajar por debajo de estos valores mínimos seguros
        MIN_ADX_RELAX = 10  # Nunca menor a 10
        MIN_THRESHOLD_RELAX = 0.45  # Nunca menor a 0.45
        MIN_VOL_RATIO = 4.0  # Never menor a 4.0

        min_adx_relaxed = max(MIN_ADX_RELAX, min_adx - 10)
        max_vol_ratio_relaxed = max(MIN_VOL_RATIO, max_vol_ratio + 2.0)
        bb_width_min_relaxed = max(0.001, bb_width_min * 0.5)
        tuned_thr_relaxed = max(MIN_THRESHOLD_RELAX, tuned_thr - 0.10)
        holdout_quality = evaluate_signal_quality(
            test_proba,
            df.loc[X_test.index, "future_ret_h"].values,
            df.loc[X_test.index, "atr_ratio"].values,
            df.loc[X_test.index, "adx"].values,
            tuned_thr_relaxed,
            ml_min_confidence * 0.5,
            sl_atr_mult,
            tp_atr_mult,
            min_adx_relaxed,
            ml_invert=ml_invert_auto,
        )
        if holdout_quality["trades"] == 0:
            st.error(
                "❌ Ni siquiera con filtros relajados se generan operaciones. Revisa los datos o la configuración."
            )

    tech_long_test = (
        df.loc[X_test.index, "ema_9"].values > df.loc[X_test.index, "ema_21"].values
    )
    tech_short_test = (
        df.loc[X_test.index, "ema_9"].values < df.loc[X_test.index, "ema_21"].values
    )
    base_filter_test = (
        (df.loc[X_test.index, "volatility_ratio"].values <= max_vol_ratio)
        & (df.loc[X_test.index, "bb_width"].values >= bb_width_min)
        & (
            (df.loc[X_test.index, "bb_position"].values <= 0.35)
            | (df.loc[X_test.index, "bb_position"].values >= 0.65)
        )
    )
    # Permitir operar fuera de London/NY si no hay señales
    if session_filter_enabled:
        if active_session == "London":
            base_filter_test &= df.loc[X_test.index, "is_london"].values == 1
        elif active_session == "NY":
            base_filter_test &= df.loc[X_test.index, "is_ny"].values == 1
        # Si no hay señales, desactiva filtro de sesión y alerta
        if not np.any(base_filter_test):
            st.warning(
                "⚠️ Sin señales en sesión activa. Permitiendo operar fuera de London/NY."
            )
            base_filter_test = (
                (df.loc[X_test.index, "volatility_ratio"].values <= max_vol_ratio)
                & (df.loc[X_test.index, "bb_width"].values >= bb_width_min)
                & (
                    (df.loc[X_test.index, "bb_position"].values <= 0.35)
                    | (df.loc[X_test.index, "bb_position"].values >= 0.65)
                )
            )

    adaptive_thresholds = find_adaptive_thresholds(
        test_proba,
        df.loc[X_test.index, "future_ret_h"].values,
        df.loc[X_test.index, "atr_ratio"].values,
        df.loc[X_test.index, "adx"].values,
        ml_min_confidence,
        sl_atr_mult,
        tp_atr_mult,
        min_adx,
        tech_long=tech_long_test,
        tech_short=tech_short_test,
        base_filter=base_filter_test,
        ml_invert=ml_invert_auto,
    )

    train_metrics = {
        "accuracy": test_acc,
        "auc": test_auc,
        "precision": test_precision,
        "recall": test_recall,
        "brier": test_brier,
        "cv_auc_mean": cv_auc_mean,
        "cv_auc_std": float(np.std(cv_auc_scores)) if cv_auc_scores else 0.0,
        "cv_precision_mean": (
            float(np.mean(cv_precision_scores)) if cv_precision_scores else 0.0
        ),
        "holdout_trades": holdout_quality["trades"],
        "holdout_expectancy_pct": holdout_quality["expectancy_pct"],
        "holdout_pf": holdout_quality["profit_factor"],
        "holdout_win_rate": holdout_quality["win_rate"],
        "holdout_long_trades": holdout_quality.get("long_trades", 0),
        "holdout_short_trades": holdout_quality.get("short_trades", 0),
        "ml_invert_auto": ml_invert_auto,
        "target_mode": target_mode,
        "target_positive_rate": float(target_positive_rate),
        "target_positive_rate_threshold": float(pos_rate_thr),
        "adaptive_found": bool(adaptive_thresholds.get("found", False)),
        "adaptive_threshold": float(adaptive_thresholds.get("threshold", tuned_thr)),
        "adaptive_short_threshold": float(
            adaptive_thresholds.get(
                "short_threshold", max(0.35, min(0.90, 1.0 - tuned_thr))
            )
        ),
        "adaptive_score": float(adaptive_thresholds.get("score", 0.0)),
        "adaptive_trades": int(adaptive_thresholds.get("trades", 0)),
        "adaptive_long_trades": int(adaptive_thresholds.get("long_trades", 0)),
        "adaptive_short_trades": int(adaptive_thresholds.get("short_trades", 0)),
        "adaptive_expectancy_pct": float(
            adaptive_thresholds.get("expectancy_pct", 0.0)
        ),
        "adaptive_pf": float(adaptive_thresholds.get("profit_factor", 0.0)),
    }

    walkforward_rows = run_walk_forward_analysis(
        X[top_cols],
        y,
        df["future_ret_h"],
        df["atr_ratio"],
        df["adx"],
        df["trending"],
        tuned_thr,
        ml_min_confidence,
        sl_atr_mult,
        tp_atr_mult,
        min_adx,
        lr,
        max(300, int(n_est2 * 0.6)),
        ml_invert=ml_invert_auto,
    )

    joblib.dump(model2, "hybrid_model.pkl")
    joblib.dump(top_cols, "hybrid_features.pkl")
    # persistir el threshold del slider
    st.session_state.threshold = tuned_thr

    return model2, top_cols, train_metrics, walkforward_rows


def run_quick_parameter_health_scan(df, model, features_cols, timeframe, base_params):
    df_eval = df.copy().dropna().copy()
    if len(df_eval) > 30000:
        df_eval = df_eval.tail(30000).copy()
    # Variables auxiliares
    symbol_name = st.session_state.get("symbol", "EURUSD")
    horizon, _, _, _, _ = target_setup_for_symbol(symbol_name, timeframe)
    df_eval["future_ret_h"] = df_eval["close"].shift(-horizon) / df_eval["close"] - 1.0
    df_eval = df_eval.dropna()
    X_eval = df_eval[features_cols].fillna(0.0)
    proba = model.predict_proba(X_eval)[:, 1]
    invert_signal = bool(base_params.get("ml_invert_signal", False))
    if invert_signal:
        proba = 1.0 - proba
    adx_vals = df_eval["adx"].values
    tech_long = df_eval["ema_9"].values > df_eval["ema_21"].values
    tech_short = df_eval["ema_9"].values < df_eval["ema_21"].values
    bb_width_min_used = float(base_params.get("bb_width_min", 0.0015))
    session_filter_enabled_used = bool(base_params.get("session_filter_enabled", True))
    if is_crypto_symbol(symbol_name):
        session_filter_enabled_used = False
    active_session_used = str(base_params.get("active_session", "London"))

    # Determinar tipo de activo para rangos apropiados
    is_crypto = is_crypto_symbol(symbol_name)
    is_xau = "XAU" in symbol_name.upper() or "XAG" in symbol_name.upper()

    # Rangos apropiados por tipo de activo (mayor flexibilidad para generar más trades)
    # Umbrales más bajos para permitir más señales del modelo ML
    if is_crypto:
        min_adx_candidates = [10, 12, 14, 16, 18]
        max_vol_ratio_candidates = [3.5, 4.5, 5.5, 7.0]
        threshold_candidates = [0.40, 0.42, 0.44, 0.46, 0.48]
    elif is_xau:
        min_adx_candidates = [14, 16, 18, 20, 22]
        max_vol_ratio_candidates = [3.0, 3.5, 4.5, 5.5]
        threshold_candidates = [0.42, 0.44, 0.46, 0.48, 0.50]
    else:  # Forex (EURUSD, etc.)
        min_adx_candidates = [12, 14, 16, 18, 20]
        max_vol_ratio_candidates = [2.5, 3.0, 3.5, 4.5, 5.0]
        threshold_candidates = [0.42, 0.44, 0.46, 0.48, 0.50]

    # Barrido inteligente: rangos restringidos por tipo de activo
    best_set = None
    best_pf = 0.0
    suggestions = []

    for min_adx in min_adx_candidates:
        for max_vol_ratio in max_vol_ratio_candidates:
            for threshold in threshold_candidates:
                base_filter = (
                    (df_eval["volatility_ratio"].values <= max_vol_ratio)
                    & (df_eval["bb_width"].values >= bb_width_min_used)
                    & (
                        (df_eval["bb_position"].values <= 0.35)
                        | (df_eval["bb_position"].values >= 0.65)
                    )
                )
                if session_filter_enabled_used:
                    if active_session_used == "London":
                        base_filter &= df_eval["is_london"].values == 1
                    elif active_session_used == "NY":
                        base_filter &= df_eval["is_ny"].values == 1
                    # Si no hay señales, desactiva filtro de sesión
                    if not np.any(base_filter):
                        base_filter = (
                            (df_eval["volatility_ratio"].values <= max_vol_ratio)
                            & (df_eval["bb_width"].values >= bb_width_min_used)
                            & (
                                (df_eval["bb_position"].values <= 0.35)
                                | (df_eval["bb_position"].values >= 0.65)
                            )
                        )
                base_filter &= adx_vals >= min_adx
                long_signals = (proba >= threshold) & tech_long & base_filter
                short_signals = (proba <= 1.0 - threshold) & tech_short & base_filter
                n_long = long_signals.sum()
                n_short = short_signals.sum()

                # Calcular PF REAL usando evaluate_signal_quality
                # en lugar del cálculo falso anterior
                quality = evaluate_signal_quality(
                    proba,
                    df_eval["future_ret_h"].values,
                    df_eval["atr_ratio"].values,
                    df_eval["adx"].values,
                    threshold=threshold,
                    min_conf=base_params.get("ml_min_confidence", 0.03),
                    sl_mult=base_params.get("sl_atr_mult", 1.3),
                    tp_mult=base_params.get("tp_atr_mult", 2.5),
                    min_adx=min_adx,
                    tech_long=tech_long,
                    tech_short=tech_short,
                    base_filter=base_filter,
                    ml_invert=base_params.get("ml_invert_signal", False),
                )
                pf = float(quality.get("profit_factor", 0.0))
                expectancy = float(quality.get("expectancy_pct", 0.0))
                win_rate = float(quality.get("win_rate", 0.0))

                # Log si ningún filtro genera trades
                if n_long == 0 and n_short == 0:
                    st.info(
                        f"🔎 Sin señales con min_adx={min_adx}, max_vol_ratio={max_vol_ratio}, threshold={threshold}"
                    )
                suggestions.append(
                    {
                        "min_adx": min_adx,
                        "max_vol_ratio": max_vol_ratio,
                        "threshold": threshold,
                        "n_long": int(n_long),
                        "n_short": int(n_short),
                        "pf": pf,
                        "expectancy": expectancy,
                        "win_rate": win_rate,
                    }
                )
                # Seleccionar mejor configuración con criterios más estrictos
                # PF > 1.0 Y expectancy > 0 Y ambos lados con trades
                if (
                    n_long > 0
                    and n_short > 0
                    and pf > 1.0
                    and expectancy > 0
                    and pf > best_pf
                ):
                    best_set = {
                        "min_adx": min_adx,
                        "max_vol_ratio": max_vol_ratio,
                        "threshold": threshold,
                        "n_long": int(n_long),
                        "n_short": int(n_short),
                        "pf": pf,
                        "expectancy": expectancy,
                        "win_rate": win_rate,
                    }
                    best_pf = pf
    # Si hay un set óptimo, devolverlo y sugerencias
    return {"best_set": best_set, "suggestions": suggestions}


def run_quick_parameter_sweep_fallback(
    df, model, features_cols, timeframe, base_params
):
    """Fallback temprano: normaliza el scan rápido a DataFrame hasta que se redefina
    la versión avanzada más abajo en el archivo.
    """
    scan = run_quick_parameter_health_scan(
        df, model, features_cols, timeframe, base_params
    )
    suggestions = scan.get("suggestions", []) if isinstance(scan, dict) else []
    if not suggestions:
        return pd.DataFrame()

    rows = []
    base_thr = float(base_params.get("threshold", 0.50))
    for s in suggestions:
        thr = float(s.get("threshold", base_thr))
        n_long = int(s.get("n_long", 0))
        n_short = int(s.get("n_short", 0))
        pf = float(s.get("pf", 0.0))
        rows.append(
            {
                "score": float(pf - 1.0),
                "threshold": thr,
                "short_threshold": float(max(0.30, min(0.90, 1.0 - thr))),
                "ml_min_confidence": float(base_params.get("ml_min_confidence", 0.03)),
                "sl_atr_mult": float(base_params.get("sl_atr_mult", 1.3)),
                "tp_atr_mult": float(base_params.get("tp_atr_mult", 2.5)),
                "min_adx": int(s.get("min_adx", base_params.get("min_adx", 18))),
                "trades": int(n_long + n_short),
                "expectancy_pct": float(s.get("expectancy", 0.0)),
                "profit_factor": pf,
                "win_rate": float(s.get("win_rate", 0.0)),
                "max_vol_ratio": float(
                    s.get("max_vol_ratio", base_params.get("max_vol_ratio", 3.2))
                ),
            }
        )

    return pd.DataFrame(rows).sort_values("score", ascending=False).head(20)


def summarize_pipeline_health(train_metrics):
    if not isinstance(train_metrics, dict):
        return {
            "status": "RED",
            "label": "Sin entrenamiento",
            "operable": False,
            "reasons": ["No hay métricas ML disponibles"],
        }

    reasons = []
    test_auc = float(train_metrics.get("auc", 0.5))
    cv_auc = float(train_metrics.get("cv_auc_mean", 0.0))
    holdout_pf = float(train_metrics.get("holdout_pf", 0.0))
    holdout_exp = float(train_metrics.get("holdout_expectancy_pct", 0.0))
    l_trades = int(train_metrics.get("holdout_long_trades", 0))
    s_trades = int(train_metrics.get("holdout_short_trades", 0))
    adaptive_found = bool(train_metrics.get("adaptive_found", False))

    severe = False
    caution = False

    if test_auc < 0.48 and cv_auc < 0.55:
        severe = True
        reasons.append(f"AUC bajo (test={test_auc:.3f}, cv={cv_auc:.3f})")

    if holdout_pf < 1.0 and holdout_exp <= 0.0:
        severe = True
        reasons.append(f"Holdout débil (PF={holdout_pf:.2f}, Exp={holdout_exp:.3f}%)")

    if not adaptive_found:
        caution = True
        reasons.append("Sin umbrales adaptativos robustos")

    if l_trades == 0 or s_trades == 0:
        severe = True
        reasons.append(f"Lado sin cobertura (L={l_trades}, S={s_trades})")
    elif min(l_trades, s_trades) < 30:
        caution = True
        reasons.append(f"Desbalance de lados (L={l_trades}, S={s_trades})")

    if severe:
        return {
            "status": "RED",
            "label": "No operable",
            "operable": False,
            "reasons": reasons,
        }
    if caution:
        return {
            "status": "YELLOW",
            "label": "Operable con cautela",
            "operable": True,
            "reasons": reasons,
        }
    return {
        "status": "GREEN",
        "label": "Operable",
        "operable": True,
        "reasons": ["Métricas consistentes y cobertura Long/Short adecuada"],
    }


st.subheader("⚡ Pipeline Automático (1 click)")
if st.button(
    "🚀 Ejecutar pipeline: Descargar + Features + Entrenar + Optimizar",
    type="primary",
    use_container_width=True,
):
    with st.status(
        "🤖 Ejecutando pipeline automático completo...", expanded=True
    ) as status:
        t0 = time.perf_counter()
        steps = []

        df_raw = fetch_rates(symbol, tf_map[timeframe_str], n_bars)
        if df_raw is None or len(df_raw) == 0:
            status.update(label="❌ Falló descarga de datos", state="error")
            st.error("No se pudo descargar datos desde MT5.")
            st.stop()
        steps.append({"step": "download", "ok": True, "rows": int(len(df_raw))})
        st.write(f"✅ Datos descargados: {len(df_raw)} velas")

        df_feat = add_features(df_raw.copy()).dropna()
        if df_feat is None or len(df_feat) < 1000:
            steps.append(
                {
                    "step": "features",
                    "ok": False,
                    "rows": int(len(df_feat) if df_feat is not None else 0),
                }
            )
            status.update(label="❌ Falló cálculo de features", state="error")
            st.error(
                "No hay suficientes velas con features para entrenar (mínimo recomendado 1000)."
            )
            st.stop()
        st.session_state.df = df_feat
        steps.append({"step": "features", "ok": True, "rows": int(len(df_feat))})
        st.write(f"✅ Features calculados: {len(df_feat)} velas válidas")

        n_long_raw = (df_feat["ema_9"] > df_feat["ema_21"]).sum()
        n_short_raw = (df_feat["ema_9"] < df_feat["ema_21"]).sum()
        st.info(f"🔎 Señales brutas: Long={n_long_raw}, Short={n_short_raw}")

        model, features_cols, train_metrics, walkforward_rows = train_lightgbm(
            st.session_state.df
        )
        st.session_state.model = model
        st.session_state.features_cols = features_cols
        st.session_state.ml_train_metrics = train_metrics
        st.session_state.ml_walkforward = walkforward_rows
        steps.append(
            {
                "step": "train",
                "ok": True,
                "auc": float(train_metrics.get("auc", 0.0)),
                "cv_auc": float(train_metrics.get("cv_auc_mean", 0.0)),
                "holdout_pf": float(train_metrics.get("holdout_pf", 0.0)),
                "holdout_trades": int(train_metrics.get("holdout_trades", 0)),
            }
        )

        severe_health_after_train = False
        if (
            float(train_metrics.get("auc", 0.5)) < 0.48
            and float(train_metrics.get("cv_auc_mean", 0.0)) < 0.55
        ):
            severe_health_after_train = True
        if (
            float(train_metrics.get("holdout_pf", 0.0)) < 1.0
            and float(train_metrics.get("holdout_expectancy_pct", 0.0)) <= 0.0
        ):
            severe_health_after_train = True
        if (
            int(train_metrics.get("holdout_long_trades", 0)) == 0
            or int(train_metrics.get("holdout_short_trades", 0)) == 0
        ):
            severe_health_after_train = True

        auto_tune_applied = False
        # AUTOMÁTICO: Si hay salud roja, ejecutar Optuna automáticamente
        if severe_health_after_train:
            st.write(
                "🔁 Salud roja detectada: ejecutando OPTUNA automáticamente para encontrar mejores parámetros..."
            )

            # Ejecutar Optuna automáticamente
            try:
                optuna_result = optimize_parameters_optuna(
                    st.session_state.df,
                    st.session_state.model,
                    st.session_state.features_cols,
                    timeframe_str,
                    n_trials=50,  # Más trials para mejor búsqueda
                )

                if optuna_result and optuna_result.get("best_params"):
                    best = optuna_result["best_params"]
                    q = optuna_result.get("quality", {})

                    # Aplicar automáticamente los mejores parámetros
                    if profile_key not in st.session_state.asset_configs:
                        st.session_state.asset_configs[profile_key] = {}

                    st.session_state.asset_configs[profile_key].update(
                        {
                            "threshold": float(best.get("threshold", 0.48)),
                            "short_threshold": float(best.get("short_threshold", 0.48)),
                            "ml_min_confidence": float(
                                best.get("ml_min_confidence", 0.02)
                            ),
                            "sl_atr_mult": float(best.get("sl_atr_mult", 1.2)),
                            "tp_atr_mult": float(best.get("tp_atr_mult", 2.5)),
                            "min_adx": int(best.get("min_adx", 14)),
                            "bb_width_min": float(bb_width_min),
                            "ml_invert_signal": bool(best.get("invert_signal", False)),
                        }
                    )

                    # Actualizar session state
                    st.session_state.threshold = float(best.get("threshold", 0.48))

                    st.success(f"✅ PARÁMETROS OPTIMIZADOS AUTOMÁTICAMENTE:")
                    st.info(f"   Threshold: {best.get('threshold', 0.48):.3f}")
                    st.info(f"   ADX min: {best.get('min_adx', 14)}")
                    st.info(f"   Trades estimados: {q.get('trades', 'N/A')}")
                    st.info(f"   Profit Factor: {q.get('profit_factor', 'N/A'):.2f}")
                    st.info(f"   Win Rate: {q.get('win_rate', 'N/A'):.1f}%")

                    if best.get("invert_signal"):
                        st.warning(
                            "   ⚠️ Señal invertida aplicada (el modelo predice solo cortos)"
                        )

                    auto_tune_applied = True
                    st.session_state.optuna_last_result = optuna_result
                else:
                    st.warning("⚠️ Optuna no encontró configuración válida")
            except Exception as e:
                st.error(f"Error en optimización: {e}")
                st.write("Continuando con parámetros por defecto...")

            base_thr = float(
                train_metrics.get("adaptive_threshold", st.session_state.threshold)
            )
            base_short_thr = float(
                train_metrics.get(
                    "adaptive_short_threshold",
                    max(0.35, min(0.90, 1.0 - base_thr)),
                )
            )
            base_params = {
                "threshold": base_thr,
                "short_threshold": base_short_thr,
                "ml_min_confidence": float(ml_min_confidence),
                "sl_atr_mult": float(sl_atr_mult),
                "tp_atr_mult": float(tp_atr_mult),
                "min_adx": int(min_adx),
                "bb_width_min": float(bb_width_min),
            }
            quick_df = run_quick_parameter_sweep_fallback(
                st.session_state.df,
                st.session_state.model,
                st.session_state.features_cols,
                timeframe_str,
                base_params,
            )

            if len(quick_df) > 0:
                st.session_state.quick_sweep_result = quick_df
                if isinstance(quick_df, pd.DataFrame) and not quick_df.empty:
                    best_row = quick_df.iloc[0].to_dict()
                elif isinstance(quick_df, list) and len(quick_df) > 0:
                    first_row = quick_df[0]
                    best_row = (
                        first_row.to_dict()
                        if hasattr(first_row, "to_dict")
                        else first_row
                    )
                elif isinstance(quick_df, dict):
                    best_row = quick_df
                else:
                    best_row = None  # Manejo de error o valor por defecto

                safe_row = best_row if isinstance(best_row, dict) else {}

                cfg = current_profile_config()
                if best_row and "threshold" in safe_row:
                    cfg.update(
                        {
                            "threshold": float(safe_row["threshold"]),
                            "short_threshold": float(
                                safe_row.get("short_threshold", base_short_thr)
                            ),
                            "ml_min_confidence": float(
                                safe_row.get("ml_min_confidence", ml_min_confidence)
                            ),
                            "sl_atr_mult": float(
                                safe_row.get("sl_atr_mult", sl_atr_mult)
                            ),
                            "tp_atr_mult": float(
                                safe_row.get("tp_atr_mult", tp_atr_mult)
                            ),
                            "min_adx": int(safe_row.get("min_adx", min_adx)),
                            "bb_width_min": float(bb_width_min),
                            "ml_invert_signal": bool(
                                train_metrics.get("ml_invert_auto", False)
                            ),
                        }
                    )
                    apply_profile_config(cfg, sync_widget_state=False)

                    st.session_state.threshold = float(safe_row["threshold"])
                    ml_min_confidence = float(
                        safe_row.get("ml_min_confidence", ml_min_confidence)
                    )
                    sl_atr_mult = float(safe_row.get("sl_atr_mult", sl_atr_mult))
                    tp_atr_mult = float(safe_row.get("tp_atr_mult", tp_atr_mult))
                    min_adx = int(safe_row.get("min_adx", min_adx))
                else:
                    st.error(
                        "No se encontró 'threshold' en el mejor resultado del barrido rápido."
                    )

                steps.append(
                    {
                        "step": "auto_tune",
                        "ok": bool(best_row and "threshold" in safe_row),
                        "score": float(safe_row.get("score", 0.0)),
                        "threshold": float(safe_row["threshold"])
                        if best_row and "threshold" in safe_row
                        else None,
                        "short_threshold": float(
                            safe_row.get("short_threshold", base_short_thr)
                        ),
                        "trades": int(safe_row.get("trades", 0)),
                        "profit_factor": float(safe_row.get("profit_factor", 0.0)),
                    }
                )
                if best_row and "threshold" in safe_row:
                    st.write(
                        f"✅ Mejor escenario aplicado automáticamente | score={float(safe_row.get('score', 0.0)):.4f} | trades={int(safe_row.get('trades', 0))} | PF={float(safe_row.get('profit_factor', 0.0)):.2f}"
                    )
                else:
                    st.error(
                        "No se encontró 'threshold' en el mejor resultado del barrido rápido (steps)."
                    )

                model, features_cols, train_metrics, walkforward_rows = train_lightgbm(
                    st.session_state.df
                )
                st.session_state.model = model
                st.session_state.features_cols = features_cols
                st.session_state.ml_train_metrics = train_metrics
                st.session_state.ml_walkforward = walkforward_rows
                steps.append(
                    {
                        "step": "retrain_after_tune",
                        "ok": True,
                        "auc": float(train_metrics.get("auc", 0.0)),
                        "cv_auc": float(train_metrics.get("cv_auc_mean", 0.0)),
                        "holdout_pf": float(train_metrics.get("holdout_pf", 0.0)),
                        "holdout_trades": int(train_metrics.get("holdout_trades", 0)),
                    }
                )
                auto_tune_applied = True
            else:
                st.write(
                    "🔎 Primer barrido sin escenarios válidos. Ejecutando búsqueda flexible (relajando filtros) ..."
                )
                relaxed_params = {
                    "threshold": base_thr,
                    "short_threshold": base_short_thr,
                    "ml_min_confidence": max(0.00, float(ml_min_confidence) - 0.02),
                    "sl_atr_mult": float(sl_atr_mult),
                    "tp_atr_mult": float(tp_atr_mult),
                    "min_adx": max(10, int(min_adx) - 4),
                    "bb_width_min": min(float(bb_width_min), 0.0008),
                    "max_vol_ratio": max(float(max_vol_ratio), 4.0),
                    "session_filter_enabled": False,
                    "active_session": active_session,
                    "ml_invert_signal": bool(
                        train_metrics.get("ml_invert_auto", False)
                    ),
                }
                quick_df_relaxed = run_quick_parameter_sweep_fallback(
                    st.session_state.df,
                    st.session_state.model,
                    st.session_state.features_cols,
                    timeframe_str,
                    relaxed_params,
                )

                if len(quick_df_relaxed) > 0:
                    st.session_state.quick_sweep_result = quick_df_relaxed
                    if (
                        isinstance(quick_df_relaxed, pd.DataFrame)
                        and not quick_df_relaxed.empty
                    ):
                        best_row = quick_df_relaxed.iloc[0].to_dict()
                    elif (
                        isinstance(quick_df_relaxed, list) and len(quick_df_relaxed) > 0
                    ):
                        first_row = quick_df_relaxed[0]
                        best_row = (
                            first_row.to_dict()
                            if hasattr(first_row, "to_dict")
                            else first_row
                        )
                    elif isinstance(quick_df_relaxed, dict):
                        best_row = quick_df_relaxed
                    else:
                        best_row = None

                    if not (
                        best_row
                        and isinstance(best_row, dict)
                        and "threshold" in best_row
                    ):
                        st.warning(
                            "⚠️ Barrido flexible devolvió resultados sin umbral válido; se omite auto-aplicación."
                        )
                        steps.append(
                            {
                                "step": "auto_tune_relaxed",
                                "ok": False,
                                "reason": "invalid_best_row",
                            }
                        )
                        best_row = None

                    if not best_row:
                        model, features_cols, train_metrics, walkforward_rows = (
                            train_lightgbm(st.session_state.df)
                        )
                        st.session_state.model = model
                        st.session_state.features_cols = features_cols
                        st.session_state.ml_train_metrics = train_metrics
                        st.session_state.ml_walkforward = walkforward_rows
                        steps.append(
                            {
                                "step": "retrain_after_relaxed_tune",
                                "ok": True,
                                "auc": float(train_metrics.get("auc", 0.0)),
                                "cv_auc": float(train_metrics.get("cv_auc_mean", 0.0)),
                                "holdout_pf": float(
                                    train_metrics.get("holdout_pf", 0.0)
                                ),
                                "holdout_trades": int(
                                    train_metrics.get("holdout_trades", 0)
                                ),
                                "reason": "fallback_retrain_without_auto_apply",
                            }
                        )
                        auto_tune_applied = False
                    else:
                        cfg = current_profile_config()
                        cfg.update(
                            {
                                "threshold": float(best_row["threshold"]),
                                "short_threshold": float(
                                    best_row.get("short_threshold", base_short_thr)
                                ),
                                "ml_min_confidence": float(
                                    best_row.get("ml_min_confidence", ml_min_confidence)
                                ),
                                "sl_atr_mult": float(
                                    best_row.get("sl_atr_mult", sl_atr_mult)
                                ),
                                "tp_atr_mult": float(
                                    best_row.get("tp_atr_mult", tp_atr_mult)
                                ),
                                "min_adx": int(best_row["min_adx"]),
                                "bb_width_min": float(relaxed_params["bb_width_min"]),
                                "max_vol_ratio": float(relaxed_params["max_vol_ratio"]),
                                "session_filter_enabled": False,
                                "active_session": active_session,
                                "ml_invert_signal": bool(
                                    train_metrics.get("ml_invert_auto", False)
                                ),
                            }
                        )
                        apply_profile_config(cfg, sync_widget_state=False)

                        st.session_state.threshold = float(best_row["threshold"])
                        ml_min_confidence = float(best_row["ml_min_confidence"])
                        sl_atr_mult = float(best_row["sl_atr_mult"])
                        tp_atr_mult = float(best_row["tp_atr_mult"])
                        min_adx = int(best_row["min_adx"])

                        steps.append(
                            {
                                "step": "auto_tune_relaxed",
                                "ok": True,
                                "score": float(best_row.get("score", 0.0)),
                                "threshold": float(best_row["threshold"]),
                                "short_threshold": float(
                                    best_row.get("short_threshold", base_short_thr)
                                ),
                                "trades": int(best_row.get("trades", 0)),
                                "profit_factor": float(
                                    best_row.get("profit_factor", 0.0)
                                ),
                            }
                        )
                        st.write(
                            f"✅ Escenario flexible aplicado automáticamente | score={float(best_row.get('score', 0.0)):.4f} | trades={int(best_row.get('trades', 0))} | PF={float(best_row.get('profit_factor', 0.0)):.2f}"
                        )

                        model, features_cols, train_metrics, walkforward_rows = (
                            train_lightgbm(st.session_state.df)
                        )
                        st.session_state.model = model
                        st.session_state.features_cols = features_cols
                        st.session_state.ml_train_metrics = train_metrics
                        st.session_state.ml_walkforward = walkforward_rows
                        steps.append(
                            {
                                "step": "retrain_after_relaxed_tune",
                                "ok": True,
                                "auc": float(train_metrics.get("auc", 0.0)),
                                "cv_auc": float(train_metrics.get("cv_auc_mean", 0.0)),
                                "holdout_pf": float(
                                    train_metrics.get("holdout_pf", 0.0)
                                ),
                                "holdout_trades": int(
                                    train_metrics.get("holdout_trades", 0)
                                ),
                            }
                        )
                        auto_tune_applied = True
                else:
                    steps.append(
                        {
                            "step": "auto_tune",
                            "ok": False,
                            "reason": "no_valid_scenarios",
                        }
                    )
                    steps.append(
                        {
                            "step": "auto_tune_relaxed",
                            "ok": False,
                            "reason": "no_valid_scenarios",
                        }
                    )
                    st.warning(
                        "⚠️ Auto-ajuste no encontró escenarios válidos ni en modo flexible."
                    )
                    # Mostrar barrido flexible de parámetros probados
                    sweep_results = run_quick_parameter_health_scan(
                        st.session_state.df,
                        st.session_state.model,
                        st.session_state.features_cols,
                        timeframe_str,
                        relaxed_params,
                    )
                    if (
                        sweep_results
                        and isinstance(sweep_results, dict)
                        and sweep_results.get("suggestions")
                    ):
                        st.write("🔎 Barrido flexible de parámetros probados:")
                        st.table(
                            [
                                {
                                    "min_adx": r["min_adx"],
                                    "max_vol_ratio": r["max_vol_ratio"],
                                    "threshold": r["threshold"],
                                    "Long": r["n_long"],
                                    "Short": r["n_short"],
                                }
                                for r in sweep_results["suggestions"]
                            ]
                        )

        if profile_key not in st.session_state.asset_configs:
            st.session_state.asset_configs[profile_key] = {}
        profile_updates = {
            "ml_invert_signal": bool(train_metrics.get("ml_invert_auto", False)),
        }
        if train_metrics.get("adaptive_found", False):
            profile_updates.update(
                {
                    "threshold": float(train_metrics["adaptive_threshold"]),
                    "short_threshold": float(train_metrics["adaptive_short_threshold"]),
                }
            )
            st.session_state.threshold = float(train_metrics["adaptive_threshold"])
        st.session_state.asset_configs[profile_key].update(profile_updates)

        final_health = summarize_pipeline_health(train_metrics)

        elapsed = time.perf_counter() - t0
        st.session_state.auto_pipeline_last_result = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "profile": profile_key,
            "elapsed_sec": float(elapsed),
            "steps": steps,
            "metrics": {
                "auc": float(train_metrics.get("auc", 0.0)),
                "cv_auc": float(train_metrics.get("cv_auc_mean", 0.0)),
                "holdout_pf": float(train_metrics.get("holdout_pf", 0.0)),
                "holdout_trades": int(train_metrics.get("holdout_trades", 0)),
                "target_mode": str(train_metrics.get("target_mode", "N/A")),
                "target_positive_rate": float(
                    train_metrics.get("target_positive_rate", 0.0)
                ),
                "adaptive_found": bool(train_metrics.get("adaptive_found", False)),
                "ml_invert_auto": bool(train_metrics.get("ml_invert_auto", False)),
                "auto_tune_applied": bool(auto_tune_applied),
                "holdout_long_trades": int(train_metrics.get("holdout_long_trades", 0)),
                "holdout_short_trades": int(
                    train_metrics.get("holdout_short_trades", 0)
                ),
                "health_status": str(final_health.get("status", "RED")),
                "health_label": str(final_health.get("label", "No operable")),
                "health_operable": bool(final_health.get("operable", False)),
                "health_reasons": list(final_health.get("reasons", [])),
            },
        }

        st.success(
            f"✅ Pipeline completado en {elapsed:.1f}s | AUC={train_metrics.get('auc', 0.0):.3f} | CV AUC={train_metrics.get('cv_auc_mean', 0.0):.3f} | PF={train_metrics.get('holdout_pf', 0.0):.2f}"
            + (" | Auto-ajuste aplicado" if auto_tune_applied else "")
        )

        health_icon = (
            "🟢"
            if final_health["status"] == "GREEN"
            else "🟡"
            if final_health["status"] == "YELLOW"
            else "🔴"
        )
        health_msg = (
            f"{health_icon} Salud final del pipeline: {final_health['label']} | "
            f"L={int(train_metrics.get('holdout_long_trades', 0))} / S={int(train_metrics.get('holdout_short_trades', 0))} | "
            f"PF={float(train_metrics.get('holdout_pf', 0.0)):.2f}"
        )
        if final_health["status"] == "GREEN":
            st.success(health_msg)
        elif final_health["status"] == "YELLOW":
            st.warning(health_msg)
        else:
            st.error(health_msg)

        for reason in final_health.get("reasons", []):
            st.caption(f"- {reason}")

        status.update(label="✅ Pipeline automático completado", state="complete")

if st.session_state.auto_pipeline_last_result is not None:
    with st.expander("📦 Resumen agrupado del pipeline automático", expanded=False):
        p = st.session_state.auto_pipeline_last_result
        m = p.get("metrics", {})
        st.info(
            f"{p.get('timestamp', 'N/A')} | Perfil: {p.get('profile', 'N/A')} | Tiempo: {p.get('elapsed_sec', 0.0):.1f}s"
        )
        st.write(
            f"AUC: {m.get('auc', 0.0):.3f} | CV AUC: {m.get('cv_auc', 0.0):.3f} | Holdout PF: {m.get('holdout_pf', 0.0):.2f} | "
            f"Trades: {m.get('holdout_trades', 0)} | Target: {m.get('target_mode', 'N/A')} ({m.get('target_positive_rate', 0.0):.2%})"
        )
        st.write(
            f"Adaptive thresholds: {'Sí' if m.get('adaptive_found', False) else 'No'} | ML invert auto: {'Sí' if m.get('ml_invert_auto', False) else 'No'}"
        )
        st.write(
            f"Auto-ajuste post-entrenamiento: {'Sí' if m.get('auto_tune_applied', False) else 'No'}"
        )
        health_icon = (
            "🟢"
            if m.get("health_status", "RED") == "GREEN"
            else "🟡"
            if m.get("health_status", "RED") == "YELLOW"
            else "🔴"
        )
        st.write(
            f"Salud final: {health_icon} {m.get('health_label', 'No operable')} | "
            f"Operable: {'Sí' if m.get('health_operable', False) else 'No'} | "
            f"Cobertura L/S: {m.get('holdout_long_trades', 0)}/{m.get('holdout_short_trades', 0)}"
        )
        for reason in m.get("health_reasons", []):
            st.caption(f"- {reason}")
        steps_df = pd.DataFrame(p.get("steps", []))
        if not steps_df.empty:
            st.dataframe(steps_df, use_container_width=True)


with st.expander("⚙️ Acciones manuales avanzadas", expanded=False):
    st.caption(
        "Normalmente no necesitas estos botones: el pipeline 1-click ya descarga, calcula y entrena."
    )
    colTrain, colLoad = st.columns(2)
    with colTrain:
        if st.session_state.df is not None and st.button("Entrenar modelo ML"):
            with st.status("🤖 Entrenando modelo ML...", expanded=True) as status:
                model, features_cols, train_metrics, walkforward_rows = train_lightgbm(
                    st.session_state.df
                )
                st.session_state.model = model
                st.session_state.features_cols = features_cols
                st.session_state.ml_train_metrics = train_metrics
                st.session_state.ml_walkforward = walkforward_rows
                st.write(f"✅ Accuracy test: {train_metrics['accuracy']:.2%}")
                st.write(f"✅ AUC test: {train_metrics['auc']:.3f}")
                st.write(f"✅ Brier score: {train_metrics['brier']:.5f}")
                st.write(
                    f"✅ Precision/Recall: {train_metrics['precision']:.2%} / {train_metrics['recall']:.2%}"
                )
                st.write(
                    f"✅ CV temporal AUC: {train_metrics['cv_auc_mean']:.3f} ± {train_metrics['cv_auc_std']:.3f}"
                )
                st.write(
                    f"✅ Holdout trading proxy -> Trades: {train_metrics['holdout_trades']} | Expectancy: {train_metrics['holdout_expectancy_pct']:.3f}% | PF: {train_metrics['holdout_pf']:.2f}"
                )
                st.write(
                    f"🧭 Target mode: {train_metrics.get('target_mode', 'threshold')} | Positivos: {train_metrics.get('target_positive_rate', 0.0):.2%}"
                )
                if train_metrics.get("adaptive_found", False):
                    st.write(
                        f"🧠 Adaptive thresholds -> LONG: {train_metrics['adaptive_threshold']:.2f} | SHORT: {train_metrics['adaptive_short_threshold']:.2f} | "
                        f"Trades: {train_metrics['adaptive_trades']} (L:{train_metrics['adaptive_long_trades']} / S:{train_metrics['adaptive_short_trades']}) | "
                        f"PF: {train_metrics['adaptive_pf']:.2f}"
                    )
                if train_metrics.get("ml_invert_auto", False):
                    st.warning(
                        "⚠️ Modelo detectado como invertido en holdout. Se activará inversión ML automáticamente para este perfil."
                    )
                st.write(f"✅ Features seleccionados (top-20): {len(features_cols)}")
                st.write(f"📝 Top-5: {', '.join(features_cols[:5])}")

                if profile_key not in st.session_state.asset_configs:
                    st.session_state.asset_configs[profile_key] = {}
                profile_updates = {
                    "ml_invert_signal": bool(
                        train_metrics.get("ml_invert_auto", False)
                    ),
                }
                if train_metrics.get("adaptive_found", False):
                    profile_updates.update(
                        {
                            "threshold": float(train_metrics["adaptive_threshold"]),
                            "short_threshold": float(
                                train_metrics["adaptive_short_threshold"]
                            ),
                        }
                    )
                st.session_state.asset_configs[profile_key].update(profile_updates)

                if train_metrics.get("adaptive_found", False):
                    st.session_state.threshold = float(
                        train_metrics["adaptive_threshold"]
                    )
                    st.session_state.last_applied_scenario = {
                        "profile": profile_key,
                        "timestamp": datetime.now(timezone.utc).strftime(
                            "%Y-%m-%d %H:%M:%S UTC"
                        ),
                        "threshold": float(train_metrics["adaptive_threshold"]),
                        "short_threshold": float(
                            train_metrics["adaptive_short_threshold"]
                        ),
                        "ml_min_confidence": float(ml_min_confidence),
                        "sl_atr_mult": float(sl_atr_mult),
                        "tp_atr_mult": float(tp_atr_mult),
                        "min_adx": int(min_adx),
                        "score": float(train_metrics.get("adaptive_score", 0.0)),
                        "trades": int(train_metrics.get("adaptive_trades", 0)),
                        "pf": float(train_metrics.get("adaptive_pf", 0.0)),
                    }
                    st.info(
                        "✅ Umbrales adaptativos aplicados automáticamente al perfil activo."
                    )
                status.update(
                    label=f"✅ Modelo entrenado (AUC: {train_metrics['auc']:.3f})",
                    state="complete",
                )

                if walkforward_rows:
                    st.write("📈 Walk-forward (por fold):")
                    st.dataframe(
                        pd.DataFrame(walkforward_rows), use_container_width=True
                    )

    with colLoad:
        if st.button("Cargar modelo ML"):
            with st.spinner("📂 Cargando modelo guardado..."):
                try:
                    st.session_state.model = joblib.load("hybrid_model.pkl")
                    st.session_state.features_cols = joblib.load("hybrid_features.pkl")
                    st.success(
                        f"✅ Modelo cargado con {len(st.session_state.features_cols)} features"
                    )
                except Exception as e:
                    st.error(f"❌ No se encontró el modelo/features: {str(e)}")


def run_quick_parameter_sweep(df, model, features_cols, timeframe, base_params):
    df_eval = df.copy().dropna().copy()
    if len(df_eval) > 30000:
        df_eval = df_eval.tail(30000).copy()

    symbol_name = st.session_state.get("symbol", "EURUSD")
    horizon, _, _, _, _ = target_setup_for_symbol(symbol_name, timeframe)
    df_eval["future_ret_h"] = df_eval["close"].shift(-horizon) / df_eval["close"] - 1.0
    df_eval = df_eval.dropna()

    X_eval = df_eval[features_cols].fillna(0.0)
    proba = model.predict_proba(X_eval)[:, 1]
    if ml_invert_signal:
        proba = 1.0 - proba
    future_ret = df_eval["future_ret_h"].values
    atr_ratio = df_eval["atr_ratio"].values
    adx_vals = df_eval["adx"].values
    tech_long = df_eval["ema_9"].values > df_eval["ema_21"].values
    tech_short = df_eval["ema_9"].values < df_eval["ema_21"].values
    base_filter = (
        (df_eval["volatility_ratio"].values <= max_vol_ratio)
        & (df_eval["bb_width"].values >= bb_width_min)
        & (
            (df_eval["bb_position"].values <= 0.35)
            | (df_eval["bb_position"].values >= 0.65)
        )
    )
    if session_filter_enabled:
        if active_session == "London":
            base_filter &= df_eval["is_london"].values == 1
        elif active_session == "NY":
            base_filter &= df_eval["is_ny"].values == 1

    thr0 = float(base_params["threshold"])
    short_thr0 = float(
        base_params.get("short_threshold", max(0.30, min(0.90, 1.0 - thr0)))
    )
    conf0 = float(base_params["ml_min_confidence"])
    sl0 = float(base_params["sl_atr_mult"])
    tp0 = float(base_params["tp_atr_mult"])
    adx0 = int(base_params["min_adx"])

    thr_candidates = sorted(
        {
            max(0.40, min(0.70, thr0 - 0.01)),
            max(0.40, min(0.70, thr0)),
            max(0.40, min(0.70, thr0 + 0.01)),
        }
    )
    conf_candidates = sorted(
        {
            max(0.00, min(0.20, conf0 - 0.01)),
            max(0.00, min(0.20, conf0)),
            max(0.00, min(0.20, conf0 + 0.01)),
        }
    )
    short_thr_candidates = sorted(
        {
            max(0.30, min(0.90, short_thr0 - 0.01)),
            max(0.30, min(0.90, short_thr0)),
            max(0.30, min(0.90, short_thr0 + 0.01)),
        }
    )
    sl_candidates = sorted(
        {
            max(0.8, min(3.5, sl0 * 0.9)),
            max(0.8, min(3.5, sl0)),
            max(0.8, min(3.5, sl0 * 1.1)),
        }
    )
    tp_candidates = sorted(
        {
            max(1.2, min(6.0, tp0 * 0.9)),
            max(1.2, min(6.0, tp0)),
            max(1.2, min(6.0, tp0 * 1.1)),
        }
    )
    adx_candidates = sorted({max(10, adx0 - 2), adx0, min(35, adx0 + 2)})

    rows = []
    for thr in thr_candidates:
        for short_thr in short_thr_candidates:
            for conf in conf_candidates:
                for sl in sl_candidates:
                    for tp in tp_candidates:
                        for min_adx_trial in adx_candidates:
                            q = evaluate_signal_quality(
                                proba,
                                future_ret,
                                atr_ratio,
                                adx_vals,
                                thr,
                                conf,
                                sl,
                                tp,
                                min_adx_trial,
                                tech_long=tech_long,
                                tech_short=tech_short,
                                base_filter=base_filter,
                                short_threshold=short_thr,
                            )
                            if q["trades"] < 10:
                                continue
                            score = (
                                q["expectancy_pct"]
                                + (q["profit_factor"] - 1.0) * 0.25
                                + (q["win_rate"] - 50.0) * 0.02
                                + min(0.5, q["trades"] / 1000.0)
                            )
                            rows.append(
                                {
                                    "score": float(score),
                                    "threshold": float(thr),
                                    "short_threshold": float(short_thr),
                                    "ml_min_confidence": float(conf),
                                    "sl_atr_mult": float(sl),
                                    "tp_atr_mult": float(tp),
                                    "min_adx": int(min_adx_trial),
                                    "trades": int(q["trades"]),
                                    "expectancy_pct": float(q["expectancy_pct"]),
                                    "profit_factor": float(q["profit_factor"]),
                                    "win_rate": float(q["win_rate"]),
                                }
                            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("score", ascending=False).head(20)


def run_pre_autocalibration(df, model, features_cols, timeframe, base_params):
    df_cal = df.copy().dropna().copy()
    if len(df_cal) > 45000:
        df_cal = df_cal.tail(45000).copy()

    symbol_name = st.session_state.get("symbol", "EURUSD")
    horizon, _, _, _, _ = target_setup_for_symbol(symbol_name, timeframe)
    df_cal["future_ret_h"] = df_cal["close"].shift(-horizon) / df_cal["close"] - 1.0
    df_cal = df_cal.dropna()
    if len(df_cal) < 1500:
        return {"found": False, "reason": "Pocos datos para autocalibrar"}

    X = df_cal[features_cols].fillna(0.0)
    proba = model.predict_proba(X)[:, 1]
    if bool(base_params.get("ml_invert_signal", False)):
        proba = 1.0 - proba

    future_ret = df_cal["future_ret_h"].values
    atr_ratio = df_cal["atr_ratio"].values
    adx_vals = df_cal["adx"].values
    tech_long = df_cal["ema_9"].values > df_cal["ema_21"].values
    tech_short = df_cal["ema_9"].values < df_cal["ema_21"].values

    base_filter = (
        (df_cal["volatility_ratio"].values <= max_vol_ratio)
        & (df_cal["bb_width"].values >= bb_width_min)
        & (
            (df_cal["bb_position"].values <= 0.35)
            | (df_cal["bb_position"].values >= 0.65)
        )
    )
    if session_filter_enabled:
        if active_session == "London":
            base_filter &= df_cal["is_london"].values == 1
        elif active_session == "NY":
            base_filter &= df_cal["is_ny"].values == 1

    conf0 = float(base_params.get("ml_min_confidence", 0.02))
    adx0 = int(base_params.get("min_adx", 18))
    sl0 = float(base_params.get("sl_atr_mult", 1.2))
    tp0 = float(base_params.get("tp_atr_mult", 2.4))

    conf_candidates = sorted(
        {
            max(0.00, min(0.20, conf0 - 0.02)),
            max(0.00, min(0.20, conf0 - 0.01)),
            max(0.00, min(0.20, conf0)),
            max(0.00, min(0.20, conf0 + 0.01)),
            max(0.00, min(0.20, conf0 + 0.02)),
        }
    )
    adx_candidates = sorted(
        {
            max(10, adx0 - 4),
            max(10, adx0 - 2),
            adx0,
            min(35, adx0 + 2),
            min(35, adx0 + 4),
        }
    )

    best = None
    best_score = -1e9

    for conf in conf_candidates:
        for adx_trial in adx_candidates:
            adapt = find_adaptive_thresholds(
                proba,
                future_ret,
                atr_ratio,
                adx_vals,
                min_conf=conf,
                sl_mult=sl0,
                tp_mult=tp0,
                min_adx=adx_trial,
                tech_long=tech_long,
                tech_short=tech_short,
                base_filter=base_filter,
                ml_invert=False,
            )
            if not adapt.get("found", False):
                continue

            q = evaluate_signal_quality(
                proba,
                future_ret,
                atr_ratio,
                adx_vals,
                threshold=float(adapt["threshold"]),
                min_conf=conf,
                sl_mult=sl0,
                tp_mult=tp0,
                min_adx=adx_trial,
                tech_long=tech_long,
                tech_short=tech_short,
                base_filter=base_filter,
                short_threshold=float(adapt["short_threshold"]),
            )

            trades = int(q.get("trades", 0))
            long_trades = int(q.get("long_trades", 0))
            short_trades = int(q.get("short_trades", 0))
            if trades < 180 or long_trades < 35 or short_trades < 35:
                continue

            side_balance = min(long_trades, short_trades) / max(
                long_trades, short_trades
            )
            score = (
                float(q["expectancy_pct"])
                + (float(q["profit_factor"]) - 1.0) * 0.40
                + min(0.8, trades / 2000.0)
                + side_balance * 0.25
            )

            if score > best_score:
                best_score = score
                best = {
                    "found": True,
                    "score": float(score),
                    "threshold": float(adapt["threshold"]),
                    "short_threshold": float(adapt["short_threshold"]),
                    "ml_min_confidence": float(conf),
                    "min_adx": int(adx_trial),
                    "sl_atr_mult": float(sl0),
                    "tp_atr_mult": float(tp0),
                    "trades": trades,
                    "long_trades": long_trades,
                    "short_trades": short_trades,
                    "expectancy_pct": float(q["expectancy_pct"]),
                    "profit_factor": float(q["profit_factor"]),
                    "win_rate": float(q["win_rate"]),
                }

    if best is None:
        return {
            "found": False,
            "reason": "No se encontró calibración robusta (L/S balanceados)",
        }
    return best


def assess_model_health(train_metrics, last_precalibration=None):
    if not isinstance(train_metrics, dict):
        return {
            "status": "RED",
            "label": "Sin entrenamiento",
            "operable": False,
            "reasons": ["No hay métricas ML cargadas"],
        }

    reasons = []
    test_auc = float(train_metrics.get("auc", 0.5))
    cv_auc = float(train_metrics.get("cv_auc_mean", 0.0))
    holdout_pf = float(train_metrics.get("holdout_pf", 0.0))
    holdout_exp = float(train_metrics.get("holdout_expectancy_pct", 0.0))
    l_trades = int(train_metrics.get("holdout_long_trades", 0))
    s_trades = int(train_metrics.get("holdout_short_trades", 0))
    adaptive_found = bool(train_metrics.get("adaptive_found", False))

    severe = False
    caution = False

    if test_auc < 0.48 and cv_auc < 0.55:
        severe = True
        reasons.append(f"AUC bajo (test={test_auc:.3f}, cv={cv_auc:.3f})")

    if holdout_pf < 1.0 and holdout_exp <= 0.0:
        severe = True
        reasons.append(f"Holdout débil (PF={holdout_pf:.2f}, Exp={holdout_exp:.3f}%)")

    if not adaptive_found:
        caution = True
        reasons.append("Sin umbrales adaptativos robustos")

    if l_trades == 0 or s_trades == 0:
        severe = True
        reasons.append(f"Lado sin cobertura (L={l_trades}, S={s_trades})")
    elif min(l_trades, s_trades) < 30:
        caution = True
        reasons.append(f"Desbalance de lados (L={l_trades}, S={s_trades})")

    if isinstance(last_precalibration, dict) and not last_precalibration.get(
        "found", True
    ):
        caution = True
        reasons.append("Última autocalibración previa no robusta")

    if severe:
        return {
            "status": "RED",
            "label": "No operable",
            "operable": False,
            "reasons": reasons,
        }
    if caution:
        return {
            "status": "YELLOW",
            "label": "Operable con cautela",
            "operable": True,
            "reasons": reasons,
        }
    return {
        "status": "GREEN",
        "label": "Operable",
        "operable": True,
        "reasons": ["Métricas consistentes en train/holdout y cobertura L/S estable"],
    }


def evaluate_production_live_readiness(
    backtest_metrics,
    symbol_name,
    timeframe_name,
    require_wf=True,
    min_wf_pf=1.10,
    min_wf_folds=2,
    internal_test_result=None,
    require_internal_test=False,
    min_reliability_score=80.0,
):
    reasons = []
    wf_pf = 0.0
    wf_folds = 0
    source = "N/A"
    reliability_score = 0.0

    if isinstance(internal_test_result, dict):
        total_t = int(internal_test_result.get("total", 0) or 0)
        passed_t = int(internal_test_result.get("passed", 0) or 0)
        reliability_score = (passed_t / total_t) * 100.0 if total_t > 0 else 0.0

    if require_internal_test:
        if not isinstance(internal_test_result, dict):
            reasons.append(
                "Se requiere test interno ejecutado para LIVE en producción."
            )
        elif reliability_score < float(min_reliability_score):
            reasons.append(
                f"Score confiabilidad test interno insuficiente ({reliability_score:.1f} < {float(min_reliability_score):.1f})."
            )

    if not isinstance(backtest_metrics, dict):
        reasons.append("No hay backtest reciente para validar producción.")
        return {
            "ready": False,
            "status": "RED",
            "label": "No listo",
            "reasons": reasons,
            "wf_pf": wf_pf,
            "wf_folds": wf_folds,
            "source": source,
            "reliability_score": float(reliability_score),
        }

    if str(backtest_metrics.get("symbol", "")) != str(symbol_name) or str(
        backtest_metrics.get("timeframe", "")
    ) != str(timeframe_name):
        reasons.append(
            "El último backtest no coincide con el símbolo/timeframe activos."
        )

    gate_info = backtest_metrics.get("multiagent_gate", {})
    source = str(gate_info.get("source", "N/A"))
    wf_pf = float(gate_info.get("val_profit_factor", 0.0) or 0.0)
    wf_folds = int(gate_info.get("folds", 0) or 0)

    if require_wf and source != "walkforward":
        reasons.append("Se requiere compuerta proveniente de Walk-Forward.")
    if wf_pf < float(min_wf_pf):
        reasons.append(
            f"PF Walk-Forward insuficiente ({wf_pf:.2f} < {float(min_wf_pf):.2f})."
        )
    if wf_folds < int(min_wf_folds):
        reasons.append(
            f"Folds Walk-Forward insuficientes ({wf_folds} < {int(min_wf_folds)})."
        )

    if reasons:
        return {
            "ready": False,
            "status": "RED",
            "label": "No listo",
            "reasons": reasons,
            "wf_pf": wf_pf,
            "wf_folds": wf_folds,
            "source": source,
            "reliability_score": float(reliability_score),
        }

    return {
        "ready": True,
        "status": "GREEN",
        "label": "Listo para LIVE",
        "reasons": [],
        "wf_pf": wf_pf,
        "wf_folds": wf_folds,
        "source": source,
        "reliability_score": float(reliability_score),
    }


def run_internal_safety_selftest(symbol_name, timeframe_name):
    rows = []

    def _record(name, expected, got, passed, detail=""):
        rows.append(
            {
                "test": str(name),
                "expected": str(expected),
                "got": str(got),
                "passed": bool(passed),
                "detail": str(detail),
            }
        )

    # Caso 1: sin métricas de entrenamiento -> RED
    h1 = assess_model_health(None, None)
    _record(
        "health_without_training",
        "RED",
        h1.get("status", "N/A"),
        h1.get("status") == "RED",
        "Sin entrenamiento debe bloquear operación",
    )

    # Caso 2: producción sin backtest -> no listo
    p1 = evaluate_production_live_readiness(
        None,
        symbol_name,
        timeframe_name,
        require_wf=True,
        min_wf_pf=1.10,
        min_wf_folds=2,
    )
    _record(
        "production_without_backtest",
        "not_ready",
        "ready" if p1.get("ready", False) else "not_ready",
        not p1.get("ready", False),
        "; ".join(p1.get("reasons", [])),
    )

    # Caso 3: WF válido -> listo
    metrics_ok = {
        "symbol": symbol_name,
        "timeframe": timeframe_name,
        "multiagent_gate": {
            "source": "walkforward",
            "val_profit_factor": 1.25,
            "folds": 3,
        },
    }
    p2 = evaluate_production_live_readiness(
        metrics_ok,
        symbol_name,
        timeframe_name,
        require_wf=True,
        min_wf_pf=1.10,
        min_wf_folds=2,
    )
    _record(
        "production_wf_valid",
        "ready",
        "ready" if p2.get("ready", False) else "not_ready",
        p2.get("ready", False),
        "Debe permitir LIVE con WF robusto",
    )

    # Caso 4: símbolo distinto -> no listo
    metrics_wrong_symbol = {
        "symbol": "XAUUSD",
        "timeframe": timeframe_name,
        "multiagent_gate": {
            "source": "walkforward",
            "val_profit_factor": 1.40,
            "folds": 3,
        },
    }
    p3 = evaluate_production_live_readiness(
        metrics_wrong_symbol,
        symbol_name,
        timeframe_name,
        require_wf=True,
        min_wf_pf=1.10,
        min_wf_folds=2,
    )
    _record(
        "production_wrong_symbol",
        "not_ready",
        "ready" if p3.get("ready", False) else "not_ready",
        not p3.get("ready", False),
        "Debe exigir backtest del perfil activo",
    )

    # Caso 5: fuente in-sample con require_wf -> no listo
    metrics_insample = {
        "symbol": symbol_name,
        "timeframe": timeframe_name,
        "multiagent_gate": {
            "source": "in_sample",
            "val_profit_factor": 1.30,
            "folds": 0,
        },
    }
    p4 = evaluate_production_live_readiness(
        metrics_insample,
        symbol_name,
        timeframe_name,
        require_wf=True,
        min_wf_pf=1.10,
        min_wf_folds=2,
    )
    _record(
        "production_requires_wf",
        "not_ready",
        "ready" if p4.get("ready", False) else "not_ready",
        not p4.get("ready", False),
        "No debe aceptar compuerta in-sample cuando require_wf=True",
    )

    # Caso 6: PF/Folds bajos -> no listo
    metrics_low_quality = {
        "symbol": symbol_name,
        "timeframe": timeframe_name,
        "multiagent_gate": {
            "source": "walkforward",
            "val_profit_factor": 0.95,
            "folds": 1,
        },
    }
    p5 = evaluate_production_live_readiness(
        metrics_low_quality,
        symbol_name,
        timeframe_name,
        require_wf=True,
        min_wf_pf=1.10,
        min_wf_folds=2,
    )
    _record(
        "production_low_pf_or_folds",
        "not_ready",
        "ready" if p5.get("ready", False) else "not_ready",
        not p5.get("ready", False),
        "Debe bloquear LIVE por calidad WF insuficiente",
    )

    total = len(rows)
    passed = int(sum(1 for r in rows if r["passed"]))
    failed = int(total - passed)
    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total": total,
        "passed": passed,
        "failed": failed,
        "reliability_score": float((passed / total) * 100.0 if total > 0 else 0.0),
        "rows": rows,
    }


def export_internal_test_result(
    result, symbol_name, timeframe_name, export_dir="exports"
):
    if not isinstance(result, dict):
        return None
    rows = result.get("rows", [])
    if not rows:
        return None

    df_rows = pd.DataFrame(rows).copy()
    df_rows["run_timestamp"] = result.get("timestamp", "N/A")
    df_rows["symbol"] = symbol_name
    df_rows["timeframe"] = timeframe_name
    df_rows["passed_total"] = int(result.get("passed", 0))
    df_rows["tests_total"] = int(result.get("total", 0))

    out_dir = Path(export_dir)
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = out_dir / f"internal_test_{symbol_name}_{timeframe_name}_{ts}.csv"
    df_rows.to_csv(file_path, index=False)
    return str(file_path)


def build_recovery_overrides(symbol_name, tf_name):
    symbol_upper = str(symbol_name).upper()
    is_crypto = "BTC" in symbol_upper or "ETH" in symbol_upper or "XBT" in symbol_upper

    if is_crypto:
        base = {
            "min_adx": 20,
            "max_vol_ratio": 3.0,
            "bb_width_min": 0.0020,
            "sl_atr_mult": 1.8,
            "tp_atr_mult": 3.4,
            "risk_per_trade": 0.30,
            "threshold": 0.55,
            "short_threshold": 0.45,
            "ml_min_confidence": 0.05,
            "confluence_min": 3,
            "max_positions": 3,
        }
    elif tf_name in ["M1", "M5", "M15"]:
        base = {
            "min_adx": 22,
            "max_vol_ratio": 3.0,
            "bb_width_min": 0.0018,
            "sl_atr_mult": 1.3,
            "tp_atr_mult": 2.8,
            "risk_per_trade": 0.30,
            "threshold": 0.55,
            "short_threshold": 0.45,
            "ml_min_confidence": 0.04,
            "confluence_min": 3,
            "max_positions": 3,
        }
    else:
        base = {
            "min_adx": 24,
            "max_vol_ratio": 3.0,
            "bb_width_min": 0.0016,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 3.2,
            "risk_per_trade": 0.35,
            "threshold": 0.54,
            "short_threshold": 0.46,
            "ml_min_confidence": 0.04,
            "confluence_min": 3,
            "max_positions": 3,
        }

    base.update(
        {
            "pre_autocalibrate": True,
            "strict_autocalibration": True,
            "health_block_red": True,
            "auto_recovery_on_red": True,
            "trailing_enabled": True,
            "trailing_mult": 1.0,
        }
    )
    return base


st.subheader("Optimización inteligente (Optuna)")
if (
    st.session_state.df is not None
    and st.session_state.model is not None
    and st.session_state.features_cols is not None
):
    optuna_trials = st.slider(
        "Nº trials de optimización",
        min_value=10,
        max_value=100,
        value=30,
        step=5,
        key=f"optuna_trials_{profile_key}",
    )

    if st.button("⚡ Optimizar parámetros para rentabilidad"):
        with st.status(
            "🔎 Ejecutando Optuna sobre datos históricos...", expanded=True
        ) as status:
            result = optimize_parameters_optuna(
                st.session_state.df,
                st.session_state.model,
                st.session_state.features_cols,
                timeframe_str,
                n_trials=optuna_trials,
            )
            st.session_state.optuna_last_result = result

            best = result["best_params"]
            st.session_state.threshold = float(best["threshold"])

            if profile_key not in st.session_state.asset_configs:
                st.session_state.asset_configs[profile_key] = {}
            st.session_state.asset_configs[profile_key].update(
                {
                    "threshold": float(best["threshold"]),
                    "short_threshold": float(
                        best.get(
                            "short_threshold",
                            max(0.30, min(0.90, 1.0 - best["threshold"])),
                        )
                    ),
                    "ml_min_confidence": float(best["ml_min_confidence"]),
                    "sl_atr_mult": float(best["sl_atr_mult"]),
                    "tp_atr_mult": float(best["tp_atr_mult"]),
                    "min_adx": int(best["min_adx"]),
                    "bb_width_min": float(bb_width_min),
                    "ml_invert_signal": bool(best.get("invert_signal", False)),
                }
            )

            q = result["quality"]
            if (
                float(result.get("best_score", -10.0)) <= -9.0
                or int(q.get("trades", 0)) == 0
            ):
                st.warning(
                    "⚠️ Optuna no encontró escenarios válidos (trades insuficientes o filtros muy estrictos). "
                    "Prueba bajar `BB width mínimo`, `min_adx` o `ml_min_confidence` y vuelve a ejecutar el barrido rápido/diagnóstico."
                )
            else:
                st.write(
                    f"✅ Mejor score: {result['best_score']:.4f} | Trades: {q['trades']} | Expectancy: {q['expectancy_pct']:.3f}% | PF: {q['profit_factor']:.2f} | WinRate: {q['win_rate']:.1f}%"
                )
            status.update(label="✅ Optimización completada", state="complete")
            st.rerun()

if st.session_state.optuna_last_result is not None:
    with st.expander("📌 Último resultado de Optuna", expanded=False):
        res = st.session_state.optuna_last_result
        bp = res.get("best_params", {})
        st.write(
            f"Trials: {res.get('trials', 0)} | Best score: {res.get('best_score', 0.0):.4f}"
        )
        if float(res.get("best_score", -10.0)) <= -9.0:
            st.warning(
                "No hubo configuración rentable válida en esta corrida. "
                "Usa `🩺 Diagnóstico 0 trades` y reduce filtros de entrada antes de reintentar."
            )
        if bp:
            st.dataframe(pd.DataFrame([bp]), use_container_width=True)
        if "quality" in res:
            st.dataframe(pd.DataFrame([res["quality"]]), use_container_width=True)

st.subheader("Pruebas rápidas de parámetros")
if (
    st.session_state.df is not None
    and st.session_state.model is not None
    and st.session_state.features_cols is not None
):
    if st.button("🧪 Ejecutar barrido rápido de escenarios"):
        with st.status(
            "🔍 Probando combinaciones alrededor de tus parámetros actuales...",
            expanded=True,
        ) as status:
            base_params = {
                "threshold": ml_threshold,
                "short_threshold": effective_short_threshold,
                "ml_min_confidence": ml_min_confidence,
                "sl_atr_mult": sl_atr_mult,
                "tp_atr_mult": tp_atr_mult,
                "min_adx": min_adx,
                "bb_width_min": bb_width_min,
            }
            sweep_df = run_quick_parameter_sweep(
                st.session_state.df,
                st.session_state.model,
                st.session_state.features_cols,
                timeframe_str,
                base_params,
            )
            st.session_state.quick_sweep_result = (
                sweep_df.to_dict("records") if len(sweep_df) > 0 else []
            )
            status.update(label="✅ Barrido rápido completado", state="complete")
            st.rerun()

_quick_sweep_result = st.session_state.quick_sweep_result
if _quick_sweep_result is not None and (
    not isinstance(_quick_sweep_result, pd.DataFrame) or not _quick_sweep_result.empty
):
    with st.expander("📊 Top escenarios (barrido rápido)", expanded=False):
        # Normalizar distintos formatos posibles de `quick_sweep_result`
        _q = _quick_sweep_result
        if isinstance(_q, pd.DataFrame):
            quick_df = _q.copy()
        elif isinstance(_q, pd.Series):
            quick_df = pd.DataFrame([_q.to_dict()])
        elif isinstance(_q, list):
            if len(_q) == 0:
                quick_df = pd.DataFrame()
            elif all(isinstance(item, dict) for item in _q):
                quick_df = pd.DataFrame(_q)
            else:
                normalized_rows = []
                for item in _q:
                    if isinstance(item, pd.Series):
                        normalized_rows.append(item.to_dict())
                    elif isinstance(item, dict):
                        normalized_rows.append(item)
                    else:
                        normalized_rows.append({"value": item})
                quick_df = pd.DataFrame(normalized_rows)
        elif isinstance(_q, dict):
            if isinstance(_q.get("suggestions"), list):
                quick_df = pd.DataFrame(_q.get("suggestions", []))
            elif isinstance(_q.get("best_set"), dict):
                quick_df = pd.DataFrame([_q["best_set"]])
            else:
                quick_df = pd.json_normalize(_q)
        else:
            quick_df = pd.DataFrame([{"value": _q}])
        st.dataframe(quick_df, use_container_width=True)
        if len(quick_df) > 0:
            best_row = quick_df.iloc[0].to_dict()
            if st.button("✅ Aplicar mejor escenario rápido"):
                cfg = current_profile_config()
                cfg.update(
                    {
                        "threshold": float(best_row["threshold"]),
                        "short_threshold": float(
                            best_row.get("short_threshold", effective_short_threshold)
                        ),
                        "ml_min_confidence": float(best_row["ml_min_confidence"]),
                        "sl_atr_mult": float(best_row["sl_atr_mult"]),
                        "tp_atr_mult": float(best_row["tp_atr_mult"]),
                        "min_adx": int(best_row["min_adx"]),
                        "bb_width_min": float(bb_width_min),
                        "ml_invert_signal": bool(ml_invert_signal),
                    }
                )
                st.session_state.last_applied_scenario = {
                    "profile": profile_key,
                    "timestamp": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%d %H:%M:%S UTC"
                    ),
                    "threshold": float(best_row["threshold"]),
                    "short_threshold": float(
                        best_row.get("short_threshold", effective_short_threshold)
                    ),
                    "ml_min_confidence": float(best_row["ml_min_confidence"]),
                    "sl_atr_mult": float(best_row["sl_atr_mult"]),
                    "tp_atr_mult": float(best_row["tp_atr_mult"]),
                    "min_adx": int(best_row["min_adx"]),
                    "score": float(best_row.get("score", 0.0)),
                    "trades": int(best_row.get("trades", 0)),
                    "pf": float(best_row.get("profit_factor", 0.0)),
                }
                apply_profile_config(cfg, sync_widget_state=False)
                st.success("✅ Mejor escenario aplicado al perfil activo")
                st.rerun()

if st.session_state.last_applied_scenario is not None:
    last = st.session_state.last_applied_scenario
    if last.get("profile") == profile_key:
        st.info(
            f"🧾 Último escenario aplicado ({last.get('timestamp')}): "
            f"thr={last.get('threshold'):.2f} | short_thr={last.get('short_threshold'):.2f} | "
            f"conf={last.get('ml_min_confidence'):.2f} | SLx={last.get('sl_atr_mult'):.2f} | "
            f"TPx={last.get('tp_atr_mult'):.2f} | ADX={last.get('min_adx')} | "
            f"score={last.get('score'):.4f} | trades={last.get('trades')} | PF={last.get('pf'):.2f}"
        )

if st.session_state.ml_walkforward:
    with st.expander("🧪 Reporte Walk-Forward", expanded=False):
        wf_df = pd.DataFrame(st.session_state.ml_walkforward)
        st.dataframe(wf_df, use_container_width=True)
        if len(wf_df) > 0:
            st.write(
                f"Promedio -> AUC: {wf_df['auc'].mean():.3f} | Expectancy: {wf_df['expectancy_pct'].mean():.3f}% | PF: {wf_df['pf'].mean():.2f}"
            )


# -------------------------
# Datafeed Backtrader con features
# -------------------------
class PandasDataWithFeatures(bt.feeds.PandasData):
    lines = (
        "rsi",
        "ema_9",
        "ema_21",
        "atr",
        "atr_ratio",
        "macd",
        "macd_signal",
        "macd_hist",
        "bb_width",
        "bb_position",
        "stoch_k",
        "stoch_d",
        "adx",
        "ma_5",
        "ma_10",
        "ma_20",
        "ma_50",
        "ma_200",
        "volatility_ratio",
        "is_asian",
        "is_london",
        "is_ny",
        "ma_cross_up",
        "ma_cross_down",
        "trending",
        "ranging",
        "bullish_candle",
        "body_size",
        "ml_prob",
    )
    params = (
        ("datetime", None),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("openinterest", -1),
        ("rsi", "rsi"),
        ("ema_9", "ema_9"),
        ("ema_21", "ema_21"),
        ("atr", "atr"),
        ("atr_ratio", "atr_ratio"),
        ("macd", "macd"),
        ("macd_signal", "macd_signal"),
        ("macd_hist", "macd_hist"),
        ("bb_width", "bb_width"),
        ("bb_position", "bb_position"),
        ("stoch_k", "stoch_k"),
        ("stoch_d", "stoch_d"),
        ("adx", "adx"),
        ("ma_5", "ma_5"),
        ("ma_10", "ma_10"),
        ("ma_20", "ma_20"),
        ("ma_50", "ma_50"),
        ("ma_200", "ma_200"),
        ("volatility_ratio", "volatility_ratio"),
        ("is_asian", "is_asian"),
        ("is_london", "is_london"),
        ("is_ny", "is_ny"),
        ("ma_cross_up", "ma_cross_up"),
        ("ma_cross_down", "ma_cross_down"),
        ("trending", "trending"),
        ("ranging", "ranging"),
        ("bullish_candle", "bullish_candle"),
        ("body_size", "body_size"),
        ("ml_prob", "ml_prob"),
    )


def multiagent_vote_decision(
    *,
    tech_long,
    tech_short,
    macd_hist,
    rsi,
    bb_pos,
    bb_width,
    volatility_ratio,
    adx,
    trending,
    ranging,
    session_ok,
    ml_long,
    ml_short,
    min_votes=3,
    min_score=0.60,
    require_ml=True,
    weights=None,
):
    weights_map = {
        "trend": 0.22,
        "momentum": 0.18,
        "structure": 0.18,
        "session": 0.10,
        "regime": 0.10,
        "ml": 0.22,
    }
    if isinstance(weights, dict):
        for k in weights_map.keys():
            if k in weights:
                try:
                    weights_map[k] = float(weights[k])
                except Exception:
                    pass

    w_sum = float(sum(max(0.0, v) for v in weights_map.values()))
    if w_sum <= 0:
        w_sum = 1.0
    weights_map = {k: max(0.0, v) / w_sum for k, v in weights_map.items()}

    agents = {
        "trend": {
            "long": bool(tech_long and adx >= 18),
            "short": bool(tech_short and adx >= 18),
        },
        "momentum": {
            "long": bool(macd_hist > 0 and rsi >= 52),
            "short": bool(macd_hist < 0 and rsi <= 48),
        },
        "structure": {
            "long": bool(
                bb_pos >= 0.65 and bb_width >= 0.0010 and volatility_ratio <= 3.5
            ),
            "short": bool(
                bb_pos <= 0.35 and bb_width >= 0.0010 and volatility_ratio <= 3.5
            ),
        },
        "session": {
            "long": bool(session_ok),
            "short": bool(session_ok),
        },
        "regime": {
            "long": bool(trending and not ranging and tech_long),
            "short": bool(trending and not ranging and tech_short),
        },
        "ml": {
            "long": bool(ml_long),
            "short": bool(ml_short),
        },
    }

    long_votes = int(sum(1 for a in agents.values() if a["long"]))
    short_votes = int(sum(1 for a in agents.values() if a["short"]))

    long_score = float(
        sum(weights_map[name] for name, a in agents.items() if a["long"])
    )
    short_score = float(
        sum(weights_map[name] for name, a in agents.items() if a["short"])
    )

    go_long = bool(
        long_votes >= int(min_votes)
        and long_score >= float(min_score)
        and (not require_ml or ml_long)
    )
    go_short = bool(
        short_votes >= int(min_votes)
        and short_score >= float(min_score)
        and (not require_ml or ml_short)
    )

    return {
        "go_long": go_long,
        "go_short": go_short,
        "long_votes": long_votes,
        "short_votes": short_votes,
        "long_score": long_score,
        "short_score": short_score,
        "agents": agents,
        "weights": weights_map,
    }


def get_multiagent_weights(profile_cfg):
    base = {
        "trend": float(profile_cfg.get("agent_w_trend", 0.22)),
        "momentum": float(profile_cfg.get("agent_w_momentum", 0.18)),
        "structure": float(profile_cfg.get("agent_w_structure", 0.18)),
        "session": float(profile_cfg.get("agent_w_session", 0.10)),
        "regime": float(profile_cfg.get("agent_w_regime", 0.10)),
        "ml": float(profile_cfg.get("agent_w_ml", 0.22)),
    }
    w_sum = float(sum(max(0.0, v) for v in base.values()))
    if w_sum <= 0:
        w_sum = 1.0
    return {k: max(0.0, v) / w_sum for k, v in base.items()}


def derive_agent_weights_from_trades(trades_list, min_trades=25):
    if not trades_list:
        return {"found": False, "reason": "Sin trades"}

    df_t = pd.DataFrame(trades_list)
    if df_t.empty or "status" not in df_t.columns:
        return {"found": False, "reason": "Sin estructura de trades"}

    df_t = df_t[df_t["status"] == "CLOSED"].copy()
    if df_t.empty or "pnl" not in df_t.columns:
        return {"found": False, "reason": "Sin trades cerrados"}

    agent_names = ["trend", "momentum", "structure", "session", "regime", "ml"]
    rows = []
    raw_scores = {}

    for agent in agent_names:
        col_name = f"ma_agent_{agent}"
        if col_name not in df_t.columns:
            continue

        mask = df_t[col_name].astype(bool)
        part = df_t[mask]
        n = int(len(part))
        if n == 0:
            rows.append(
                {
                    "agent": agent,
                    "trades": 0,
                    "win_rate": 0.0,
                    "profit_factor": 0.0,
                    "expectancy": 0.0,
                }
            )
            raw_scores[agent] = 0.05
            continue

        pnl = part["pnl"].astype(float)
        won = int((pnl > 0).sum())
        win_rate = float((won / n) * 100.0)
        gross_profit = float(pnl[pnl > 0].sum())
        gross_loss = abs(float(pnl[pnl < 0].sum()))
        pf = (
            float(gross_profit / gross_loss)
            if gross_loss > 0
            else (2.0 if gross_profit > 0 else 0.0)
        )
        expectancy = float(pnl.mean())

        quality = (win_rate / 100.0) * 0.45 + min(2.0, max(0.0, pf)) / 2.0 * 0.35
        quality += (1.0 if expectancy > 0 else 0.0) * 0.20
        stability = min(1.0, n / float(max(1, min_trades)))
        raw_scores[agent] = max(0.05, quality * (0.5 + 0.5 * stability))

        rows.append(
            {
                "agent": agent,
                "trades": n,
                "win_rate": win_rate,
                "profit_factor": pf,
                "expectancy": expectancy,
            }
        )

    if not rows:
        return {"found": False, "reason": "No hay métricas por agente"}

    total_score = float(sum(raw_scores.values()))
    if total_score <= 0:
        total_score = 1.0
    weights = {k: float(v / total_score) for k, v in raw_scores.items()}

    return {
        "found": True,
        "weights": weights,
        "table": pd.DataFrame(rows).sort_values("expectancy", ascending=False),
    }


def optimize_multiagent_gate_from_trades(trades_list, min_trades=40):
    if not trades_list:
        return {"found": False, "reason": "Sin trades"}

    df_t = pd.DataFrame(trades_list)
    if df_t.empty:
        return {"found": False, "reason": "Sin trades"}
    if "status" not in df_t.columns or "pnl" not in df_t.columns:
        return {"found": False, "reason": "Sin columnas requeridas"}
    if "ma_side_votes" not in df_t.columns or "ma_side_score" not in df_t.columns:
        return {"found": False, "reason": "Sin metadata multiagente"}

    df_c = df_t[df_t["status"] == "CLOSED"].copy()
    if len(df_c) < int(min_trades):
        return {
            "found": False,
            "reason": f"Trades cerrados insuficientes ({len(df_c)}/{min_trades})",
        }

    vote_candidates = [2, 3, 4, 5]
    score_candidates = [0.55, 0.60, 0.65, 0.70, 0.75]

    best = None
    best_score = -1e9
    rows = []

    for v in vote_candidates:
        for s in score_candidates:
            mask = (df_c["ma_side_votes"].astype(float) >= v) & (
                df_c["ma_side_score"].astype(float) >= s
            )
            part = df_c[mask]
            n = int(len(part))
            if n < max(15, int(min_trades * 0.25)):
                continue

            pnl = part["pnl"].astype(float)
            won = int((pnl > 0).sum())
            win_rate = float((won / n) * 100.0) if n > 0 else 0.0
            gross_profit = float(pnl[pnl > 0].sum())
            gross_loss = abs(float(pnl[pnl < 0].sum()))
            pf = (
                float(gross_profit / gross_loss)
                if gross_loss > 0
                else (2.0 if gross_profit > 0 else 0.0)
            )
            expectancy = float(pnl.mean()) if n > 0 else 0.0

            score = (
                expectancy
                + (pf - 1.0) * 0.40
                + (win_rate - 50.0) * 0.02
                + min(0.5, n / 300.0)
            )
            rows.append(
                {
                    "min_votes": int(v),
                    "min_score": float(s),
                    "trades": int(n),
                    "win_rate": float(win_rate),
                    "profit_factor": float(pf),
                    "expectancy": float(expectancy),
                    "objective": float(score),
                }
            )

            if score > best_score:
                best_score = score
                best = {
                    "found": True,
                    "min_votes": int(v),
                    "min_score": float(s),
                    "trades": int(n),
                    "win_rate": float(win_rate),
                    "profit_factor": float(pf),
                    "expectancy": float(expectancy),
                    "objective": float(score),
                }

    if best is None:
        return {"found": False, "reason": "No se encontró compuerta robusta"}

    return {
        "found": True,
        "best": best,
        "table": pd.DataFrame(rows).sort_values("objective", ascending=False),
    }


def optimize_multiagent_gate_walkforward(trades_list, min_trades=60, n_splits=3):
    if not trades_list:
        return {"found": False, "reason": "Sin trades"}

    df_t = pd.DataFrame(trades_list)
    req_cols = {"status", "pnl", "ma_side_votes", "ma_side_score"}
    if df_t.empty or not req_cols.issubset(set(df_t.columns)):
        return {"found": False, "reason": "Sin columnas requeridas para walk-forward"}

    df_c = df_t[df_t["status"] == "CLOSED"].copy()
    if df_c.empty:
        return {"found": False, "reason": "Sin trades cerrados"}

    if "datetime" in df_c.columns:
        try:
            df_c["_dt"] = pd.to_datetime(df_c["datetime"], errors="coerce", utc=True)
            df_c = df_c.sort_values("_dt", kind="stable").drop(columns=["_dt"])
        except Exception:
            pass

    total_n = int(len(df_c))
    if total_n < int(min_trades):
        return {
            "found": False,
            "reason": f"Trades cerrados insuficientes para walk-forward ({total_n}/{min_trades})",
        }

    vote_candidates = [2, 3, 4, 5]
    score_candidates = [0.55, 0.60, 0.65, 0.70, 0.75]

    def _eval_gate(df_eval, min_votes, min_score, min_subset=8):
        mask = (df_eval["ma_side_votes"].astype(float) >= min_votes) & (
            df_eval["ma_side_score"].astype(float) >= min_score
        )
        part = df_eval[mask]
        n = int(len(part))
        if n < int(min_subset):
            return None
        pnl = part["pnl"].astype(float)
        won = int((pnl > 0).sum())
        win_rate = float((won / n) * 100.0) if n > 0 else 0.0
        gross_profit = float(pnl[pnl > 0].sum())
        gross_loss = abs(float(pnl[pnl < 0].sum()))
        pf = (
            float(gross_profit / gross_loss)
            if gross_loss > 0
            else (2.0 if gross_profit > 0 else 0.0)
        )
        expectancy = float(pnl.mean()) if n > 0 else 0.0
        objective = (
            expectancy
            + (pf - 1.0) * 0.40
            + (win_rate - 50.0) * 0.02
            + min(0.5, n / 300.0)
        )
        return {
            "trades": n,
            "win_rate": win_rate,
            "profit_factor": pf,
            "expectancy": expectancy,
            "objective": objective,
        }

    fold_rows = []
    fold_size = max(10, total_n // (n_splits + 1))
    min_train = max(20, int(min_trades * 0.50))
    min_val = max(8, int(min_trades * 0.12))

    for fold in range(1, n_splits + 1):
        train_end = fold_size * fold
        val_end = fold_size * (fold + 1) if fold < n_splits else total_n
        df_train = df_c.iloc[:train_end]
        df_val = df_c.iloc[train_end:val_end]

        if len(df_train) < min_train or len(df_val) < min_val:
            continue

        best_train = None
        best_train_obj = -1e9
        for v in vote_candidates:
            for s in score_candidates:
                m_train = _eval_gate(df_train, v, s, min_subset=min_val)
                if m_train is None:
                    continue
                if m_train["objective"] > best_train_obj:
                    best_train_obj = float(m_train["objective"])
                    best_train = {
                        "min_votes": int(v),
                        "min_score": float(s),
                        "train": m_train,
                    }

        if best_train is None:
            continue

        m_val = _eval_gate(
            df_val,
            best_train["min_votes"],
            best_train["min_score"],
            min_subset=min_val,
        )
        if m_val is None:
            continue

        fold_rows.append(
            {
                "fold": int(fold),
                "train_trades": int(best_train["train"]["trades"]),
                "train_objective": float(best_train["train"]["objective"]),
                "min_votes": int(best_train["min_votes"]),
                "min_score": float(best_train["min_score"]),
                "val_trades": int(m_val["trades"]),
                "val_win_rate": float(m_val["win_rate"]),
                "val_profit_factor": float(m_val["profit_factor"]),
                "val_expectancy": float(m_val["expectancy"]),
                "val_objective": float(m_val["objective"]),
            }
        )

    if len(fold_rows) < 2:
        return {
            "found": False,
            "reason": "Walk-forward insuficiente (menos de 2 folds válidos)",
        }

    fold_df = pd.DataFrame(fold_rows)
    summary = (
        fold_df.groupby(["min_votes", "min_score"], as_index=False)
        .agg(
            folds=("fold", "count"),
            val_trades_avg=("val_trades", "mean"),
            val_win_rate_avg=("val_win_rate", "mean"),
            val_pf_avg=("val_profit_factor", "mean"),
            val_expectancy_avg=("val_expectancy", "mean"),
            val_objective_avg=("val_objective", "mean"),
        )
        .sort_values(
            ["val_objective_avg", "val_pf_avg", "val_trades_avg"], ascending=False
        )
    )

    best_row = summary.iloc[0]
    recommended = {
        "min_votes": int(best_row["min_votes"]),
        "min_score": float(best_row["min_score"]),
        "folds": int(best_row["folds"]),
        "val_profit_factor": float(best_row["val_pf_avg"]),
        "val_expectancy": float(best_row["val_expectancy_avg"]),
        "val_objective": float(best_row["val_objective_avg"]),
        "val_trades": float(best_row["val_trades_avg"]),
    }

    return {
        "found": True,
        "folds": fold_df,
        "summary": summary,
        "recommended": recommended,
    }


# -------------------------
# Estrategia de scalping: cierre garantizado y PnL
# -------------------------
class HybridStrategy(bt.Strategy):
    params = dict(
        min_adx=18,
        max_vol_ratio=3.2,
        bb_width_min=0.0015,
        sl_mult=1.3,
        tp_mult=3.8,
        trailing_enabled=True,
        trailing_mult=1.1,
        risk_pct=0.006,
        session="London",
        model=None,
        features_cols=None,
        threshold=0.55,
        short_threshold=0.45,
        configured_threshold=0.55,
        configured_short_threshold=0.45,
        threshold_source="profile",
        ml_min_conf=0.03,
        ml_invert_signal=False,
        confluence_min=2,
        multiagent_enabled=True,
        multiagent_require_ml=True,
        multiagent_min_votes=3,
        multiagent_min_score=0.60,
        agent_w_trend=0.22,
        agent_w_momentum=0.18,
        agent_w_structure=0.18,
        agent_w_session=0.10,
        agent_w_regime=0.10,
        agent_w_ml=0.22,
        symbol="UNKNOWN",  # Para detectar si es cripto o forex
        cooldown_bars=2,
        max_trades_hour=12,
        slip_pts=0.5e-4,
        max_bars_open=48,  # 4 horas en M5, 2 días en H1
        forex_contract_size=100000.0,
        run_logger=None,
        decision_recorder=None,
    )

    def __init__(self):
        d = self.datas[0]
        self.atr = d.atr
        self.adx = d.adx
        self.vol_ratio = d.volatility_ratio
        self.ema_9 = d.ema_9
        self.ema_21 = d.ema_21
        self.rsi = d.rsi
        self.macd_hist = d.macd_hist
        self.bb_pos = d.bb_position
        self.bb_width = d.bb_width
        self.trending = d.trending
        self.ranging = d.ranging
        self.is_london = d.is_london
        self.is_ny = d.is_ny
        self.ml_prob = d.ml_prob

        self.last_trade_bar = -999
        self.trades_in_hour = 0
        self.current_hour = None
        self.equity = []
        self.trades_log = []
        self.open_bars = 0
        self.entry_price = 0
        self.entry_sl = 0
        self.entry_tp = 0
        self.entry_direction = None
        self.entry_size = 0
        self.pending_entries = {}
        self.run_logger = self.p.run_logger
        self.decision_recorder = self.p.decision_recorder

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return

        pending = self.pending_entries.pop(order.ref, None)

        if order.status == order.Completed and pending is not None:
            exec_price = float(order.executed.price)
            direction = pending.get("direction", "LONG")
            sl_dist = float(pending.get("sl_dist", 0.0))
            tp_dist = float(pending.get("tp_dist", 0.0))

            if direction == "LONG":
                self.entry_sl = exec_price - sl_dist
                self.entry_tp = exec_price + tp_dist
            else:
                self.entry_sl = exec_price + sl_dist
                self.entry_tp = exec_price - tp_dist

            self.entry_price = exec_price
            self.entry_direction = direction
            self.entry_size = float(pending.get("size", 0.0))
            self.open_bars = 1

            self.trades_log.append(
                {
                    "datetime": pending.get("datetime"),
                    "direction": direction,
                    "size": float(pending.get("size", 0.0)),
                    "size_exec": float(abs(order.executed.size)),
                    "size_type": pending.get("size_type", "units"),
                    "entry_price": exec_price,
                    "sl": float(self.entry_sl),
                    "tp": float(self.entry_tp),
                    "status": "OPEN",
                    "order_ref": int(order.ref),
                    "ma_side_votes": int(pending.get("ma_side_votes", 0)),
                    "ma_side_score": float(pending.get("ma_side_score", 0.0)),
                    "ma_agent_trend": bool(pending.get("ma_agent_trend", False)),
                    "ma_agent_momentum": bool(pending.get("ma_agent_momentum", False)),
                    "ma_agent_structure": bool(
                        pending.get("ma_agent_structure", False)
                    ),
                    "ma_agent_session": bool(pending.get("ma_agent_session", False)),
                    "ma_agent_regime": bool(pending.get("ma_agent_regime", False)),
                    "ma_agent_ml": bool(pending.get("ma_agent_ml", False)),
                    "primary_blocked_gate": pending.get("primary_blocked_gate", ""),
                    "primary_reason_code": pending.get("primary_reason_code", ""),
                    "threshold_source": pending.get("threshold_source", "profile"),
                    "threshold_long_active": float(
                        pending.get("threshold_long_active", self.p.threshold)
                    ),
                    "threshold_short_active": float(
                        pending.get("threshold_short_active", self.p.short_threshold)
                    ),
                    "ml_prob": pending.get("ml_prob"),
                    "long_conf": int(pending.get("long_conf", 0)),
                    "short_conf": int(pending.get("short_conf", 0)),
                    "ma_long_agents": pending.get("ma_long_agents", ""),
                    "ma_short_agents": pending.get("ma_short_agents", ""),
                }
            )

    def in_session(self):
        if self.p.session == "London":
            return self.is_london[0] == 1
        if self.p.session == "NY":
            return self.is_ny[0] == 1
        return True

    def notify_trade(self, trade):
        if trade.isclosed:
            exit_price = self.datas[0].close[0]

            # Actualizar el último trade OPEN con los datos de cierre
            for i in range(len(self.trades_log) - 1, -1, -1):
                if self.trades_log[i].get("status") == "OPEN":
                    self.trades_log[i]["status"] = "CLOSED"
                    self.trades_log[i]["exit_price"] = float(exit_price)
                    self.trades_log[i]["pnl"] = float(trade.pnlcomm)

                    # Calcular rendimiento porcentual
                    entry = self.trades_log[i].get("entry_price", 0)
                    if entry > 0:
                        if self.trades_log[i]["direction"] == "LONG":
                            rend_pct = ((exit_price - entry) / entry) * 100
                        else:  # SHORT
                            rend_pct = ((entry - exit_price) / entry) * 100
                        self.trades_log[i]["rendimiento_pct"] = float(rend_pct)
                    break

            self.open_bars = 0
            self.entry_direction = None
            self.entry_size = 0

    def stop(self):
        """Se ejecuta al final del backtest"""
        # Cerrar registro OPEN restante con mark-to-market al último precio
        if self.position:
            exit_price = self.datas[0].close[0]
            for i in range(len(self.trades_log) - 1, -1, -1):
                if self.trades_log[i].get("status") == "OPEN":
                    entry = float(self.trades_log[i].get("entry_price", 0.0) or 0.0)
                    direction = self.trades_log[i].get("direction")
                    size_exec = float(
                        self.trades_log[i].get(
                            "size_exec", abs(float(self.position.size))
                        )
                        or 0.0
                    )

                    if direction == "LONG":
                        pnl_est = (exit_price - entry) * size_exec
                    else:
                        pnl_est = (entry - exit_price) * size_exec

                    self.trades_log[i]["status"] = "CLOSED"
                    self.trades_log[i]["exit_price"] = float(exit_price)
                    self.trades_log[i]["pnl"] = float(pnl_est)
                    if entry > 0:
                        if direction == "LONG":
                            rend_pct = ((exit_price - entry) / entry) * 100
                        else:
                            rend_pct = ((entry - exit_price) / entry) * 100
                        self.trades_log[i]["rendimiento_pct"] = float(rend_pct)
                    break

    def close_latest_open_trade(self, exit_price, reason="EXIT"):
        for i in range(len(self.trades_log) - 1, -1, -1):
            if self.trades_log[i].get("status") == "OPEN":
                entry = float(self.trades_log[i].get("entry_price", 0.0) or 0.0)
                direction = self.trades_log[i].get("direction")
                size_exec = float(self.trades_log[i].get("size_exec", 0.0) or 0.0)

                if entry > 0 and size_exec > 0:
                    if direction == "LONG":
                        pnl_est = (exit_price - entry) * size_exec
                        rend_pct = ((exit_price - entry) / entry) * 100.0
                    else:
                        pnl_est = (entry - exit_price) * size_exec
                        rend_pct = ((entry - exit_price) / entry) * 100.0
                else:
                    pnl_est = 0.0
                    rend_pct = 0.0

                self.trades_log[i]["status"] = "CLOSED"
                self.trades_log[i]["exit_price"] = float(exit_price)
                self.trades_log[i]["pnl"] = float(pnl_est)
                self.trades_log[i]["rendimiento_pct"] = float(rend_pct)
                self.trades_log[i]["close_reason"] = reason
                break

    def next(self):
        self.equity.append(self.broker.getvalue())

        dt = self.datas[0].datetime.datetime(0)
        if self.current_hour is None or dt.hour != self.current_hour:
            self.current_hour = dt.hour
            self.trades_in_hour = 0

        if self.adx[0] < self.p.min_adx:
            return
        if self.vol_ratio[0] > self.p.max_vol_ratio:
            return
        if session_filter_enabled and not self.in_session():
            return
        if self.bb_width[0] < self.p.bb_width_min:
            return
        if 0.35 < self.bb_pos[0] < 0.65:
            return
        if len(self) - self.last_trade_bar < self.p.cooldown_bars:
            return
        if self.trades_in_hour >= self.p.max_trades_hour:
            return

        tech_long = self.ema_9[0] > self.ema_21[0]
        tech_short = self.ema_9[0] < self.ema_21[0]

        ml_long = ml_short = False
        prob_up = None
        if np.isfinite(self.ml_prob[0]):
            prob_up = float(self.ml_prob[0])
        elif self.p.model is not None and self.p.features_cols is not None:
            row_vals = []
            for name in self.p.features_cols:
                try:
                    row_vals.append(getattr(self.datas[0], name)[0])
                except AttributeError:
                    row_vals.append(0.0)
            X = np.array([row_vals], dtype=float)
            prob_up = float(self.p.model.predict_proba(X)[0, 1])

        if prob_up is not None:
            if self.p.ml_invert_signal:
                prob_up = 1.0 - prob_up
        decision_core = evaluate_hybrid_decision(
            prob_up=prob_up,
            threshold=self.p.threshold,
            short_threshold=self.p.short_threshold,
            ml_min_confidence=self.p.ml_min_conf,
            confluence_min=self.p.confluence_min,
            tech_long=bool(tech_long),
            tech_short=bool(tech_short),
            macd_hist=float(self.macd_hist[0]),
            rsi=float(self.rsi[0]),
            bb_pos=float(self.bb_pos[0]),
        )
        prob_up = decision_core["prob_up"]
        ml_long = bool(decision_core["ml_long"])
        ml_short = bool(decision_core["ml_short"])
        long_conf = int(decision_core["long_conf"])
        short_conf = int(decision_core["short_conf"])
        go_long = bool(decision_core["go_long"])
        go_short = bool(decision_core["go_short"])
        decision = None

        if self.p.multiagent_enabled:
            w_runtime = {
                "trend": float(self.p.agent_w_trend),
                "momentum": float(self.p.agent_w_momentum),
                "structure": float(self.p.agent_w_structure),
                "session": float(self.p.agent_w_session),
                "regime": float(self.p.agent_w_regime),
                "ml": float(self.p.agent_w_ml),
            }
            decision = multiagent_vote_decision(
                tech_long=bool(tech_long and long_conf >= self.p.confluence_min),
                tech_short=bool(tech_short and short_conf >= self.p.confluence_min),
                macd_hist=float(self.macd_hist[0]),
                rsi=float(self.rsi[0]),
                bb_pos=float(self.bb_pos[0]),
                bb_width=float(self.bb_width[0]),
                volatility_ratio=float(self.vol_ratio[0]),
                adx=float(self.adx[0]),
                trending=bool(self.trending[0] == 1),
                ranging=bool(self.ranging[0] == 1),
                session_ok=bool(self.in_session()),
                ml_long=bool(ml_long),
                ml_short=bool(ml_short),
                min_votes=int(self.p.multiagent_min_votes),
                min_score=float(self.p.multiagent_min_score),
                require_ml=bool(self.p.multiagent_require_ml),
                weights=w_runtime,
            )
            go_long = bool(decision["go_long"])
            go_short = bool(decision["go_short"])

        # Registro de decisión por vela para trazabilidad del backtest.
        raw_signal = str(decision_core["raw_signal"])

        decision_final = "HOLD"
        if (not self.position) and go_long:
            decision_final = "BUY"
        elif (not self.position) and go_short:
            decision_final = "SELL"

        threshold_state_bt = build_threshold_state(
            configured_long=self.p.configured_threshold,
            configured_short=self.p.configured_short_threshold,
            active_long=self.p.threshold,
            active_short=self.p.short_threshold,
            ml_min_confidence=self.p.ml_min_conf,
            adaptive_enabled=str(self.p.threshold_source) != "profile",
            adaptive_found=str(self.p.threshold_source) != "profile",
            source=self.p.threshold_source,
        )
        decision_trace_bt = build_decision_trace(
            context="backtest",
            price=float(self.datas[0].close[0]),
            prob_up=prob_up,
            tech_long=bool(tech_long),
            tech_short=bool(tech_short),
            ml_long=bool(ml_long),
            ml_short=bool(ml_short),
            long_conf=int(long_conf),
            short_conf=int(short_conf),
            confluence_min=int(self.p.confluence_min),
            threshold_state=threshold_state_bt,
            multiagent_enabled=bool(self.p.multiagent_enabled),
            multiagent_decision=decision,
            risk_ok_value=True,
            risk_message="backtest_bar",
            can_open_position=bool(not self.position),
        )

        gates_passed = []
        gates_failed = []
        reason_codes = []

        if tech_long or tech_short:
            gates_passed.append("tech_trend")
        else:
            gates_failed.append("tech_trend")
            reason_codes.append("NO_TREND")

        if ml_long or ml_short:
            gates_passed.append("ml")
        else:
            gates_failed.append("ml")
            reason_codes.append("ML_NEUTRAL")

        if self.adx[0] >= self.p.min_adx:
            gates_passed.append("adx")
        else:
            gates_failed.append("adx")
            reason_codes.append("ADX_LOW")

        if self.vol_ratio[0] <= self.p.max_vol_ratio:
            gates_passed.append("volatility")
        else:
            gates_failed.append("volatility")
            reason_codes.append("VOL_HIGH")

        if self.decision_recorder is not None:
            try:
                self.decision_recorder.add(
                    DecisionRow(
                        time=dt,
                        decision_final=decision_final,
                        raw_signal=raw_signal,
                        reason_codes=reason_codes,
                        gates_passed=gates_passed,
                        gates_failed=gates_failed,
                        position_state=(
                            "LONG"
                            if self.position.size > 0
                            else "SHORT"
                            if self.position.size < 0
                            else "FLAT"
                        ),
                        risk_state="OK",
                        ml_prob=prob_up,
                        price=float(self.datas[0].close[0]),
                        volume=float(self.datas[0].volume[0]),
                        extra={
                            "ema_9": float(self.ema_9[0]),
                            "ema_21": float(self.ema_21[0]),
                            **decision_trace_bt,
                        },
                    )
                )
            except Exception:
                pass

        if self.run_logger is not None and decision_final != "HOLD":
            try:
                self.run_logger.log(
                    f"DECISION time={dt.isoformat()} final={decision_final} raw={raw_signal} "
                    f"ml_prob={prob_up} passed={gates_passed} failed={gates_failed} reasons={reason_codes}"
                )
            except Exception:
                pass

        price = self.datas[0].close[0]
        atr = self.atr[0] if self.atr[0] > 0 else 0.0005
        sl = self.p.sl_mult * atr
        tp = self.p.tp_mult * atr

        if not self.position and self.pending_entries:
            return

        if not self.position:
            size_plan = calculate_backtest_position_size(
                symbol=self.p.symbol,
                equity=self.broker.getvalue(),
                risk_pct=self.p.risk_pct,
                sl_distance=sl,
            )
            size_display = float(size_plan["size_display"])
            size_exec = float(size_plan["size_exec"])
            size_type = str(size_plan["size_type"])

            if go_long:
                order = self.buy(size=size_exec)
                levels = build_bracket_levels(
                    direction="LONG", price=price, sl_distance=sl, tp_distance=tp
                )
                self.entry_price = levels["entry_price"]
                self.entry_sl = levels["sl"]
                self.entry_tp = levels["tp"]
                self.entry_direction = "LONG"
                self.entry_size = size_display
                self.pending_entries[order.ref] = {
                    "datetime": dt.isoformat(),
                    "direction": "LONG",
                    "size": float(size_display),
                    "size_exec": float(size_exec),
                    "size_type": size_type,
                    "sl_dist": float(sl),
                    "tp_dist": float(tp),
                    "decision_action": str(decision_trace_bt["action"]),
                    "primary_blocked_gate": str(
                        decision_trace_bt.get("primary_blocked_gate", "")
                    ),
                    "primary_reason_code": str(
                        decision_trace_bt.get("primary_reason_code", "")
                    ),
                    "threshold_source": str(decision_trace_bt["threshold_source"]),
                    "threshold_long_active": float(
                        decision_trace_bt["threshold_long_active"]
                    ),
                    "threshold_short_active": float(
                        decision_trace_bt["threshold_short_active"]
                    ),
                    "ml_prob": None if prob_up is None else float(prob_up),
                    "long_conf": int(long_conf),
                    "short_conf": int(short_conf),
                    "ma_long_agents": str(
                        decision_trace_bt.get("multiagent_long_agents_label", "")
                    ),
                    "ma_short_agents": str(
                        decision_trace_bt.get("multiagent_short_agents_label", "")
                    ),
                    "ma_side_votes": int(decision["long_votes"])
                    if self.p.multiagent_enabled
                    else int(long_conf),
                    "ma_side_score": float(decision["long_score"])
                    if self.p.multiagent_enabled
                    else float(long_conf / 4.0),
                    "ma_agent_trend": bool(decision["agents"]["trend"]["long"])
                    if self.p.multiagent_enabled
                    else bool(tech_long),
                    "ma_agent_momentum": bool(decision["agents"]["momentum"]["long"])
                    if self.p.multiagent_enabled
                    else bool(self.macd_hist[0] > 0 and self.rsi[0] >= 52),
                    "ma_agent_structure": bool(decision["agents"]["structure"]["long"])
                    if self.p.multiagent_enabled
                    else bool(self.bb_pos[0] >= 0.65),
                    "ma_agent_session": bool(decision["agents"]["session"]["long"])
                    if self.p.multiagent_enabled
                    else bool(self.in_session()),
                    "ma_agent_regime": bool(decision["agents"]["regime"]["long"])
                    if self.p.multiagent_enabled
                    else bool(True),
                    "ma_agent_ml": bool(decision["agents"]["ml"]["long"])
                    if self.p.multiagent_enabled
                    else bool(ml_long),
                }
                self.last_trade_bar = len(self)
                self.trades_in_hour += 1

            elif go_short:
                order = self.sell(size=size_exec)
                levels = build_bracket_levels(
                    direction="SHORT", price=price, sl_distance=sl, tp_distance=tp
                )
                self.entry_price = levels["entry_price"]
                self.entry_sl = levels["sl"]
                self.entry_tp = levels["tp"]
                self.entry_direction = "SHORT"
                self.entry_size = size_display
                self.pending_entries[order.ref] = {
                    "datetime": dt.isoformat(),
                    "direction": "SHORT",
                    "size": float(size_display),
                    "size_exec": float(size_exec),
                    "size_type": size_type,
                    "sl_dist": float(sl),
                    "tp_dist": float(tp),
                    "decision_action": str(decision_trace_bt["action"]),
                    "primary_blocked_gate": str(
                        decision_trace_bt.get("primary_blocked_gate", "")
                    ),
                    "primary_reason_code": str(
                        decision_trace_bt.get("primary_reason_code", "")
                    ),
                    "threshold_source": str(decision_trace_bt["threshold_source"]),
                    "threshold_long_active": float(
                        decision_trace_bt["threshold_long_active"]
                    ),
                    "threshold_short_active": float(
                        decision_trace_bt["threshold_short_active"]
                    ),
                    "ml_prob": None if prob_up is None else float(prob_up),
                    "long_conf": int(long_conf),
                    "short_conf": int(short_conf),
                    "ma_long_agents": str(
                        decision_trace_bt.get("multiagent_long_agents_label", "")
                    ),
                    "ma_short_agents": str(
                        decision_trace_bt.get("multiagent_short_agents_label", "")
                    ),
                    "ma_side_votes": int(decision["short_votes"])
                    if self.p.multiagent_enabled
                    else int(short_conf),
                    "ma_side_score": float(decision["short_score"])
                    if self.p.multiagent_enabled
                    else float(short_conf / 4.0),
                    "ma_agent_trend": bool(decision["agents"]["trend"]["short"])
                    if self.p.multiagent_enabled
                    else bool(tech_short),
                    "ma_agent_momentum": bool(decision["agents"]["momentum"]["short"])
                    if self.p.multiagent_enabled
                    else bool(self.macd_hist[0] < 0 and self.rsi[0] <= 48),
                    "ma_agent_structure": bool(decision["agents"]["structure"]["short"])
                    if self.p.multiagent_enabled
                    else bool(self.bb_pos[0] <= 0.35),
                    "ma_agent_session": bool(decision["agents"]["session"]["short"])
                    if self.p.multiagent_enabled
                    else bool(self.in_session()),
                    "ma_agent_regime": bool(decision["agents"]["regime"]["short"])
                    if self.p.multiagent_enabled
                    else bool(True),
                    "ma_agent_ml": bool(decision["agents"]["ml"]["short"])
                    if self.p.multiagent_enabled
                    else bool(ml_short),
                }
                self.last_trade_bar = len(self)
                self.trades_in_hour += 1
        else:
            self.open_bars += 1

            # Verificar SL/TP usando high/low de la vela actual
            current_close = self.datas[0].close[0]
            current_high = self.datas[0].high[0]
            current_low = self.datas[0].low[0]

            should_close = False
            exit_price = float(current_close)
            close_reason = "TIME"

            if self.position.size > 0:  # LONG
                # Stop Loss - verifica si el low tocó el SL
                if current_low <= self.entry_sl:
                    should_close = True
                    exit_price = float(self.entry_sl)
                    close_reason = "SL"
                # Take Profit - verifica si el high tocó el TP
                elif current_high >= self.entry_tp:
                    should_close = True
                    exit_price = float(self.entry_tp)
                    close_reason = "TP"

            elif self.position.size < 0:  # SHORT
                # Stop Loss - verifica si el high tocó el SL
                if current_high >= self.entry_sl:
                    should_close = True
                    exit_price = float(self.entry_sl)
                    close_reason = "SL"
                # Take Profit - verifica si el low tocó el TP
                elif current_low <= self.entry_tp:
                    should_close = True
                    exit_price = float(self.entry_tp)
                    close_reason = "TP"

            # Cierre por tiempo máximo
            if self.open_bars >= self.p.max_bars_open:
                should_close = True
                exit_price = float(current_close)
                close_reason = "TIME"

            # Ejecutar cierre si es necesario
            if should_close:
                self.close_latest_open_trade(exit_price, reason=close_reason)
                self.close()
                self.open_bars = 0
                self.entry_direction = None
                self.entry_size = 0
                return

            # Trailing stop
            if self.p.trailing_enabled and not should_close:
                atr_current = self.atr[0] if self.atr[0] > 0 else 0.0005
                if self.position.size > 0:  # LONG
                    new_sl = current_close - self.p.trailing_mult * atr_current
                    # Actualizar SL solo si es mejor (más alto)
                    if new_sl > self.entry_sl:
                        self.entry_sl = new_sl
                elif self.position.size < 0:  # SHORT
                    new_sl = current_close + self.p.trailing_mult * atr_current
                    # Actualizar SL solo si es mejor (más bajo)
                    if new_sl < self.entry_sl:
                        self.entry_sl = new_sl


# -------------------------
# Backtest con métricas normalizadas, cierre en vela y slippage
# -------------------------
health_state = assess_model_health(
    st.session_state.get("ml_train_metrics"),
    st.session_state.get("last_precalibration"),
)
runtime_profile_cfg = st.session_state.asset_configs.get(profile_key, {})
health_block_red_runtime = bool(runtime_profile_cfg.get("health_block_red", True))
auto_recovery_on_red_runtime = bool(
    runtime_profile_cfg.get("auto_recovery_on_red", True)
)
multiagent_enabled_runtime = bool(runtime_profile_cfg.get("multiagent_enabled", True))
multiagent_require_ml_runtime = bool(
    runtime_profile_cfg.get("multiagent_require_ml", True)
)
multiagent_min_votes_runtime = int(runtime_profile_cfg.get("multiagent_min_votes", 3))
multiagent_min_score_runtime = float(
    runtime_profile_cfg.get("multiagent_min_score", 0.60)
)
multiagent_auto_reweight_runtime = bool(
    runtime_profile_cfg.get("multiagent_auto_reweight", True)
)
multiagent_auto_gate_runtime = bool(
    runtime_profile_cfg.get("multiagent_auto_gate", True)
)
production_live_mode_runtime = bool(
    runtime_profile_cfg.get("production_live_mode", False)
)
production_require_wf_runtime = bool(
    runtime_profile_cfg.get("production_require_wf", True)
)
production_min_wf_pf_runtime = float(
    runtime_profile_cfg.get("production_min_wf_pf", 1.10)
)
production_min_wf_folds_runtime = int(
    runtime_profile_cfg.get("production_min_wf_folds", 2)
)
production_require_internal_test_runtime = bool(
    runtime_profile_cfg.get("production_require_internal_test", False)
)
production_min_reliability_runtime = float(
    runtime_profile_cfg.get("production_min_reliability", 80.0)
)
multiagent_weights_runtime = get_multiagent_weights(runtime_profile_cfg)
production_live_state = evaluate_production_live_readiness(
    st.session_state.get("backtest_metrics"),
    symbol,
    timeframe_str,
    require_wf=production_require_wf_runtime,
    min_wf_pf=production_min_wf_pf_runtime,
    min_wf_folds=production_min_wf_folds_runtime,
    internal_test_result=st.session_state.get("internal_test_last_result"),
    require_internal_test=production_require_internal_test_runtime,
    min_reliability_score=production_min_reliability_runtime,
)
status_icon = (
    "🟢"
    if health_state["status"] == "GREEN"
    else "🟡"
    if health_state["status"] == "YELLOW"
    else "🔴"
)
st.subheader("🩺 Salud del Modelo")
st.info(f"{status_icon} Estado: {health_state['label']}")
health_reasons = health_state.get("reasons", [])
for reason in health_reasons[:3]:
    st.caption(f"- {reason}")
if len(health_reasons) > 3:
    st.caption(f"- ... +{len(health_reasons) - 3} razones adicionales")

if production_live_mode_runtime:
    prod_icon = "🟢" if production_live_state.get("ready") else "🔴"
    st.subheader("🛡️ Estado Producción LIVE")
    st.info(
        f"{prod_icon} {production_live_state.get('label', 'N/A')} | "
        f"Fuente={production_live_state.get('source', 'N/A')} | "
        f"WF PF={float(production_live_state.get('wf_pf', 0.0)):.2f} | "
        f"Folds={int(production_live_state.get('wf_folds', 0))} | "
        f"Confiabilidad={float(production_live_state.get('reliability_score', 0.0)):.1f}%"
    )
    if not production_live_state.get("ready", False):
        for reason in production_live_state.get("reasons", []):
            st.caption(f"- {reason}")

with st.expander("🧪 Test interno del bot", expanded=False):
    st.caption(
        "Valida reglas críticas de salud/producción con escenarios sintéticos y muestra PASS/FAIL."
    )
    if st.button(
        "Ejecutar test interno",
        key=f"run_internal_test_{profile_key}",
        use_container_width=True,
    ):
        st.session_state.internal_test_last_result = run_internal_safety_selftest(
            symbol,
            timeframe_str,
        )
        if auto_save_local:
            exported = export_internal_test_result(
                st.session_state.internal_test_last_result,
                symbol,
                timeframe_str,
                export_dir="exports",
            )
            if exported:
                st.success(f"💾 Test interno guardado en: {Path(exported).name}")

    test_res = st.session_state.get("internal_test_last_result")
    if isinstance(test_res, dict):
        passed = int(test_res.get("passed", 0))
        total = int(test_res.get("total", 0))
        failed = int(test_res.get("failed", 0))
        reliability = float(test_res.get("reliability_score", 0.0))
        status = "✅" if failed == 0 else "⚠️"
        st.info(
            f"{status} Último test: {test_res.get('timestamp', 'N/A')} | Pass: {passed}/{total} | Fail: {failed} | Confiabilidad: {reliability:.1f}%"
        )
        rows = test_res.get("rows", [])
        if rows:
            test_df = pd.DataFrame(rows)
            st.dataframe(test_df, use_container_width=True)
            st.download_button(
                "⬇️ Descargar resultado test interno (CSV)",
                data=test_df.to_csv(index=False).encode("utf-8"),
                file_name=f"internal_test_{symbol}_{timeframe_str}.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"download_internal_test_{profile_key}",
            )

if health_state.get("status") == "RED":
    recovery_overrides = build_recovery_overrides(symbol, timeframe_str)
    st.warning(
        "🛟 Salud roja detectada. Se recomienda modo recuperación para priorizar calidad de señal y menor riesgo."
    )
    if st.button(
        "🛟 Aplicar modo recuperación (conservador)",
        key=f"apply_recovery_{profile_key}",
        use_container_width=True,
    ):
        cfg = current_profile_config()
        cfg.update(recovery_overrides)
        apply_profile_config(cfg, sync_widget_state=False)
        st.session_state.last_applied_scenario = {
            "profile": profile_key,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "threshold": float(cfg.get("threshold", 0.55)),
            "short_threshold": float(cfg.get("short_threshold", 0.45)),
            "ml_min_confidence": float(cfg.get("ml_min_confidence", 0.04)),
            "sl_atr_mult": float(cfg.get("sl_atr_mult", 1.3)),
            "tp_atr_mult": float(cfg.get("tp_atr_mult", 2.8)),
            "min_adx": int(cfg.get("min_adx", 22)),
            "score": 0.0,
            "trades": 0,
            "pf": 0.0,
        }
        st.success(
            "✅ Modo recuperación aplicado. Reentrena y ejecuta diagnóstico/backtest."
        )
        st.rerun()
    if st.button(
        "🧪 Permitir 1 backtest aun con salud roja",
        key=f"force_backtest_once_{profile_key}",
        use_container_width=True,
    ):
        st.session_state.force_backtest_once = True
        st.info("✅ Override activado para 1 corrida de backtest.")
        st.rerun()

if st.session_state.df is not None and st.button("🩺 Diagnóstico 0 trades"):
    df_diag = st.session_state.df.dropna().copy()
    if backtest_fast_mode and len(df_diag) > backtest_max_bars:
        df_diag = df_diag.tail(backtest_max_bars).copy()

    total_bars = len(df_diag)
    if total_bars == 0:
        st.warning("⚠️ No hay datos para diagnóstico.")
    else:
        adx_mask = df_diag["adx"].values >= min_adx
        vol_mask = df_diag["volatility_ratio"].values <= max_vol_ratio
        bb_width_mask = df_diag["bb_width"].values >= bb_width_min
        bb_pos_mask = (df_diag["bb_position"].values <= 0.35) | (
            df_diag["bb_position"].values >= 0.65
        )

        if session_filter_enabled:
            if active_session == "London":
                session_mask = df_diag["is_london"].values == 1
            elif active_session == "NY":
                session_mask = df_diag["is_ny"].values == 1
            else:
                session_mask = np.ones(total_bars, dtype=bool)
        else:
            session_mask = np.ones(total_bars, dtype=bool)

        tech_long_mask = df_diag["ema_9"].values > df_diag["ema_21"].values
        tech_short_mask = df_diag["ema_9"].values < df_diag["ema_21"].values

        if (
            st.session_state.model is not None
            and st.session_state.features_cols is not None
        ):
            X_diag = df_diag[st.session_state.features_cols].fillna(0.0).values
            prob = st.session_state.model.predict_proba(X_diag)[:, 1]
            if ml_invert_signal:
                prob = 1.0 - prob
            thr = float(st.session_state.threshold)
            short_thr = max(0.0, min(1.0, float(effective_short_threshold)))
            conf_ok = np.abs(prob - 0.5) >= ml_min_confidence
            ml_long_mask = (prob >= thr) & conf_ok
            ml_short_mask = (prob <= short_thr) & conf_ok
        else:
            ml_long_mask = np.zeros(total_bars, dtype=bool)
            ml_short_mask = np.zeros(total_bars, dtype=bool)

        cumulative = np.ones(total_bars, dtype=bool)
        diag_rows = []
        for name, mask in [
            ("ADX >= mínimo", adx_mask),
            ("Volatilidad <= máximo", vol_mask),
            ("Sesión activa", session_mask),
            (f"BB width >= {bb_width_min:.4f}", bb_width_mask),
            ("BB position fuera de zona media", bb_pos_mask),
        ]:
            cumulative &= mask
            passed = int(cumulative.sum())
            diag_rows.append(
                {
                    "filtro": name,
                    "velas_pasan": passed,
                    "pct_sobre_total": (passed / total_bars) * 100.0,
                }
            )

        base_mask = cumulative
        potential_long = int((base_mask & tech_long_mask & ml_long_mask).sum())
        potential_short = int((base_mask & tech_short_mask & ml_short_mask).sum())

        st.info(
            f"🧪 Diagnóstico sobre {total_bars} velas | Potenciales entradas LONG: {potential_long} | SHORT: {potential_short}"
        )
        st.dataframe(pd.DataFrame(diag_rows), use_container_width=True)

        if (
            potential_short == 0
            and st.session_state.model is not None
            and st.session_state.features_cols is not None
        ):
            short_base_mask = base_mask & tech_short_mask & conf_ok
            short_base_count = int(short_base_mask.sum())
            if short_base_count > 0:
                short_probs = prob[short_base_mask]
                suggested_short_thr = float(
                    max(
                        short_threshold + 0.01,
                        min(0.90, np.quantile(short_probs, 0.35)),
                    )
                )
                st.warning(
                    f"⚠️ SHORT=0 detectado. Hay {short_base_count} velas candidatas técnicas SHORT, "
                    f"pero el umbral SHORT actual ({effective_short_threshold:.2f}) está muy bajo para la distribución ML. "
                    f"Sugerido: {suggested_short_thr:.2f}"
                )
                if st.button(
                    f"🛠 Aplicar short_threshold sugerido ({suggested_short_thr:.2f})",
                    key=f"apply_short_suggest_{profile_key}",
                ):
                    cfg = current_profile_config()
                    cfg["short_threshold"] = float(suggested_short_thr)
                    apply_profile_config(cfg, sync_widget_state=False)
                    st.success("✅ short_threshold sugerido aplicado")
                    st.rerun()
        st.caption(
            "Nota: este diagnóstico estima bloqueos por filtros principales; no incluye cooldown ni límite de trades por hora."
        )

if st.session_state.df is not None and st.button("Ejecutar backtest híbrido"):
    # SIEMPRE permitir backtest, solo mostrar warning si salud roja
    if health_state.get("status") == "RED":
        st.warning(
            "⚠️ Salud roja detectada - Ejecutando backtest de todas formas para ver resultados..."
        )
    elif health_state.get("status") == "YELLOW":
        st.info("ℹ️ Salud amarilla - Ejecutando backtest...")
    else:
        st.success("✅ Salud verde - Ejecutando backtest...")

    runtime_min_adx = int(min_adx)
    runtime_ml_conf = float(ml_min_confidence)
    runtime_threshold = float(effective_ml_threshold)
    runtime_short_threshold = float(effective_short_threshold)
    backtest_run_logger = None
    backtest_decision_recorder = None

    try:
        # FORZAR modo simple para generar más trades
        run_mode = (
            "research_minimal"  # Cambiado de "hybrid" para generar más operaciones
        )
        run_meta = RunMeta(
            symbol=symbol,
            timeframe=timeframe_str,
            run_type="backtest",
            horizon=int(runtime_profile_cfg.get("time_stop_bars", 24)),
            mode=run_mode,
            notes=f"profile={profile_key}",
            extra={"asset_key": profile_key},
        )
        backtest_run_logger = RunLogger(
            project_root=".",
            symbol=symbol,
            timeframe=timeframe_str,
            run_type="backtest",
            meta=run_meta,
        )
        backtest_decision_recorder = DecisionRecorder()
    except Exception as run_ex:
        st.warning(f"⚠️ RunLogger no disponible: {run_ex}")

    if (
        pre_autocalibrate
        and st.session_state.model is not None
        and st.session_state.features_cols is not None
    ):
        with st.status(
            "🧠 Ejecutando autocalibración previa...", expanded=True
        ) as status:
            calib = run_pre_autocalibration(
                st.session_state.df,
                st.session_state.model,
                st.session_state.features_cols,
                timeframe_str,
                {
                    "threshold": runtime_threshold,
                    "short_threshold": runtime_short_threshold,
                    "ml_min_confidence": runtime_ml_conf,
                    "min_adx": runtime_min_adx,
                    "sl_atr_mult": sl_atr_mult,
                    "tp_atr_mult": tp_atr_mult,
                    "ml_invert_signal": ml_invert_signal,
                },
            )
            st.session_state.last_precalibration = calib

            if calib.get("found", False):
                runtime_threshold = float(calib["threshold"])
                runtime_short_threshold = float(calib["short_threshold"])
                runtime_ml_conf = float(calib["ml_min_confidence"])
                runtime_min_adx = int(calib["min_adx"])
                st.write(
                    f"✅ Autocalibración aplicada -> LONG {runtime_threshold:.2f} | SHORT {runtime_short_threshold:.2f} | "
                    f"Conf {runtime_ml_conf:.2f} | ADX {runtime_min_adx} | Trades {calib['trades']} (L:{calib['long_trades']} / S:{calib['short_trades']})"
                )
                status.update(label="✅ Autocalibración completada", state="complete")
            else:
                status.update(
                    label="⚠️ Autocalibración sin resultado robusto", state="error"
                )
                st.warning(f"⚠️ {calib.get('reason', 'Autocalibración sin resultado')}.")
                if strict_autocalibration:
                    st.warning(
                        "⚠️ Modo estricto activo, pero en backtest se continúa en modo diagnóstico para no bloquear resultados."
                    )

    # Validación de parámetros
    warnings = []

    # Para EURUSD M15 scalping
    if timeframe_str in ["M15", "M5", "M1"] and symbol in [
        "EURUSD",
        "GBPUSD",
        "USDJPY",
    ]:
        if sl_atr_mult > 2.0:
            warnings.append(
                f"⚠️ SL muy grande para scalping: {sl_atr_mult:.2f} ATR (recomendado: 1.0-1.5 ATR)"
            )
        if tp_atr_mult > 3.0:
            warnings.append(
                f"⚠️ TP muy grande para scalping: {tp_atr_mult:.2f} ATR (recomendado: 1.5-2.5 ATR)"
            )
        if tp_atr_mult <= sl_atr_mult:
            warnings.append(
                f"⚠️ Ratio R:R bajo: TP({tp_atr_mult:.1f}) / SL({sl_atr_mult:.1f}) = {tp_atr_mult / sl_atr_mult:.2f} (recomendado: >1.5)"
            )

    if st.session_state.threshold > 0.58:
        warnings.append(
            f"⚠️ Threshold ML muy alto: {st.session_state.threshold:.2f} - Pocas señales generadas (recomendado: 0.50-0.55)"
        )

    if runtime_min_adx < 15:
        warnings.append(
            f"⚠️ ADX mínimo muy bajo: {runtime_min_adx} - Puede operar en rangos sin tendencia (recomendado: 18-25)"
        )

    if warnings:
        st.warning("**Advertencias de parámetros:**\n\n" + "\n\n".join(warnings))

    # Detectar tipo de activo y mostrar info
    is_crypto = "BTC" in symbol or "ETH" in symbol or "XBT" in symbol
    is_xau = "XAU" in symbol or "XAG" in symbol
    is_jpy = "JPY" in symbol

    if is_crypto:
        st.info(
            f"🪙 **Criptomoneda detectada:** {symbol} - Usando sizing directo (risk/SL)"
        )
    elif is_xau:
        st.info(
            f"🥇 **Oro/Plata detectado:** {symbol} - Mayor volatilidad, spreads más altos"
        )
    elif is_jpy:
        st.info(
            f"🇯🇵 **Par JPY detectado:** {symbol} - Usando sizing con pip JPY (1 pip = 0.01)"
        )
    else:
        st.info(
            f"💱 **Forex mayor detectado:** {symbol} - Usando sizing con pip estándar (1 pip = 0.0001)"
        )

    df_bt = st.session_state.df.dropna().copy()
    if backtest_fast_mode and len(df_bt) > backtest_max_bars:
        df_bt = df_bt.tail(backtest_max_bars).copy()
        st.info(
            f"⚡ Backtest rápido activo: usando últimas {len(df_bt)} velas para acelerar ejecución."
        )
    df_bt["ml_prob"] = np.nan
    if (
        st.session_state.model is not None
        and st.session_state.features_cols is not None
    ):
        feats = st.session_state.features_cols
        X_bt = df_bt[feats].fillna(0.0).values
        df_bt["ml_prob"] = st.session_state.model.predict_proba(X_bt)[:, 1]

    if backtest_run_logger is not None:
        try:
            used_cols = get_used_features_for_run(
                mode="hybrid"
                if bool(multiagent_enabled_runtime)
                else "research_minimal"
            )
            save_features_parquet(backtest_run_logger, df_bt, used_cols)
        except Exception as save_feat_ex:
            backtest_run_logger.log(f"WARNING save_features failed: {save_feat_ex}")

    short_threshold_bt = float(effective_short_threshold)
    if (
        st.session_state.model is not None
        and st.session_state.features_cols is not None
    ):
        prob_bt = df_bt["ml_prob"].values.copy()
        if ml_invert_signal:
            prob_bt = 1.0 - prob_bt
        base_bt = (
            (df_bt["adx"].values >= runtime_min_adx)
            & (df_bt["volatility_ratio"].values <= max_vol_ratio)
            & (df_bt["bb_width"].values >= bb_width_min)
            & (
                (df_bt["bb_position"].values <= 0.35)
                | (df_bt["bb_position"].values >= 0.65)
            )
        )
        if session_filter_enabled:
            if active_session == "London":
                base_bt &= df_bt["is_london"].values == 1
            elif active_session == "NY":
                base_bt &= df_bt["is_ny"].values == 1

        tech_short_bt = df_bt["ema_9"].values < df_bt["ema_21"].values
        conf_ok_bt = np.abs(prob_bt - 0.5) >= runtime_ml_conf
        short_signals_bt = int(
            (
                base_bt & tech_short_bt & (prob_bt <= short_threshold_bt) & conf_ok_bt
            ).sum()
        )
        if short_signals_bt == 0:
            short_pool = prob_bt[base_bt & tech_short_bt & conf_ok_bt]
            if len(short_pool) > 0:
                short_threshold_bt = float(
                    max(
                        short_threshold_bt + 0.01,
                        min(0.90, np.quantile(short_pool, 0.35)),
                    )
                )
                st.warning(
                    f"⚠️ Ajuste automático SHORT en backtest: short_threshold {effective_short_threshold:.2f} → {short_threshold_bt:.2f} para evitar SHORT=0"
                )

    datafeed = PandasDataWithFeatures(dataname=df_bt)
    cerebro = bt.Cerebro()
    cerebro.adddata(datafeed)

    cerebro.addanalyzer(
        bt.analyzers.SharpeRatio, _name="sharpe", timeframe=bt.TimeFrame.Days
    )
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="ta")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="ret")

    if backtest_use_fixed_cash:
        start_cash = float(backtest_initial_cash)
    else:
        acc = mt5.account_info()
        start_cash = (
            acc.balance if acc else (st.session_state.get("account_balance", 10000.0))
        )
    cerebro.broker.setcash(start_cash)
    cerebro.broker.setcommission(commission=commission)

    if coc_enabled:
        cerebro.broker.set_coc(True)
    cerebro.broker.set_slippage_perc(perc=slippage_perc)

    cerebro.addstrategy(
        HybridStrategy,
        min_adx=runtime_min_adx,
        max_vol_ratio=max_vol_ratio,
        bb_width_min=bb_width_min,
        sl_mult=sl_atr_mult,
        tp_mult=tp_atr_mult,
        trailing_enabled=trailing_enabled,
        trailing_mult=trailing_mult,
        risk_pct=risk_per_trade / 100.0,
        session=active_session if session_filter_enabled else "None",
        model=st.session_state.model,
        features_cols=st.session_state.features_cols,
        threshold=runtime_threshold,
        short_threshold=short_threshold_bt,
        configured_threshold=ml_threshold,
        configured_short_threshold=short_threshold,
        threshold_source=(
            "pre_autocalibration"
            if (
                isinstance(st.session_state.get("last_precalibration"), dict)
                and st.session_state.last_precalibration.get("found", False)
            )
            else threshold_state.get("source", "profile")
        ),
        ml_min_conf=runtime_ml_conf,
        ml_invert_signal=ml_invert_signal,
        confluence_min=confluence_min,
        multiagent_enabled=multiagent_enabled_runtime,
        multiagent_require_ml=multiagent_require_ml_runtime,
        multiagent_min_votes=multiagent_min_votes_runtime,
        multiagent_min_score=multiagent_min_score_runtime,
        agent_w_trend=float(multiagent_weights_runtime.get("trend", 0.22)),
        agent_w_momentum=float(multiagent_weights_runtime.get("momentum", 0.18)),
        agent_w_structure=float(multiagent_weights_runtime.get("structure", 0.18)),
        agent_w_session=float(multiagent_weights_runtime.get("session", 0.10)),
        agent_w_regime=float(multiagent_weights_runtime.get("regime", 0.10)),
        agent_w_ml=float(multiagent_weights_runtime.get("ml", 0.22)),
        symbol=symbol,  # Pasar símbolo para detectar tipo de activo
        run_logger=backtest_run_logger,
        decision_recorder=backtest_decision_recorder,
    )

    progress_bar = st.progress(0)
    timer_placeholder = st.empty()
    progress_bar.progress(20)

    run_box = {"result": None, "error": None}

    def _run_bt():
        try:
            run_box["result"] = cerebro.run()
        except Exception as e:
            run_box["error"] = e

    bt_thread = threading.Thread(target=_run_bt, daemon=True)
    start_bt = time.perf_counter()
    bt_thread.start()
    while bt_thread.is_alive():
        elapsed = time.perf_counter() - start_bt
        timer_placeholder.info(f"⏱ Backtest ejecutándose... {elapsed:.1f}s")
        time.sleep(0.2)

    bt_thread.join()
    if run_box["error"] is not None:
        raise run_box["error"]

    res = run_box["result"]
    elapsed_total = time.perf_counter() - start_bt
    timer_placeholder.success(f"⏱ Backtest finalizado en {elapsed_total:.1f}s")
    progress_bar.progress(100)

    strat = res[0]
    final_value = cerebro.broker.getvalue()
    profit = final_value - start_cash
    profit_pct = (profit / start_cash) * 100

    dd = strat.analyzers.dd.get_analysis()
    max_dd_pct = (
        float(dd.get("max", {}).get("drawdown", 0.0) or 0.0)
        if isinstance(dd, dict)
        else 0.0
    )

    ta = strat.analyzers.ta.get_analysis()

    trades_list = strat.trades_log if hasattr(strat, "trades_log") else []
    closed_pnls = [
        float(t.get("pnl"))
        for t in trades_list
        if t.get("status") == "CLOSED" and t.get("pnl") is not None
    ]

    if closed_pnls:
        total_trades = len(closed_pnls)
        won = sum(1 for p in closed_pnls if p > 0)
        lost = sum(1 for p in closed_pnls if p < 0)
        gross_profit = float(sum(p for p in closed_pnls if p > 0))
        gross_loss = abs(float(sum(p for p in closed_pnls if p < 0)))
    else:
        total_trades = (
            int(ta.get("total", {}).get("closed", 0) or 0)
            if isinstance(ta, dict)
            else 0
        )
        won = int(ta.get("won", {}).get("total", 0) or 0) if isinstance(ta, dict) else 0
        lost = max(total_trades - won, 0)
        pnl_gross = ta.get("pnl", {}).get("gross", {}) if isinstance(ta, dict) else {}
        gross_profit = float(pnl_gross.get("profit", 0.0) or 0.0)
        gross_loss = abs(float(pnl_gross.get("loss", 0.0) or 0.0))

    pf = (gross_profit / gross_loss) if gross_loss > 0 else 0.0
    win_rate = (won / total_trades * 100.0) if total_trades > 0 else 0.0
    avg_win = (gross_profit / won) if won > 0 else 0.0
    avg_loss = (gross_loss / lost) if lost > 0 else 0.0
    expectancy = ((win_rate / 100.0) * avg_win) - ((1.0 - win_rate / 100.0) * avg_loss)

    sr = strat.analyzers.sharpe.get_analysis()
    sharpe = 0.0
    if isinstance(sr, dict):
        val = sr.get("sharperatio", 0.0)
        try:
            sharpe = float(val if val is not None else 0.0)
        except Exception:
            sharpe = 0.0
    if not np.isfinite(sharpe) or abs(sharpe) > 10:
        sharpe = 0.0

    ret = strat.analyzers.ret.get_analysis()
    total_return = profit_pct
    if isinstance(ret, dict):
        val = ret.get("rtot", None)
        try:
            total_return = (
                float(val if val is not None else (profit_pct / 100.0)) * 100.0
            )
        except Exception:
            total_return = profit_pct

    longs_count = sum(1 for t in trades_list if t.get("direction") == "LONG")
    shorts_count = sum(1 for t in trades_list if t.get("direction") == "SHORT")

    st.success("✅ Backtest completado")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Capital inicial", f"${start_cash:,.2f}")
    with col2:
        st.metric("Capital final", f"${final_value:,.2f}")
    with col3:
        st.metric("Rendimiento", f"{profit_pct:+.2f}%", f"${profit:,.2f}")

    colm1, colm2, colm3 = st.columns(3)
    with colm1:
        st.metric("Win rate", f"{win_rate:.1f}%")
    with colm2:
        st.metric("Profit factor", f"{pf:.2f}")
    with colm3:
        st.metric("Max drawdown", f"{max_dd_pct:.1f}%")
    st.write(
        f"Sharpe: {sharpe:.2f} | Return: {total_return:.2f}% | Trades: {total_trades} | Longs: {longs_count} | Shorts: {shorts_count}"
    )
    st.write(
        f"Expectancy: ${expectancy:.2f} | Avg Win: ${avg_win:.2f} | Avg Loss: ${avg_loss:.2f}"
    )

    learned_weights = None
    learned_gate = None
    if trades_list:
        df_tr = pd.DataFrame(trades_list)
        if (
            multiagent_enabled_runtime
            and not df_tr.empty
            and "ma_side_votes" in df_tr.columns
            and "pnl" in df_tr.columns
        ):
            st.subheader("🧠 Tablero Multiagente")
            df_closed = df_tr[df_tr.get("status", "") == "CLOSED"].copy()
            if not df_closed.empty:
                if "ma_side_score" in df_closed.columns:
                    df_closed["consensus_bucket"] = np.where(
                        df_closed["ma_side_score"].astype(float) >= 0.75,
                        "Alta convicción",
                        np.where(
                            df_closed["ma_side_score"].astype(float) >= 0.60,
                            "Convicción media",
                            "Convicción baja",
                        ),
                    )
                else:
                    df_closed["consensus_bucket"] = "N/A"

                if "ma_side_votes" in df_closed.columns:
                    vote_rows = []
                    for votes, grp in df_closed.groupby("ma_side_votes"):
                        pnl_vals = grp["pnl"].astype(float)
                        n = int(len(pnl_vals))
                        won_n = int((pnl_vals > 0).sum())
                        gross_p = float(pnl_vals[pnl_vals > 0].sum())
                        gross_l = abs(float(pnl_vals[pnl_vals < 0].sum()))
                        pf_votes = (
                            float(gross_p / gross_l)
                            if gross_l > 0
                            else (2.0 if gross_p > 0 else 0.0)
                        )
                        vote_rows.append(
                            {
                                "votos": int(votes),
                                "trades": n,
                                "win_rate": float((won_n / n) * 100.0)
                                if n > 0
                                else 0.0,
                                "profit_factor": pf_votes,
                                "expectancy": float(pnl_vals.mean()) if n > 0 else 0.0,
                            }
                        )
                    if vote_rows:
                        st.write("**Rendimiento por número de votos**")
                        st.dataframe(
                            pd.DataFrame(vote_rows).sort_values(
                                "votos", ascending=False
                            ),
                            use_container_width=True,
                        )

                learned = derive_agent_weights_from_trades(df_closed.to_dict("records"))
                if learned.get("found", False):
                    st.write("**Rendimiento por agente**")
                    st.dataframe(learned["table"], use_container_width=True)
                    learned_weights = learned.get("weights", None)

                    if learned_weights is not None and multiagent_auto_reweight_runtime:
                        if profile_key not in st.session_state.asset_configs:
                            st.session_state.asset_configs[profile_key] = {}
                        st.session_state.asset_configs[profile_key].update(
                            {
                                "agent_w_trend": float(
                                    learned_weights.get("trend", 0.22)
                                ),
                                "agent_w_momentum": float(
                                    learned_weights.get("momentum", 0.18)
                                ),
                                "agent_w_structure": float(
                                    learned_weights.get("structure", 0.18)
                                ),
                                "agent_w_session": float(
                                    learned_weights.get("session", 0.10)
                                ),
                                "agent_w_regime": float(
                                    learned_weights.get("regime", 0.10)
                                ),
                                "agent_w_ml": float(learned_weights.get("ml", 0.22)),
                            }
                        )
                        st.info(
                            "🔁 Pesos multiagente autoajustados con base en rendimiento del backtest cerrado."
                        )
                        st.caption(
                            f"Pesos -> Trend {learned_weights.get('trend', 0):.2f} | Momentum {learned_weights.get('momentum', 0):.2f} | "
                            f"Structure {learned_weights.get('structure', 0):.2f} | Session {learned_weights.get('session', 0):.2f} | "
                            f"Regime {learned_weights.get('regime', 0):.2f} | ML {learned_weights.get('ml', 0):.2f}"
                        )

                gate_opt = optimize_multiagent_gate_from_trades(
                    df_closed.to_dict("records"),
                    min_trades=40,
                )
                gate_wf = optimize_multiagent_gate_walkforward(
                    df_closed.to_dict("records"),
                    min_trades=60,
                    n_splits=3,
                )

                if gate_wf.get("found", False):
                    st.write("**Compuerta robusta Walk-Forward (train/validación)**")
                    st.dataframe(gate_wf["folds"], use_container_width=True)
                    st.dataframe(gate_wf["summary"].head(10), use_container_width=True)
                    wf_gate = gate_wf["recommended"]
                    st.success(
                        f"✅ WF recomendado -> votos>={wf_gate['min_votes']} | score>={wf_gate['min_score']:.2f} | "
                        f"PF val={wf_gate['val_profit_factor']:.2f} | Exp val={wf_gate['val_expectancy']:.2f}"
                    )
                    learned_gate = {
                        "min_votes": int(wf_gate["min_votes"]),
                        "min_score": float(wf_gate["min_score"]),
                        "folds": int(wf_gate.get("folds", 0)),
                        "val_profit_factor": float(
                            wf_gate.get("val_profit_factor", 0.0)
                        ),
                        "val_expectancy": float(wf_gate.get("val_expectancy", 0.0)),
                        "source": "walkforward",
                    }

                if gate_opt.get("found", False):
                    st.write("**Compuerta óptima de consenso (votos/score)**")
                    st.dataframe(gate_opt["table"].head(10), use_container_width=True)
                    best_gate = gate_opt["best"]
                    st.success(
                        f"🎯 Recomendado -> votos>={best_gate['min_votes']} | score>={best_gate['min_score']:.2f} | "
                        f"PF={best_gate['profit_factor']:.2f} | Exp={best_gate['expectancy']:.2f} | trades={best_gate['trades']}"
                    )
                    if learned_gate is None:
                        learned_gate = {
                            "min_votes": int(best_gate["min_votes"]),
                            "min_score": float(best_gate["min_score"]),
                            "folds": 0,
                            "val_profit_factor": 0.0,
                            "val_expectancy": 0.0,
                            "source": "in_sample",
                        }
                else:
                    st.caption(
                        f"Compuerta multiagente sin optimización robusta: {gate_opt.get('reason', 'N/A')}"
                    )

                if isinstance(learned_gate, dict) and multiagent_auto_gate_runtime:
                    if profile_key not in st.session_state.asset_configs:
                        st.session_state.asset_configs[profile_key] = {}
                    st.session_state.asset_configs[profile_key].update(
                        {
                            "multiagent_min_votes": int(learned_gate["min_votes"]),
                            "multiagent_min_score": float(learned_gate["min_score"]),
                        }
                    )
                    st.info(
                        f"🔁 Compuerta multiagente autoajustada ({learned_gate.get('source', 'N/A')}) para próxima corrida/live."
                    )

                if not gate_wf.get("found", False):
                    st.caption(
                        f"Walk-forward sin robustez suficiente: {gate_wf.get('reason', 'N/A')}"
                    )

    st.session_state.backtest_metrics = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": timeframe_str,
        "threshold_source": (
            "pre_autocalibration"
            if (
                isinstance(st.session_state.get("last_precalibration"), dict)
                and st.session_state.last_precalibration.get("found", False)
            )
            else threshold_state.get("source", "profile")
        ),
        "threshold_long_configured": float(ml_threshold),
        "threshold_short_configured": float(short_threshold),
        "threshold_long_active": float(runtime_threshold),
        "threshold_short_active": float(short_threshold_bt),
        "ml_min_confidence_active": float(runtime_ml_conf),
        "start_cash": float(start_cash),
        "final_value": float(final_value),
        "profit": float(profit),
        "profit_pct": float(profit_pct),
        "win_rate": float(win_rate),
        "profit_factor": float(pf),
        "expectancy": float(expectancy),
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "max_drawdown_pct": float(max_dd_pct),
        "sharpe": float(sharpe),
        "total_trades": int(total_trades),
        "return_pct": float(total_return),
        "longs": int(longs_count),
        "shorts": int(shorts_count),
        "multiagent_enabled": bool(multiagent_enabled_runtime),
        "multiagent_weights": (
            {k: float(v) for k, v in learned_weights.items()}
            if isinstance(learned_weights, dict)
            else {k: float(v) for k, v in multiagent_weights_runtime.items()}
        ),
        "multiagent_gate": (
            {
                "min_votes": int(learned_gate.get("min_votes")),
                "min_score": float(learned_gate.get("min_score")),
                "folds": int(learned_gate.get("folds", 0)),
                "val_profit_factor": float(learned_gate.get("val_profit_factor", 0.0)),
                "val_expectancy": float(learned_gate.get("val_expectancy", 0.0)),
                "source": learned_gate.get("source", "N/A"),
            }
            if isinstance(learned_gate, dict)
            else {
                "min_votes": int(multiagent_min_votes_runtime),
                "min_score": float(multiagent_min_score_runtime),
                "folds": 0,
                "val_profit_factor": 0.0,
                "val_expectancy": 0.0,
                "source": "profile",
            }
        ),
        "run_id": (
            backtest_run_logger.run_id if backtest_run_logger is not None else None
        ),
    }
    st.session_state.backtest_trades = trades_list
    if backtest_decision_recorder is not None:
        try:
            st.session_state.backtest_decisions = backtest_decision_recorder.to_frame()
        except Exception:
            st.session_state.backtest_decisions = None
    st.session_state.backtest_equity = (
        strat.equity if hasattr(strat, "equity") else None
    )

    if backtest_run_logger is not None:
        try:
            if backtest_decision_recorder is not None:
                backtest_decision_recorder.save(
                    backtest_run_logger, "decisions.parquet"
                )
            backtest_run_logger.save_csv("trades.csv", pd.DataFrame(trades_list))
            backtest_run_logger.save_json(
                "metrics.json", st.session_state.backtest_metrics
            )
            backtest_run_logger.finish("OK")
            st.caption(f"🧾 Run guardado: {backtest_run_logger.run_id}")
        except Exception as save_run_ex:
            st.warning(f"⚠️ No se pudo cerrar el run de backtest: {save_run_ex}")

    if len(df_bt) > 0:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=df_bt.index,
                y=df_bt["close"],
                name="Precio",
                mode="lines",
                line=dict(color="royalblue"),
            ),
            secondary_y=False,
        )
        equity = st.session_state.backtest_equity
        if equity and len(equity) == len(df_bt):
            fig.add_trace(
                go.Scatter(
                    x=df_bt.index,
                    y=equity,
                    name="Equity",
                    mode="lines",
                    line=dict(color="seagreen", dash="dash"),
                ),
                secondary_y=True,
            )
        if trades_list:
            long_x = [
                pd.to_datetime(t["datetime"])
                for t in trades_list
                if t.get("direction") == "LONG"
            ]
            long_y = [
                t["entry_price"] for t in trades_list if t.get("direction") == "LONG"
            ]
            short_x = [
                pd.to_datetime(t["datetime"])
                for t in trades_list
                if t.get("direction") == "SHORT"
            ]
            short_y = [
                t["entry_price"] for t in trades_list if t.get("direction") == "SHORT"
            ]
            if long_x:
                fig.add_trace(
                    go.Scatter(
                        x=long_x,
                        y=long_y,
                        name="Long entries",
                        mode="markers",
                        marker=dict(color="green", symbol="triangle-up", size=9),
                    ),
                    secondary_y=False,
                )
            if short_x:
                fig.add_trace(
                    go.Scatter(
                        x=short_x,
                        y=short_y,
                        name="Short entries",
                        mode="markers",
                        marker=dict(color="red", symbol="triangle-down", size=9),
                    ),
                    secondary_y=False,
                )
        fig.update_layout(
            title=f"Backtest ({symbol} {timeframe_str}) - Precio, Equity y Operaciones",
            legend=dict(orientation="h"),
        )
        fig.update_yaxes(title_text="Precio", secondary_y=False)
        fig.update_yaxes(title_text="Equity ($)", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

# -------------------------
# Exportación de métricas y operaciones a CSV + rendimiento por operación
# -------------------------
st.subheader("Exportar métricas y operaciones del backtest")
if st.session_state.backtest_metrics is not None:
    metrics_df = pd.DataFrame([st.session_state.backtest_metrics])
    st.dataframe(metrics_df, use_container_width=True)

    decisions_df = st.session_state.get("backtest_decisions")
    if decisions_df is None:
        decisions_df = pd.DataFrame()
    elif not isinstance(decisions_df, pd.DataFrame):
        decisions_df = pd.DataFrame(decisions_df)

    trades = st.session_state.backtest_trades or []
    trades_df = (
        pd.DataFrame(trades)
        if len(trades) > 0
        else pd.DataFrame(
            columns=[
                "datetime",
                "direction",
                "size",
                "entry_price",
                "sl",
                "tp",
                "status",
                "exit_price",
                "pnl",
            ]
        )
    )
    if "pnl" in trades_df.columns:
        if "size_exec" in trades_df.columns and "entry_price" in trades_df.columns:
            notional = trades_df["entry_price"] * trades_df["size_exec"]
            trades_df["rendimiento_pct"] = np.where(
                trades_df["pnl"].notna() & (notional > 0),
                (trades_df["pnl"] / notional) * 100.0,
                np.nan,
            )
        elif "size" in trades_df.columns:
            trades_df["rendimiento_pct"] = np.where(
                trades_df["pnl"].notna() & (trades_df["size"] > 0),
                (trades_df["pnl"] / trades_df["size"]) * 100.0,
                np.nan,
            )

    if len(trades_df) > 0:
        st.dataframe(trades_df.head(100), use_container_width=True)

    gate_summary_df = summarize_gate_counts(
        decisions_df, gate_col="primary_blocked_gate"
    )
    if not gate_summary_df.empty:
        with st.expander("🚧 Bloqueos agregados del backtest", expanded=False):
            st.dataframe(gate_summary_df, use_container_width=True)

    bt_agent_health_df = build_multiagent_health_table(trades_df)
    if not bt_agent_health_df.empty:
        with st.expander("🧠 Salud del multiagente en backtest", expanded=False):
            st.dataframe(bt_agent_health_df, use_container_width=True)

    if not decisions_df.empty:
        with st.expander("🧭 Trazas de decision del backtest", expanded=False):
            decisions_view = decisions_df.copy()
            if "extra" in decisions_view.columns:
                extra_norm = pd.json_normalize(decisions_view["extra"])
                if not extra_norm.empty:
                    decisions_view = pd.concat(
                        [decisions_view.drop(columns=["extra"]), extra_norm], axis=1
                    )
            preferred_cols = [
                "time",
                "decision_final",
                "raw_signal",
                "ml_prob",
                "primary_blocked_gate",
                "primary_reason_code",
                "threshold_source",
                "threshold_long_active",
                "threshold_short_active",
                "long_conf",
                "short_conf",
                "multiagent_long_votes",
                "multiagent_long_score",
                "multiagent_long_agents_label",
                "multiagent_short_votes",
                "multiagent_short_score",
                "multiagent_short_agents_label",
                "gates_passed",
                "gates_failed",
                "reason_codes",
            ]
            visible_cols = [c for c in preferred_cols if c in decisions_view.columns]
            st.dataframe(
                decisions_view[visible_cols].head(100)
                if visible_cols
                else decisions_view.head(100),
                use_container_width=True,
            )

    st.download_button(
        "⬇️ Descargar métricas (CSV)",
        data=metrics_df.to_csv(index=False).encode("utf-8"),
        file_name=f"metrics_{metrics_df.loc[0, 'symbol']}_{metrics_df.loc[0, 'timeframe']}.csv",
        mime="text/csv",
    )
    st.download_button(
        "⬇️ Descargar operaciones (CSV)",
        data=trades_df.to_csv(index=False).encode("utf-8"),
        file_name=f"trades_{metrics_df.loc[0, 'symbol']}_{metrics_df.loc[0, 'timeframe']}.csv",
        mime="text/csv",
    )
    if not decisions_df.empty:
        st.download_button(
            "⬇️ Descargar decisiones (CSV)",
            data=decisions_df.to_csv(index=False).encode("utf-8"),
            file_name=f"decisions_{metrics_df.loc[0, 'symbol']}_{metrics_df.loc[0, 'timeframe']}.csv",
            mime="text/csv",
        )

    export_dir = Path("exports")
    export_dir.mkdir(exist_ok=True)
    if auto_save_local:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mfile = (
            export_dir
            / f"metrics_{metrics_df.loc[0, 'symbol']}_{metrics_df.loc[0, 'timeframe']}_{ts}.csv"
        )
        tfile = (
            export_dir
            / f"trades_{metrics_df.loc[0, 'symbol']}_{metrics_df.loc[0, 'timeframe']}_{ts}.csv"
        )
        dfile = (
            export_dir
            / f"decisions_{metrics_df.loc[0, 'symbol']}_{metrics_df.loc[0, 'timeframe']}_{ts}.csv"
        )
        metrics_df.to_csv(mfile, index=False)
        trades_df.to_csv(tfile, index=False)
        if not decisions_df.empty:
            decisions_df.to_csv(dfile, index=False)
            st.success(
                f"💾 Guardado local: {mfile.name}, {tfile.name} y {dfile.name} en exports/"
            )
        else:
            st.success(f"💾 Guardado local: {mfile.name} y {tfile.name} en exports/")

# -------------------------
# Ejecución en vivo con filtros de sesión y riesgo
# -------------------------
st.subheader("🤖 Trading en Vivo - Scalping Automático")


def risk_ok(symbol, df_row, min_adx_runtime=None, max_vol_ratio_runtime=None):
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if info is None or tick is None:
        return False, "Sin info/tick", None

    spread = info.ask - info.bid

    # Detectar tipo de símbolo y calcular spread apropiado
    if "BTC" in symbol or "XBT" in symbol:
        # Bitcoin: spread en dólares
        spread_display = spread
        spread_unit = "USD"
        max_spread = 50.0  # $50 máximo para BTC
    elif "ETH" in symbol:
        # Ethereum: spread en dólares
        spread_display = spread
        spread_unit = "USD"
        max_spread = 5.0  # $5 máximo para ETH
    else:
        # Forex normal: spread en pips
        spread_display = spread / 0.0001
        spread_unit = "pips"
        max_spread = 2.5  # 2.5 pips máximo para forex

    if spread_display > max_spread:
        return (
            False,
            f"Spread alto ({spread_display:.1f} {spread_unit})",
            spread_display,
        )

    adx_limit = min_adx if min_adx_runtime is None else float(min_adx_runtime)
    vol_limit = (
        max_vol_ratio if max_vol_ratio_runtime is None else float(max_vol_ratio_runtime)
    )

    if df_row["adx"] < adx_limit:
        return False, f"ADX bajo ({df_row['adx']:.1f})", spread_display
    if df_row["volatility_ratio"] > vol_limit:
        return (
            False,
            f"Volatilidad alta ({df_row['volatility_ratio']:.2f})",
            spread_display,
        )
    if session_filter_enabled:
        if active_session == "London" and df_row["is_london"] != 1:
            return False, "Fuera de sesión London", spread_display
        if active_session == "NY" and df_row["is_ny"] != 1:
            return False, "Fuera de sesión NY", spread_display
    return True, f"✅ OK (Spread: {spread_display:.1f} {spread_unit})", spread_display


def get_live_features(symbol, timeframe):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 400)
    if rates is None or len(rates) < 100:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.set_index("time", inplace=True)
    df.rename(
        columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "tick_volume": "volume",
        },
        inplace=True,
    )
    df = add_features(df).dropna()
    return df


def place_order(
    symbol, action, sl_pts, tp_pts, lot=0.05, threshold=0.50, decision_trace=None
):
    # Verificar que AutoTrading esté habilitado
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        return False, {"retcode": 0, "comment": "Símbolo no encontrado"}

    if symbol_info.trade_mode != mt5.SYMBOL_TRADE_MODE_FULL:
        return False, {
            "retcode": 10027,
            "comment": "Trading no permitido para este símbolo",
        }

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return False, {"retcode": 0, "comment": "No tick"}

    price = tick.ask if action == "buy" else tick.bid
    sl = price - sl_pts if action == "buy" else price + sl_pts
    tp = price + tp_pts if action == "buy" else price - tp_pts

    # Detectar filling mode soportado por el símbolo
    filling_type = symbol_info.filling_mode
    if filling_type & 2 == 2:  # IOC (Immediate or Cancel)
        filling_mode = mt5.ORDER_FILLING_IOC
    elif filling_type & 1 == 1:  # FOK (Fill or Kill)
        filling_mode = mt5.ORDER_FILLING_FOK
    else:  # RETURN
        filling_mode = mt5.ORDER_FILLING_RETURN

    # Incluir threshold en el comentario para rastreo
    comment = f"hybrid_ML_{int(threshold * 100)}"

    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": max(lot, 0.01),
        "type": mt5.ORDER_TYPE_BUY if action == "buy" else mt5.ORDER_TYPE_SELL,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 10,
        "magic": 99001,
        "comment": comment,
        "type_filling": filling_mode,
    }
    res = mt5.order_send(req)
    if res is None:
        return False, {"retcode": 0, "comment": "order_send devolvió None"}

    success = res.retcode == mt5.TRADE_RETCODE_DONE

    if success:
        trade_record = {
            "ticket": res.order,
            "datetime_open": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "direction": "BUY" if action == "buy" else "SELL",
            "volume": max(lot, 0.01),
            "entry_price": price,
            "sl": sl,
            "tp": tp,
            "threshold_ml": threshold,
            "spread": tick.ask - tick.bid,
            "status": "OPEN",
            "datetime_close": None,
            "exit_price": None,
            "pnl": None,
            "pnl_pct": None,
            "duration_minutes": None,
            "close_reason": None,
        }
        if isinstance(decision_trace, dict):
            trade_record.update(
                {
                    "decision_action": decision_trace.get("action"),
                    "decision_context": decision_trace.get("context"),
                    "ml_prob": decision_trace.get("ml_prob"),
                    "primary_blocked_gate": decision_trace.get("primary_blocked_gate"),
                    "primary_reason_code": decision_trace.get("primary_reason_code"),
                    "threshold_source": decision_trace.get("threshold_source"),
                    "threshold_long_active": decision_trace.get(
                        "threshold_long_active"
                    ),
                    "threshold_short_active": decision_trace.get(
                        "threshold_short_active"
                    ),
                    "long_conf": decision_trace.get("long_conf"),
                    "short_conf": decision_trace.get("short_conf"),
                    "multiagent_long_votes": decision_trace.get(
                        "multiagent_long_votes"
                    ),
                    "multiagent_short_votes": decision_trace.get(
                        "multiagent_short_votes"
                    ),
                    "multiagent_long_score": decision_trace.get(
                        "multiagent_long_score"
                    ),
                    "multiagent_short_score": decision_trace.get(
                        "multiagent_short_score"
                    ),
                    "multiagent_long_agents": decision_trace.get(
                        "multiagent_long_agents_label"
                    ),
                    "multiagent_short_agents": decision_trace.get(
                        "multiagent_short_agents_label"
                    ),
                    "gates_passed": ",".join(decision_trace.get("gates_passed", [])),
                    "gates_failed": ",".join(decision_trace.get("gates_failed", [])),
                    "reason_codes": ",".join(decision_trace.get("reason_codes", [])),
                }
            )
        if "live_trades_history" not in st.session_state:
            st.session_state.live_trades_history = []
        st.session_state.live_trades_history.append(trade_record)

    return success, res


def close_position(ticket, symbol, close_reason="manual"):
    """Cierra una posición específica por ticket"""
    position = mt5.positions_get(ticket=ticket)
    if not position:
        return False, "Posición no encontrada"

    position = position[0]
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        return False, "Símbolo no disponible"

    # Detectar filling mode
    filling_type = symbol_info.filling_mode
    if filling_type & 2 == 2:
        filling_mode = mt5.ORDER_FILLING_IOC
    elif filling_type & 1 == 1:
        filling_mode = mt5.ORDER_FILLING_FOK
    else:
        filling_mode = mt5.ORDER_FILLING_RETURN

    # Determinar tipo de orden contraria
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return False, "No hay tick para cerrar"

    if position.type == mt5.ORDER_TYPE_BUY:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
    else:
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask

    close_request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": position.volume,
        "type": order_type,
        "position": ticket,
        "price": price,
        "deviation": 10,
        "magic": 99001,
        "comment": f"close_{close_reason}",
        "type_filling": filling_mode,
    }

    result = mt5.order_send(close_request)
    if result is None:
        return False, "order_send devolvió None al cerrar"

    success = result.retcode == mt5.TRADE_RETCODE_DONE

    if success and "live_trades_history" in st.session_state:
        for trade in st.session_state.live_trades_history:
            if trade["ticket"] == ticket and trade["status"] == "OPEN":
                close_time = datetime.now(timezone.utc)
                open_time = datetime.strptime(
                    trade["datetime_open"], "%Y-%m-%d %H:%M:%S"
                )
                open_time = open_time.replace(tzinfo=timezone.utc)
                duration = (close_time - open_time).total_seconds() / 60

                trade["status"] = "CLOSED"
                trade["datetime_close"] = close_time.strftime("%Y-%m-%d %H:%M:%S")
                trade["exit_price"] = price
                trade["pnl"] = position.profit
                trade["pnl_pct"] = (
                    (
                        position.profit
                        / (trade["entry_price"] * trade["volume"] * 100000)
                    )
                    * 100
                    if trade["entry_price"] > 0
                    else 0
                )
                trade["duration_minutes"] = duration
                trade["close_reason"] = close_reason
                break

    return success, result


# -------------------------
# Descarga de reporte de operaciones (siempre visible)
# -------------------------
st.markdown("---")
st.subheader("Descargar Reporte de Operaciones")

if (
    "live_trades_history" in st.session_state
    and len(st.session_state.live_trades_history) > 0
):
    df_report = pd.DataFrame(st.session_state.live_trades_history)
    live_gate_summary_df = summarize_gate_counts(
        df_report, gate_col="primary_blocked_gate"
    )
    live_agent_health_df = build_multiagent_health_table(df_report)

    total_ops = len(df_report)
    open_ops = len(df_report[df_report["status"] == "OPEN"])
    closed_ops = len(df_report[df_report["status"] == "CLOSED"])

    st.write(
        f"**Total operaciones registradas:** {total_ops} ({open_ops} abiertas, {closed_ops} cerradas)"
    )

    col1, col2 = st.columns(2)

    with col1:
        csv_data = df_report.to_csv(index=False).encode("utf-8")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="Descargar Reporte Completo (CSV)",
            data=csv_data,
            file_name=f"reporte_operaciones_{timestamp}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col2:
        if st.button("Limpiar Historial", use_container_width=True):
            st.session_state.live_trades_history = []
            st.success("Historial limpiado")
            st.rerun()

    if not live_gate_summary_df.empty:
        with st.expander("🚧 Bloqueos agregados del trading LIVE", expanded=False):
            st.dataframe(live_gate_summary_df, use_container_width=True)

    if not live_agent_health_df.empty:
        with st.expander("🧠 Salud del multiagente en LIVE", expanded=False):
            st.dataframe(live_agent_health_df, use_container_width=True)
else:
    st.info(
        "No hay operaciones registradas aun. El sistema guardara automaticamente todas las operaciones que realices."
    )

st.markdown("---")
st.subheader("Control de Trading en Vivo")

# Botones de control solo si no está corriendo o para detener
colLiveA, colLiveB = st.columns(2)
with colLiveA:
    start_live_disabled = bool(st.session_state.live_running) or bool(
        production_live_mode_runtime and not production_live_state.get("ready", False)
    )
    start_live = st.button(
        "🚀 Iniciar en vivo",
        type="primary",
        use_container_width=True,
        disabled=start_live_disabled,
    )
with colLiveB:
    stop_live = st.button(
        "⏹️ Detener en vivo",
        use_container_width=True,
        disabled=not st.session_state.live_running,
    )

# Monitor de estado en tiempo real
status_container = st.container()
log_container = st.container()

if start_live and st.session_state.connected and not st.session_state.live_running:
    if production_live_mode_runtime:
        if not production_live_state.get("ready", False):
            st.error("🛑 LIVE bloqueado por modo producción.")
            for err in production_live_state.get("reasons", []):
                st.caption(f"- {err}")
            st.stop()
        else:
            st.success(
                f"🛡️ Modo producción OK | WF PF={float(production_live_state.get('wf_pf', 0.0)):.2f} | folds={int(production_live_state.get('wf_folds', 0))}"
            )

    if health_block_red_runtime and health_state.get("status") == "RED":
        if auto_recovery_on_red_runtime:
            recovery_overrides = build_recovery_overrides(symbol, timeframe_str)
            cfg = current_profile_config()
            needs_recovery = any(cfg.get(k) != v for k, v in recovery_overrides.items())
            if needs_recovery:
                cfg.update(recovery_overrides)
                apply_profile_config(cfg, sync_widget_state=False)
                st.warning(
                    "🛟 Se aplicó auto-recuperación conservadora por salud roja. Revisa parámetros y vuelve a iniciar LIVE."
                )
                st.rerun()
        st.error("🛑 LIVE bloqueado: salud del modelo en rojo.")
        st.stop()

    if (
        pre_autocalibrate
        and st.session_state.df is not None
        and st.session_state.model is not None
        and st.session_state.features_cols is not None
    ):
        calib_live = run_pre_autocalibration(
            st.session_state.df,
            st.session_state.model,
            st.session_state.features_cols,
            timeframe_str,
            {
                "threshold": effective_ml_threshold,
                "short_threshold": effective_short_threshold,
                "ml_min_confidence": ml_min_confidence,
                "min_adx": min_adx,
                "sl_atr_mult": sl_atr_mult,
                "tp_atr_mult": tp_atr_mult,
                "ml_invert_signal": ml_invert_signal,
            },
        )
        st.session_state.last_precalibration = calib_live
        if calib_live.get("found", False):
            st.session_state.live_runtime_params = {
                "threshold": float(calib_live["threshold"]),
                "short_threshold": float(calib_live["short_threshold"]),
                "ml_min_confidence": float(calib_live["ml_min_confidence"]),
                "min_adx": int(calib_live["min_adx"]),
            }
            st.success(
                f"🧠 Autocalibración LIVE -> LONG {calib_live['threshold']:.2f} | SHORT {calib_live['short_threshold']:.2f} | ADX {calib_live['min_adx']}"
            )
        else:
            if strict_autocalibration:
                st.error(
                    "🛑 Inicio LIVE bloqueado: autocalibración sin resultado robusto."
                )
                st.stop()
            st.warning("⚠️ LIVE iniciado sin autocalibración robusta.")

    st.session_state.live_running = True
    st.session_state.live_iteration = 0
    st.session_state.last_check = datetime.now(timezone.utc)
    st.success("✅ Ejecución en vivo iniciada - El bot está operando automáticamente")
    st.rerun()

if stop_live and st.session_state.live_running:
    st.session_state.live_running = False
    st.warning("⏹️ Ejecución en vivo detenida")
    st.rerun()

if st.session_state.live_running:
    # Incrementar contador de iteraciones
    st.session_state.live_iteration = st.session_state.get("live_iteration", 0) + 1
    current_time = datetime.now(timezone.utc)

    # Guardia de seguridad en caliente (cada ciclo LIVE)
    live_prod_state = evaluate_production_live_readiness(
        st.session_state.get("backtest_metrics"),
        symbol,
        timeframe_str,
        require_wf=production_require_wf_runtime,
        min_wf_pf=production_min_wf_pf_runtime,
        min_wf_folds=production_min_wf_folds_runtime,
        internal_test_result=st.session_state.get("internal_test_last_result"),
        require_internal_test=production_require_internal_test_runtime,
        min_reliability_score=production_min_reliability_runtime,
    )

    if production_live_mode_runtime and not live_prod_state.get("ready", False):
        st.session_state.live_running = False
        st.error("🛑 LIVE auto-detenido: condiciones de producción no cumplidas.")
        for reason in live_prod_state.get("reasons", []):
            st.caption(f"- {reason}")
        st.rerun()

    if health_block_red_runtime and health_state.get("status") == "RED":
        if auto_recovery_on_red_runtime:
            recovery_overrides = build_recovery_overrides(symbol, timeframe_str)
            cfg = current_profile_config()
            needs_recovery = any(cfg.get(k) != v for k, v in recovery_overrides.items())
            if needs_recovery:
                cfg.update(recovery_overrides)
                apply_profile_config(cfg, sync_widget_state=False)
        st.session_state.live_running = False
        st.error("🛑 LIVE auto-detenido: salud del modelo en rojo.")
        st.caption("Se aplicó modo recuperación conservador si estaba habilitado.")
        st.rerun()

    with status_container:
        # Mostrar estado del bot
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🤖 Estado", "ACTIVO", delta="En ejecución")
        with col2:
            st.metric("🔄 Iteración", st.session_state.live_iteration)
        with col3:
            st.metric("⏰ Última revisión", current_time.strftime("%H:%M:%S"))
        with col4:
            st.metric("📊 Símbolo", symbol)

        # Monitor de posiciones abiertas
        st.write("---")
        st.subheader("💼 Posiciones Abiertas")
        positions = mt5.positions_get(symbol=symbol)

        if positions and len(positions) > 0:
            # Botones de gestión masiva
            col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)

            with col_btn1:
                if st.button(
                    "🔴 Cerrar TODAS", use_container_width=True, type="secondary"
                ):
                    closed = 0
                    for pos in positions:
                        success, _ = close_position(pos.ticket, symbol, "close_all")
                        if success:
                            closed += 1
                    st.success(f"✅ Cerradas {closed} de {len(positions)} posiciones")
                    time.sleep(1)
                    st.rerun()

            with col_btn2:
                if st.button("💚 Cerrar Rentables", use_container_width=True):
                    closed = 0
                    for pos in positions:
                        if pos.profit > 0:
                            success, _ = close_position(
                                pos.ticket, symbol, "take_profit"
                            )
                            if success:
                                closed += 1
                    st.success(f"✅ Cerradas {closed} posiciones rentables")
                    time.sleep(1)
                    st.rerun()

            with col_btn3:
                if st.button("🔻 Cerrar NO Rentables", use_container_width=True):
                    closed = 0
                    for pos in positions:
                        if pos.profit <= 0:
                            success, _ = close_position(pos.ticket, symbol, "stop_loss")
                            if success:
                                closed += 1
                    st.success(f"✅ Cerradas {closed} posiciones no rentables")
                    time.sleep(1)
                    st.rerun()

            st.write("")  # Espacio

            # Tabla de posiciones con botón de cierre individual
            for pos in positions:
                pos_type = "LONG 📈" if pos.type == mt5.ORDER_TYPE_BUY else "SHORT 📉"
                current_price = (
                    mt5.symbol_info_tick(symbol).bid
                    if pos.type == mt5.ORDER_TYPE_BUY
                    else mt5.symbol_info_tick(symbol).ask
                )
                profit_usd = pos.profit
                profit_color = "green" if profit_usd >= 0 else "red"

                # Formatear SL y TP
                sl_display = f"{pos.sl:.2f}" if pos.sl > 0 else "No"
                tp_display = f"{pos.tp:.2f}" if pos.tp > 0 else "No"

                # Extraer threshold del comentario si existe
                threshold_display = "N/A"
                if pos.comment and "hybrid_ML_" in pos.comment:
                    try:
                        thr_value = int(pos.comment.split("hybrid_ML_")[1])
                        threshold_display = f"{thr_value}%"
                    except Exception:
                        threshold_display = "N/A"

                # Calcular distancia a SL y TP
                if pos.sl > 0:
                    if pos.type == mt5.ORDER_TYPE_BUY:
                        sl_distance = ((current_price - pos.sl) / pos.price_open) * 100
                    else:
                        sl_distance = ((pos.sl - current_price) / pos.price_open) * 100
                    sl_info = f"{sl_display} ({sl_distance:+.2f}%)"
                else:
                    sl_info = "No"

                if pos.tp > 0:
                    if pos.type == mt5.ORDER_TYPE_BUY:
                        tp_distance = ((pos.tp - current_price) / pos.price_open) * 100
                    else:
                        tp_distance = ((current_price - pos.tp) / pos.price_open) * 100
                    tp_info = f"{tp_display} ({tp_distance:+.2f}%)"
                else:
                    tp_info = "No"

                # Calcular rendimiento porcentual
                profit_pct = (profit_usd / (pos.volume * pos.price_open)) * 100

                # Crear columnas para cada posición
                col_data, col_btn = st.columns([5, 1])

                with col_data:
                    st.markdown(f"""
                    **Ticket {pos.ticket}** | {pos_type} | **Lote:** {pos.volume} | **Threshold ML:** {threshold_display} | 
                    **Entrada:** {pos.price_open:.2f} | **Actual:** {current_price:.2f} | 
                    **SL:** {sl_info} | **TP:** {tp_info} | 
                    **P&L:** :{profit_color}[${profit_usd:.2f} ({profit_pct:+.2f}%)]
                    """)

                with col_btn:
                    if st.button(
                        "❌", key=f"close_{pos.ticket}", help="Cerrar esta posición"
                    ):
                        success, result = close_position(pos.ticket, symbol, "manual")
                        if success:
                            st.success(f"✅ Posición {pos.ticket} cerrada")
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error(
                                f"❌ Error al cerrar: {result.comment if hasattr(result, 'comment') else result}"
                            )

            st.write("---")

            # Calcular P&L total
            total_profit = sum([pos.profit for pos in positions])

            # Mostrar P&L total
            col_pnl1, col_pnl2, col_pnl3 = st.columns(3)
            with col_pnl1:
                st.metric("📊 Posiciones Abiertas", len(positions))
            with col_pnl2:
                delta_color = "normal" if total_profit >= 0 else "inverse"
                st.metric(
                    "💰 P&L Total",
                    f"${total_profit:.2f}",
                    delta=f"{'Ganancia' if total_profit >= 0 else 'Pérdida'}",
                )
            with col_pnl3:
                account_info = mt5.account_info()
                if account_info:
                    st.metric("💵 Balance", f"${account_info.balance:.2f}")

            # Reporte analítico detallado
            st.write("---")
            st.subheader("📊 Reporte Analítico Detallado")

            # Control de límite de posiciones
            usage_pct = (len(positions) / max_positions) * 100
            if usage_pct >= 100:
                st.error(
                    f"🚨 LÍMITE ALCANZADO: {len(positions)}/{max_positions} posiciones abiertas (100%)"
                )
            elif usage_pct >= 80:
                st.warning(
                    f"⚠️ CASI AL LÍMITE: {len(positions)}/{max_positions} posiciones abiertas ({usage_pct:.0f}%)"
                )
            elif usage_pct >= 60:
                st.info(
                    f"ℹ️ USO MODERADO: {len(positions)}/{max_positions} posiciones abiertas ({usage_pct:.0f}%)"
                )
            else:
                st.success(
                    f"✅ USO BAJO: {len(positions)}/{max_positions} posiciones abiertas ({usage_pct:.0f}%)"
                )

            # Análisis de posiciones
            longs = [p for p in positions if p.type == mt5.ORDER_TYPE_BUY]
            shorts = [p for p in positions if p.type == mt5.ORDER_TYPE_SELL]
            profitable = [p for p in positions if p.profit > 0]
            losing = [p for p in positions if p.profit <= 0]

            col_rep1, col_rep2, col_rep3, col_rep4, col_rep5 = st.columns(5)
            with col_rep1:
                st.metric(
                    "📈 Posiciones LONG",
                    len(longs),
                    delta=f"P&L: ${sum([p.profit for p in longs]):.2f}",
                )
            with col_rep2:
                st.metric(
                    "📉 Posiciones SHORT",
                    len(shorts),
                    delta=f"P&L: ${sum([p.profit for p in shorts]):.2f}",
                )
            with col_rep3:
                st.metric(
                    "💚 Rentables",
                    len(profitable),
                    delta=f"{(len(profitable) / len(positions) * 100) if positions else 0:.1f}%",
                )
            with col_rep4:
                st.metric(
                    "🔻 No Rentables",
                    len(losing),
                    delta=f"{(len(losing) / len(positions) * 100) if positions else 0:.1f}%",
                )
            with col_rep5:
                slots_available = max_positions - len(positions)
                slot_color = (
                    "🟢"
                    if slots_available > 3
                    else "🟡"
                    if slots_available > 1
                    else "🔴"
                )
                st.metric(
                    f"{slot_color} Capacidad libre",
                    f"{slots_available}/{max_positions}",
                    delta=f"{(slots_available / max_positions * 100):.0f}% disponible",
                )

            # Métricas avanzadas
            st.write("")
            col_adv1, col_adv2, col_adv3, col_adv4 = st.columns(4)

            if positions:
                avg_profit = total_profit / len(positions)
                max_profit_pos = max(positions, key=lambda p: p.profit)
                min_profit_pos = min(positions, key=lambda p: p.profit)
                total_volume = sum([p.volume for p in positions])

                with col_adv1:
                    st.metric("📊 P&L Promedio", f"${avg_profit:.2f}")
                with col_adv2:
                    st.metric(
                        "🏆 Mejor Posición",
                        f"${max_profit_pos.profit:.2f}",
                        delta=f"Ticket {max_profit_pos.ticket}",
                    )
                with col_adv3:
                    st.metric(
                        "📉 Peor Posición",
                        f"${min_profit_pos.profit:.2f}",
                        delta=f"Ticket {min_profit_pos.ticket}",
                    )
                with col_adv4:
                    st.metric("📦 Volumen Total", f"{total_volume:.2f} lotes")

                # Análisis por Threshold ML
                st.write("")
                st.write("**🎯 Análisis por Umbral ML:**")
                threshold_groups = {}
                for pos in positions:
                    if pos.comment and "hybrid_ML_" in pos.comment:
                        try:
                            thr = int(pos.comment.split("hybrid_ML_")[1])
                            if thr not in threshold_groups:
                                threshold_groups[thr] = []
                            threshold_groups[thr].append(pos)
                        except Exception:
                            pass

                if threshold_groups:
                    col_thr = st.columns(min(len(threshold_groups), 4))
                    for idx, (thr, pos_list) in enumerate(
                        sorted(threshold_groups.items())
                    ):
                        if idx < 4:
                            with col_thr[idx]:
                                thr_pnl = sum([p.profit for p in pos_list])
                                thr_color = "🟢" if thr_pnl > 0 else "🔴"
                                st.metric(
                                    f"{thr_color} Threshold {thr}%",
                                    f"{len(pos_list)} pos",
                                    delta=f"${thr_pnl:.2f}",
                                )

                # Exposición al riesgo
                st.write("")
                st.write("**⚠️ Gestión de Riesgo:**")
                account_info = mt5.account_info()
                if account_info:
                    equity = account_info.equity
                    risk_pct = (abs(total_profit) / equity) * 100 if equity > 0 else 0
                    margin_level = (
                        account_info.margin_level if account_info.margin > 0 else 0
                    )

                    col_risk1, col_risk2, col_risk3 = st.columns(3)
                    with col_risk1:
                        risk_status = (
                            "🟢 Bajo"
                            if risk_pct < 2
                            else "🟡 Medio"
                            if risk_pct < 5
                            else "🔴 Alto"
                        )
                        st.metric(
                            "Exposición al Riesgo",
                            f"{risk_pct:.2f}%",
                            delta=risk_status,
                        )
                    with col_risk2:
                        margin_status = (
                            "🟢 Seguro"
                            if margin_level > 200
                            else "🟡 Precaución"
                            if margin_level > 100
                            else "🔴 Peligro"
                        )
                        st.metric(
                            "Nivel de Margen",
                            f"{margin_level:.1f}%",
                            delta=margin_status,
                        )
                    with col_risk3:
                        st.metric("Equity", f"${equity:.2f}")
        else:
            st.info("ℹ️ No hay posiciones abiertas en este momento")

    live_df = get_live_features(symbol, tf_map[timeframe_str])

    if live_df is not None and len(live_df) > 10:
        row = live_df.iloc[-1]
        live_params = st.session_state.get("live_runtime_params", {})
        live_thr_runtime = float(live_params.get("threshold", effective_ml_threshold))
        live_short_thr_runtime = float(
            live_params.get("short_threshold", effective_short_threshold)
        )
        live_conf_runtime = float(
            live_params.get("ml_min_confidence", ml_min_confidence)
        )
        live_adx_runtime = float(live_params.get("min_adx", min_adx))
        live_threshold_state = build_threshold_state(
            configured_long=ml_threshold,
            configured_short=short_threshold,
            active_long=live_thr_runtime,
            active_short=live_short_thr_runtime,
            ml_min_confidence=live_conf_runtime,
            adaptive_enabled=use_adaptive_thresholds,
            adaptive_found=bool(
                st.session_state.ml_train_metrics is not None
                and st.session_state.ml_train_metrics.get("adaptive_found", False)
            ),
            source=(
                "pre_autocalibration_live"
                if isinstance(live_params, dict) and len(live_params) > 0
                else threshold_state.get("source", "profile")
            ),
        )

        ok, msg, spread_pips = risk_ok(
            symbol,
            row,
            min_adx_runtime=live_adx_runtime,
            max_vol_ratio_runtime=max_vol_ratio,
        )

        with log_container:
            st.write("---")
            st.write(f"**🕐 {current_time.strftime('%Y-%m-%d %H:%M:%S UTC')}**")

            # Información del mercado
            col_mkt1, col_mkt2, col_mkt3 = st.columns(3)
            with col_mkt1:
                st.write(f"💹 Precio: {row['close']:.5f}")
            with col_mkt2:
                st.write(f"📏 Spread: {spread_pips:.1f} pips" if spread_pips else "N/A")
            with col_mkt3:
                st.write(f"📊 ADX: {row['adx']:.1f}")

            live_history_rows = list(st.session_state.get("live_decision_history", []))
            blocked_gate_summary = summarize_blocked_gate(live_history_rows)
            if blocked_gate_summary is not None:
                st.caption(
                    f"Bloqueo dominante reciente: {blocked_gate_summary['gate']} "
                    f"({blocked_gate_summary['count']} veces en ultimas {blocked_gate_summary['window']} decisiones)"
                )

            tech_long = row["ema_9"] > row["ema_21"]
            tech_short = row["ema_9"] < row["ema_21"]
            ml_long = ml_short = False
            prob_up = None
            decision_live = None
            long_conf = 0
            short_conf = 0
            current_positions = mt5.positions_get(symbol=symbol)
            num_positions = len(current_positions) if current_positions else 0
            can_open_position = num_positions < max_positions

            # Estado de filtros
            if not ok:
                decision_trace_live = build_decision_trace(
                    context="live",
                    price=float(row["close"]),
                    prob_up=None,
                    tech_long=bool(tech_long),
                    tech_short=bool(tech_short),
                    ml_long=False,
                    ml_short=False,
                    long_conf=0,
                    short_conf=0,
                    confluence_min=int(confluence_min),
                    threshold_state=live_threshold_state,
                    multiagent_enabled=bool(multiagent_enabled_runtime),
                    multiagent_decision=None,
                    risk_ok_value=False,
                    risk_message=msg,
                    can_open_position=bool(can_open_position),
                )
                append_live_decision_trace(decision_trace_live)
                st.error(f"❌ Filtro no pasado: {msg}")
            else:
                st.success(f"{msg}")

                # Análisis técnico
                st.write(f"📈 EMA 9: {row['ema_9']:.5f} | EMA 21: {row['ema_21']:.5f}")
                st.write(
                    f"🎯 Señal Técnica: {'LONG ⬆️' if tech_long else 'SHORT ⬇️' if tech_short else 'NEUTRAL'}"
                )

                # Análisis ML
                if (
                    st.session_state.model is not None
                    and st.session_state.features_cols is not None
                ):
                    row_vals = []
                    for name in st.session_state.features_cols:
                        row_vals.append(row[name] if name in row.index else 0.0)
                    X = np.array([row_vals], dtype=float)
                    prob_up = st.session_state.model.predict_proba(X)[0, 1]
                    if ml_invert_signal:
                        prob_up = 1.0 - prob_up
                    live_thr = live_thr_runtime
                    live_short_thr = max(0.0, min(1.0, live_short_thr_runtime))
                    live_conf_ok = abs(prob_up - 0.5) >= live_conf_runtime
                    ml_long = (prob_up >= live_thr) and live_conf_ok
                    ml_short = (prob_up <= live_short_thr) and live_conf_ok

                    st.write(
                        f"🤖 ML Probabilidad UP: {prob_up:.2%} (Threshold: {live_thr:.2%}, SHORT: {live_short_thr:.2%}, Conf mín: {live_conf_runtime:.2%})"
                    )
                    st.write(
                        f"🤖 Señal ML: {'LONG ⬆️' if ml_long else 'SHORT ⬇️' if ml_short else 'NEUTRAL'}"
                    )

                decision_core_live = evaluate_hybrid_decision(
                    prob_up=prob_up,
                    threshold=live_thr_runtime,
                    short_threshold=live_short_thr_runtime,
                    ml_min_confidence=live_conf_runtime,
                    confluence_min=confluence_min,
                    tech_long=bool(tech_long),
                    tech_short=bool(tech_short),
                    macd_hist=float(row["macd_hist"]),
                    rsi=float(row["rsi"]),
                    bb_pos=float(row["bb_position"]),
                )
                prob_up = decision_core_live["prob_up"]
                ml_long = bool(decision_core_live["ml_long"])
                ml_short = bool(decision_core_live["ml_short"])
                long_conf = int(decision_core_live["long_conf"])
                short_conf = int(decision_core_live["short_conf"])
                go_long = bool(decision_core_live["go_long"])
                go_short = bool(decision_core_live["go_short"])

                if multiagent_enabled_runtime:
                    session_ok_live = True
                    if session_filter_enabled:
                        if active_session == "London":
                            session_ok_live = bool(row.get("is_london", 0) == 1)
                        elif active_session == "NY":
                            session_ok_live = bool(row.get("is_ny", 0) == 1)

                    decision_live = multiagent_vote_decision(
                        tech_long=bool(tech_long and long_conf >= confluence_min),
                        tech_short=bool(tech_short and short_conf >= confluence_min),
                        macd_hist=float(row["macd_hist"]),
                        rsi=float(row["rsi"]),
                        bb_pos=float(row["bb_position"]),
                        bb_width=float(row["bb_width"]),
                        volatility_ratio=float(row["volatility_ratio"]),
                        adx=float(row["adx"]),
                        trending=bool(row.get("trending", 0) == 1),
                        ranging=bool(row.get("ranging", 0) == 1),
                        session_ok=session_ok_live,
                        ml_long=bool(ml_long),
                        ml_short=bool(ml_short),
                        min_votes=int(multiagent_min_votes_runtime),
                        min_score=float(multiagent_min_score_runtime),
                        require_ml=bool(multiagent_require_ml_runtime),
                        weights=multiagent_weights_runtime,
                    )
                    go_long = bool(decision_live["go_long"])
                    go_short = bool(decision_live["go_short"])

                    st.write(
                        f"🧠 Multiagente -> LONG votos/score: {decision_live['long_votes']}/6 | {decision_live['long_score']:.2f} ; "
                        f"SHORT votos/score: {decision_live['short_votes']}/6 | {decision_live['short_score']:.2f}"
                    )
                    st.caption(
                        "Agentes: Trend, Momentum, Structure, Session, Regime, ML"
                    )

                decision_trace_live = build_decision_trace(
                    context="live",
                    price=float(row["close"]),
                    prob_up=prob_up,
                    tech_long=bool(tech_long),
                    tech_short=bool(tech_short),
                    ml_long=bool(ml_long),
                    ml_short=bool(ml_short),
                    long_conf=int(long_conf),
                    short_conf=int(short_conf),
                    confluence_min=int(confluence_min),
                    threshold_state=live_threshold_state,
                    multiagent_enabled=bool(multiagent_enabled_runtime),
                    multiagent_decision=decision_live,
                    risk_ok_value=bool(ok),
                    risk_message=msg,
                    can_open_position=bool(can_open_position),
                )
                append_live_decision_trace(decision_trace_live)

                with st.expander("🧭 Traza de decisión LIVE", expanded=False):
                    st.json(decision_trace_live)
                    if multiagent_enabled_runtime:
                        st.caption(
                            f"LONG agentes activos: {decision_trace_live.get('multiagent_long_agents_label', '-') or '-'}"
                        )
                        st.caption(
                            f"SHORT agentes activos: {decision_trace_live.get('multiagent_short_agents_label', '-') or '-'}"
                        )
                    if decision_trace_live.get("primary_blocked_gate"):
                        st.caption(
                            f"Bloqueo principal: {decision_trace_live.get('primary_blocked_gate')} | "
                            f"Razón: {decision_trace_live.get('primary_reason_code', '')}"
                        )

                if not can_open_position:
                    st.warning(
                        f"⚠️ Límite de posiciones alcanzado ({num_positions}/{max_positions}). No se abrirán nuevas operaciones."
                    )

                if (go_long or go_short) and can_open_position:
                    sl = sl_atr_mult * row["atr"]
                    tp = tp_atr_mult * row["atr"]

                    equity = st.session_state.get("account_balance", 10000.0)
                    lot = calculate_live_order_lot(
                        equity=equity,
                        risk_per_trade_pct=risk_per_trade,
                        sl_distance=sl,
                    )

                    if go_long:
                        st.info(
                            f"🔵 Ejecutando COMPRA | Lote: {lot:.2f} | SL: {sl:.5f} | TP: {tp:.5f} | Threshold: {live_thr:.2%}"
                        )
                        done, res = place_order(
                            symbol,
                            "buy",
                            sl,
                            tp,
                            lot=lot,
                            threshold=live_thr,
                            decision_trace=decision_trace_live,
                        )
                        if done:
                            st.success(
                                f"✅ COMPRA EXITOSA - Ticket: {res.order} | Threshold ML: {live_thr:.2%}"
                            )
                        else:
                            error_msg = f"❌ ERROR EN COMPRA: {res.comment if hasattr(res, 'comment') else res}"
                            if hasattr(res, "retcode") and res.retcode == 10027:
                                error_msg += "\n\n⚠️ **SOLUCIÓN**: En MT5, haz clic en el botón **'AutoTrading'** en la barra de herramientas (arriba). Debe estar VERDE para permitir trading automático."
                            st.error(error_msg)
                    elif go_short:
                        st.info(
                            f"🔴 Ejecutando VENTA | Lote: {lot:.2f} | SL: {sl:.5f} | TP: {tp:.5f} | Threshold: {live_thr:.2%}"
                        )
                        done, res = place_order(
                            symbol,
                            "sell",
                            sl,
                            tp,
                            lot=lot,
                            threshold=live_thr,
                            decision_trace=decision_trace_live,
                        )
                        if done:
                            st.success(
                                f"✅ VENTA EXITOSA - Ticket: {res.order} | Threshold ML: {live_thr:.2%}"
                            )
                        else:
                            error_msg = f"❌ ERROR EN VENTA: {res.comment if hasattr(res, 'comment') else res}"
                            if hasattr(res, "retcode") and res.retcode == 10027:
                                error_msg += "\n\n⚠️ **SOLUCIÓN**: En MT5, haz clic en el botón **'AutoTrading'** en la barra de herramientas (arriba). Debe estar VERDE para permitir trading automático."
                            st.error(error_msg)
                else:
                    blocked_hint = decision_trace_live.get("primary_blocked_gate", "")
                    if blocked_hint:
                        st.info(
                            f"⏸️ No hay señal de entrada | bloqueo principal: {blocked_hint}"
                        )
                    else:
                        st.info(
                            "⏸️ No hay señal de entrada (Técnico + ML deben coincidir)"
                        )

            hist_df = pd.DataFrame(st.session_state.get("live_decision_history", []))
            if not hist_df.empty:
                with st.expander(
                    "🗂️ Historial reciente de decisiones LIVE", expanded=False
                ):
                    preferred_live_cols = [
                        "context",
                        "action",
                        "ml_prob",
                        "primary_blocked_gate",
                        "primary_reason_code",
                        "threshold_source",
                        "threshold_long_active",
                        "threshold_short_active",
                        "long_conf",
                        "short_conf",
                        "multiagent_long_votes",
                        "multiagent_long_score",
                        "multiagent_long_agents_label",
                        "multiagent_short_votes",
                        "multiagent_short_score",
                        "multiagent_short_agents_label",
                        "gates_failed",
                    ]
                    visible_live_cols = [
                        c for c in preferred_live_cols if c in hist_df.columns
                    ]
                    st.dataframe(
                        hist_df[visible_live_cols].tail(20)
                        if visible_live_cols
                        else hist_df.tail(20),
                        use_container_width=True,
                    )
    else:
        with log_container:
            st.error("❌ Sin datos en vivo - Verifica conexión MT5")

    # Esperar antes de la próxima iteración
    st.info("⏳ Esperando 60 segundos para próxima revisión...")
    import time

    time.sleep(60)
    st.rerun()
else:
    if st.session_state.connected:
        st.info(
            "ℹ️ Bot en espera. Haz clic en '🚀 Iniciar en vivo' para comenzar trading automático"
        )
    else:
        st.warning("⚠️ Conecta primero a MT5 para usar trading en vivo")
