# app.py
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
from datetime import datetime, timezone
from pathlib import Path
import time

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
    "backtest_equity": None,
    "timeframe_str": "M5",
    "auto_connect_attempted": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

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
    symbol = st.text_input("Símbolo", value="EURUSD")
    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
    }
    timeframe_str = st.selectbox("Timeframe", list(tf_map.keys()), index=1)
    st.session_state.timeframe_str = timeframe_str
    n_bars = st.number_input(
        "Nº barras históricas", min_value=5000, max_value=300000, value=80000, step=5000
    )

    st.header("Sesiones de mercado (UTC)")
    session_filter_enabled = st.checkbox("Filtrar por sesión activa", value=True)
    active_session = st.selectbox("Sesión activa", ["Asian", "London", "NY"], index=1)

    st.header("Estrategia y riesgo (scalping)")
    min_adx = st.slider("ADX mínimo", 10, 40, 18, 1)
    max_vol_ratio = st.slider("Volatility ratio máx", 1.0, 5.0, 3.2, 0.1)
    sl_atr_mult = st.slider("SL (ATR x)", 1.0, 5.0, 1.3, 0.1)
    tp_atr_mult = st.slider("TP (ATR x)", 2.0, 12.0, 3.8, 0.2)
    trailing_enabled = st.checkbox("Usar trailing stop", value=True)
    trailing_mult = st.slider("Trailing (ATR x)", 0.5, 3.0, 1.1, 0.1)
    risk_per_trade = st.slider("Riesgo por trade (%)", 0.2, 2.0, 0.60, 0.05)
    commission = st.number_input("Comisión (decimal)", value=0.0002, format="%.6f")

    st.header("Umbral ML (agresividad)")
    ml_threshold = st.slider("Threshold ML", 0.40, 0.70, 0.50, 0.01)
    st.session_state.threshold = ml_threshold  # usar el valor del slider en toda la app

    st.header("Control de exposición")
    max_positions = st.slider("Máx posiciones abiertas", 1, 20, 6, 1)
    st.info(f"ℹ️ El bot no abrirá más de {max_positions} operaciones simultáneas")

    st.header("Ejecución realista")
    min_spread = st.number_input(
        "Spread máximo permitido", value=0.00025, format="%.6f"
    )
    coc_enabled = st.checkbox("Cerrar en la misma vela (Close-On-Candle)", value=True)
    slippage_perc = st.number_input(
        "Slippage perc (0.0001 = 0.01%)", value=0.0001, format="%.6f"
    )

    st.header("Exportación local")
    auto_save_local = st.checkbox(
        "Guardar CSV en carpeta exports/ automáticamente", value=True
    )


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
    if st.button("Descargar datos"):
        with st.status("📥 Descargando datos...", expanded=True) as status:
            df = fetch_rates(symbol, tf_map[timeframe_str], n_bars)
            st.session_state.df = df
            if df is not None:
                st.write(f"✅ Descargadas {len(df)} velas")
                st.write(f"📊 Rango: {df.index[0]} → {df.index[-1]}")
                status.update(label="✅ Datos descargados", state="complete")
            else:
                status.update(label="❌ Error en descarga", state="error")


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


# -------------------------
# Entrenamiento LightGBM (top-20 features) con threshold ajustable
# -------------------------
def train_lightgbm(df):
    df = df.copy().dropna()
    tf = st.session_state.get("timeframe_str", "H1")
    # Usa el threshold del slider para fijar tuned_thr
    tuned_thr = st.session_state.threshold
    if tf in ["M1", "M5"]:
        horizon, thr, lr, n_est1, n_est2 = 3, 0.0005, 0.015, 600, 900
    elif tf in ["M15", "M30"]:
        horizon, thr, lr, n_est1, n_est2 = 5, 0.0008, 0.02, 500, 700
    else:
        horizon, thr, lr, n_est1, n_est2 = 5, 0.0010, 0.02, 500, 700

    df["future_ret_h"] = df["close"].shift(-horizon) / df["close"] - 1.0
    df["target"] = (df["future_ret_h"] > thr).astype(int)
    df = df.dropna()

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

    model2 = lgb.LGBMClassifier(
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
    model2.fit(X_train[top_cols], y_train)
    test_proba = model2.predict_proba(X_test[top_cols])[:, 1]
    test_pred = (test_proba >= tuned_thr).astype(int)
    test_acc = (test_pred == y_test).mean()

    joblib.dump(model2, "hybrid_model.pkl")
    joblib.dump(top_cols, "hybrid_features.pkl")
    # persistir el threshold del slider
    st.session_state.threshold = tuned_thr

    return model2, top_cols, float(test_acc)


colTrain, colLoad = st.columns(2)
with colTrain:
    if st.session_state.df is not None and st.button("Entrenar modelo ML"):
        with st.status("🤖 Entrenando modelo ML...", expanded=True) as status:
            model, features_cols, test_acc = train_lightgbm(st.session_state.df)
            st.session_state.model = model
            st.session_state.features_cols = features_cols
            st.write(f"✅ Accuracy test: {test_acc:.2%}")
            st.write(f"✅ Features seleccionados (top-20): {len(features_cols)}")
            st.write(f"📝 Top-5: {', '.join(features_cols[:5])}")
            status.update(
                label=f"✅ Modelo entrenado (Acc: {test_acc:.2%})", state="complete"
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
    )


# -------------------------
# Estrategia de scalping: cierre garantizado y PnL
# -------------------------
class HybridStrategy(bt.Strategy):
    params = dict(
        min_adx=18,
        max_vol_ratio=3.2,
        sl_mult=1.3,
        tp_mult=3.8,
        trailing_enabled=True,
        trailing_mult=1.1,
        risk_pct=0.006,
        session="London",
        model=None,
        features_cols=None,
        threshold=0.55,
        cooldown_bars=2,
        max_trades_hour=12,
        slip_pts=0.5e-4,
        max_bars_open=48,  # 4 horas en M5, 2 días en H1
    )

    def __init__(self):
        d = self.datas[0]
        self.atr = d.atr
        self.adx = d.adx
        self.vol_ratio = d.volatility_ratio
        self.ema_9 = d.ema_9
        self.ema_21 = d.ema_21
        self.bb_pos = d.bb_position
        self.bb_width = d.bb_width
        self.is_london = d.is_london
        self.is_ny = d.is_ny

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

    def in_session(self):
        if self.p.session == "London":
            return self.is_london[0] == 1
        if self.p.session == "NY":
            return self.is_ny[0] == 1
        return True

    def notify_trade(self, trade):
        if trade.isclosed:
            dt = self.datas[0].datetime.datetime(0).isoformat()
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
        # Solo cerrar la posición actual si existe
        if self.position:
            self.close()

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
        if self.bb_width[0] < 0.01:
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
        if self.p.model is not None and self.p.features_cols is not None:
            row_vals = []
            for name in self.p.features_cols:
                try:
                    row_vals.append(getattr(self.datas[0], name)[0])
                except AttributeError:
                    row_vals.append(0.0)
            X = np.array([row_vals], dtype=float)
            prob_up = self.p.model.predict_proba(X)[0, 1]
            thr = self.p.threshold
            ml_long = prob_up >= thr
            ml_short = prob_up <= (1.0 - (thr - 0.5))

        go_long = tech_long and ml_long
        go_short = tech_short and ml_short

        price = self.datas[0].close[0]
        atr = self.atr[0] if self.atr[0] > 0 else 0.0005
        sl = self.p.sl_mult * atr
        tp = self.p.tp_mult * atr
        slip = self.p.slip_pts

        if not self.position:
            # Calcular size en lotes para forex
            # Size = (Capital * Risk%) / SL_distance_in_price
            sl_distance = sl  # distancia del SL en precio
            risk_amount = self.broker.getvalue() * self.p.risk_pct
            size = risk_amount / sl_distance

            # Limitar size a un mínimo y máximo razonable para forex
            size = max(0.01, min(size, 100.0))  # Entre 0.01 y 100 lotes

            if go_long:
                self.buy(size=size)
                self.entry_price = price
                self.entry_sl = price - sl
                self.entry_tp = price + tp
                self.entry_direction = "LONG"
                self.entry_size = size
                self.trades_log.append(
                    {
                        "datetime": dt.isoformat(),
                        "direction": "LONG",
                        "size": float(size),
                        "entry_price": float(price),
                        "sl": float(price - sl),
                        "tp": float(price + tp),
                        "status": "OPEN",
                    }
                )
                self.last_trade_bar = len(self)
                self.trades_in_hour += 1
                self.open_bars = 1

            elif go_short:
                self.sell(size=size)
                self.entry_price = price
                self.entry_sl = price + sl
                self.entry_tp = price - tp
                self.entry_direction = "SHORT"
                self.entry_size = size
                self.trades_log.append(
                    {
                        "datetime": dt.isoformat(),
                        "direction": "SHORT",
                        "size": float(size),
                        "entry_price": float(price),
                        "sl": float(price + sl),
                        "tp": float(price - tp),
                        "status": "OPEN",
                    }
                )
                self.last_trade_bar = len(self)
                self.trades_in_hour += 1
                self.open_bars = 1
        else:
            self.open_bars += 1

            # Verificar SL/TP usando high/low de la vela actual
            current_close = self.datas[0].close[0]
            current_high = self.datas[0].high[0]
            current_low = self.datas[0].low[0]

            should_close = False
            close_reason = ""

            if self.position.size > 0:  # LONG
                # Stop Loss - verifica si el low tocó el SL
                if current_low <= self.entry_sl:
                    should_close = True
                    close_reason = "SL"
                # Take Profit - verifica si el high tocó el TP
                elif current_high >= self.entry_tp:
                    should_close = True
                    close_reason = "TP"

            elif self.position.size < 0:  # SHORT
                # Stop Loss - verifica si el high tocó el SL
                if current_high >= self.entry_sl:
                    should_close = True
                    close_reason = "SL"
                # Take Profit - verifica si el low tocó el TP
                elif current_low <= self.entry_tp:
                    should_close = True
                    close_reason = "TP"

            # Cierre por tiempo máximo
            if self.open_bars >= self.p.max_bars_open:
                should_close = True
                close_reason = "TIME"

            # Ejecutar cierre si es necesario
            if should_close:
                self.close()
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
if st.session_state.df is not None and st.button("Ejecutar backtest híbrido"):
    df_bt = st.session_state.df.dropna().copy()
    datafeed = PandasDataWithFeatures(dataname=df_bt)
    cerebro = bt.Cerebro()
    cerebro.adddata(datafeed)

    cerebro.addanalyzer(
        bt.analyzers.SharpeRatio, _name="sharpe", timeframe=bt.TimeFrame.Days
    )
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="ta")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="ret")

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
        min_adx=min_adx,
        max_vol_ratio=max_vol_ratio,
        sl_mult=sl_atr_mult,
        tp_mult=tp_atr_mult,
        trailing_enabled=trailing_enabled,
        trailing_mult=trailing_mult,
        risk_pct=risk_per_trade / 100.0,
        session=active_session if session_filter_enabled else "None",
        model=st.session_state.model,
        features_cols=st.session_state.features_cols,
        threshold=st.session_state.threshold,
    )

    progress_bar = st.progress(0)
    progress_bar.progress(25)
    res = cerebro.run()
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
    total_trades = (
        int(ta.get("total", {}).get("closed", 0) or 0) if isinstance(ta, dict) else 0
    )
    won = int(ta.get("won", {}).get("total", 0) or 0) if isinstance(ta, dict) else 0
    pnl_gross = ta.get("pnl", {}).get("gross", {}) if isinstance(ta, dict) else {}
    gross_profit = float(pnl_gross.get("profit", 0.0) or 0.0)
    gross_loss = abs(float(pnl_gross.get("loss", 0.0) or 0.0))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else 0.0
    win_rate = (won / total_trades * 100.0) if total_trades > 0 else 0.0

    sr = strat.analyzers.sharpe.get_analysis()
    sharpe = 0.0
    if isinstance(sr, dict):
        val = sr.get("sharperatio", 0.0)
        try:
            sharpe = float(val if val is not None else 0.0)
        except:
            sharpe = 0.0

    ret = strat.analyzers.ret.get_analysis()
    total_return = profit_pct
    if isinstance(ret, dict):
        val = ret.get("rtot", None)
        try:
            total_return = (
                float(val if val is not None else (profit_pct / 100.0)) * 100.0
            )
        except:
            total_return = profit_pct

    trades_list = strat.trades_log if hasattr(strat, "trades_log") else []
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

    st.session_state.backtest_metrics = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": timeframe_str,
        "start_cash": float(start_cash),
        "final_value": float(final_value),
        "profit": float(profit),
        "profit_pct": float(profit_pct),
        "win_rate": float(win_rate),
        "profit_factor": float(pf),
        "max_drawdown_pct": float(max_dd_pct),
        "sharpe": float(sharpe),
        "total_trades": int(total_trades),
        "return_pct": float(total_return),
        "longs": int(longs_count),
        "shorts": int(shorts_count),
    }
    st.session_state.backtest_trades = trades_list
    st.session_state.backtest_equity = (
        strat.equity if hasattr(strat, "equity") else None
    )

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
    if "pnl" in trades_df.columns and "size" in trades_df.columns:
        trades_df["rendimiento_pct"] = np.where(
            trades_df["pnl"].notna() & (trades_df["size"] > 0),
            (trades_df["pnl"] / trades_df["size"]) * 100.0,
            np.nan,
        )

    if len(trades_df) > 0:
        st.dataframe(trades_df.head(100), use_container_width=True)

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
        metrics_df.to_csv(mfile, index=False)
        trades_df.to_csv(tfile, index=False)
        st.success(f"💾 Guardado local: {mfile.name} y {tfile.name} en exports/")

# -------------------------
# Ejecución en vivo con filtros de sesión y riesgo
# -------------------------
st.subheader("🤖 Trading en Vivo - Scalping Automático")


def risk_ok(symbol, df_row):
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

    if df_row["adx"] < min_adx:
        return False, f"ADX bajo ({df_row['adx']:.1f})", spread_display
    if df_row["volatility_ratio"] > max_vol_ratio:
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


def place_order(symbol, action, sl_pts, tp_pts, lot=0.05, threshold=0.50):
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
    return res.retcode == mt5.TRADE_RETCODE_DONE, res


def close_position(ticket, symbol):
    """Cierra una posición específica por ticket"""
    position = mt5.positions_get(ticket=ticket)
    if not position:
        return False, "Posición no encontrada"

    position = position[0]
    symbol_info = mt5.symbol_info(symbol)

    # Detectar filling mode
    filling_type = symbol_info.filling_mode
    if filling_type & 2 == 2:
        filling_mode = mt5.ORDER_FILLING_IOC
    elif filling_type & 1 == 1:
        filling_mode = mt5.ORDER_FILLING_FOK
    else:
        filling_mode = mt5.ORDER_FILLING_RETURN

    # Determinar tipo de orden contraria
    if position.type == mt5.ORDER_TYPE_BUY:
        order_type = mt5.ORDER_TYPE_SELL
        price = mt5.symbol_info_tick(symbol).bid
    else:
        order_type = mt5.ORDER_TYPE_BUY
        price = mt5.symbol_info_tick(symbol).ask

    close_request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": position.volume,
        "type": order_type,
        "position": ticket,
        "price": price,
        "deviation": 10,
        "magic": 99001,
        "comment": "close_manual",
        "type_filling": filling_mode,
    }

    result = mt5.order_send(close_request)
    return result.retcode == mt5.TRADE_RETCODE_DONE, result


colLiveA, colLiveB = st.columns(2)
with colLiveA:
    start_live = st.button(
        "🚀 Iniciar en vivo", type="primary", use_container_width=True
    )
with colLiveB:
    stop_live = st.button("⏹️ Detener en vivo", use_container_width=True)

# Monitor de estado en tiempo real
status_container = st.container()
log_container = st.container()

if start_live and st.session_state.connected:
    st.session_state.live_running = True
    st.session_state.live_iteration = 0
    st.session_state.last_check = datetime.now(timezone.utc)
    st.success("✅ Ejecución en vivo iniciada - El bot está operando automáticamente")

if stop_live:
    st.session_state.live_running = False
    st.warning("⏹️ Ejecución en vivo detenida")

if st.session_state.live_running:
    # Incrementar contador de iteraciones
    st.session_state.live_iteration = st.session_state.get("live_iteration", 0) + 1
    current_time = datetime.now(timezone.utc)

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
                        success, _ = close_position(pos.ticket, symbol)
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
                            success, _ = close_position(pos.ticket, symbol)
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
                            success, _ = close_position(pos.ticket, symbol)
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
                    except:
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
                        success, result = close_position(pos.ticket, symbol)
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
                        except:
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
        ok, msg, spread_pips = risk_ok(symbol, row)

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

            # Estado de filtros
            if not ok:
                st.error(f"❌ Filtro no pasado: {msg}")
            else:
                st.success(f"{msg}")

                # Análisis técnico
                tech_long = row["ema_9"] > row["ema_21"]
                tech_short = row["ema_9"] < row["ema_21"]

                st.write(f"📈 EMA 9: {row['ema_9']:.5f} | EMA 21: {row['ema_21']:.5f}")
                st.write(
                    f"🎯 Señal Técnica: {'LONG ⬆️' if tech_long else 'SHORT ⬇️' if tech_short else 'NEUTRAL'}"
                )

                # Análisis ML
                ml_long = ml_short = False
                if (
                    st.session_state.model is not None
                    and st.session_state.features_cols is not None
                ):
                    row_vals = []
                    for name in st.session_state.features_cols:
                        row_vals.append(row[name] if name in row.index else 0.0)
                    X = np.array([row_vals], dtype=float)
                    prob_up = st.session_state.model.predict_proba(X)[0, 1]
                    live_thr = st.session_state.threshold
                    ml_long = prob_up >= live_thr
                    ml_short = prob_up <= (1.0 - (live_thr - 0.5))

                    st.write(
                        f"🤖 ML Probabilidad UP: {prob_up:.2%} (Threshold: {live_thr:.2%})"
                    )
                    st.write(
                        f"🤖 Señal ML: {'LONG ⬆️' if ml_long else 'SHORT ⬇️' if ml_short else 'NEUTRAL'}"
                    )

                go_long = tech_long and ml_long
                go_short = tech_short and ml_short

                # Verificar límite de posiciones abiertas
                current_positions = mt5.positions_get(symbol=symbol)
                num_positions = len(current_positions) if current_positions else 0
                can_open_position = num_positions < max_positions

                if not can_open_position:
                    st.warning(
                        f"⚠️ Límite de posiciones alcanzado ({num_positions}/{max_positions}). No se abrirán nuevas operaciones."
                    )

                if (go_long or go_short) and can_open_position:
                    sl = sl_atr_mult * row["atr"]
                    tp = tp_atr_mult * row["atr"]

                    equity = st.session_state.get("account_balance", 10000.0)
                    risk_amount = equity * (risk_per_trade / 100.0)
                    sl_distance = sl
                    lot = risk_amount / (sl_distance * 10000)
                    lot = max(min(lot, 10.0), 0.01)

                    if go_long:
                        st.info(
                            f"🔵 Ejecutando COMPRA | Lote: {lot:.2f} | SL: {sl:.5f} | TP: {tp:.5f} | Threshold: {live_thr:.2%}"
                        )
                        done, res = place_order(
                            symbol, "buy", sl, tp, lot=lot, threshold=live_thr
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
                            symbol, "sell", sl, tp, lot=lot, threshold=live_thr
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
                    st.info("⏸️ No hay señal de entrada (Técnico + ML deben coincidir)")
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
