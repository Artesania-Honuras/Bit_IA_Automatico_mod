"""
Bot Auto V2 - Estrategia EMA Crossover Mejorada con Filtros
===========================================================
Estrategia optimizada:
- EMA9/21 crossover + RSI 55/45 + EMA50 filtro + ADX > 20 + ATR dinámico
"""

import streamlit as st
import pandas as pd
import numpy as np
import MetaTrader5 as mt5

st.set_page_config(page_title="Bot Auto V2", layout="wide")
st.title("🤖 Bot Auto V2 - EMA + RSI + ADX + ATR")

# ==================== PARÁMETROS DEFAULT ====================
if "params" not in st.session_state:
    st.session_state.params = {
        "ema_fast": 9,
        "ema_slow": 21,
        "ema_trend": 50,
        "rsi_period": 14,
        "rsi_long": 55,
        "rsi_short": 45,
        "atr_period": 14,
        "adx_period": 14,
        "adx_min": 20,
        "sl_atr_mult": 1.5,
        "tp_atr_mult": 3.0,
        "lot_size": 0.1,
        "trailing_enabled": False,
        "trailing_start_pct": 1.0,
        "trailing_step_pct": 0.2,
    }

PARAMS = st.session_state.params

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("⚙️ Configuración")
    symbol = st.text_input("Símbolo", value="EURUSD")
    timeframe = st.selectbox("Timeframe", ["M1", "M5", "M15", "H1"], index=1)
    n_bars = st.number_input("Velas", value=500, step=100)
    lot_size = st.number_input("Lote", value=0.1, step=0.01)
    PARAMS["lot_size"] = lot_size

    st.markdown("---")
    st.markdown("### 📈 EMAs")
    PARAMS["ema_fast"] = st.number_input("EMA Fast", value=PARAMS["ema_fast"], step=1)
    PARAMS["ema_slow"] = st.number_input("EMA Slow", value=PARAMS["ema_slow"], step=1)
    PARAMS["ema_trend"] = st.number_input(
        "EMA Trend", value=PARAMS["ema_trend"], step=5
    )

    st.markdown("### 🎯 RSI")
    PARAMS["rsi_period"] = st.number_input(
        "RSI Period", value=PARAMS["rsi_period"], step=1
    )
    PARAMS["rsi_long"] = st.slider("RSI Long (comprar)", 45, 70, PARAMS["rsi_long"])
    PARAMS["rsi_short"] = st.slider("RSI Short (vender)", 30, 55, PARAMS["rsi_short"])

    st.markdown("### 🌊 ADX")
    PARAMS["adx_period"] = st.number_input(
        "ADX Period", value=PARAMS["adx_period"], step=1
    )
    PARAMS["adx_min"] = st.slider("ADX Mínimo", 10, 40, PARAMS["adx_min"])

    st.markdown("### 🛡️ SL / TP (ATR)")
    PARAMS["sl_atr_mult"] = st.slider("SL (ATR×)", 0.5, 3.0, PARAMS["sl_atr_mult"], 0.1)
    PARAMS["tp_atr_mult"] = st.slider("TP (ATR×)", 1.0, 5.0, PARAMS["tp_atr_mult"], 0.1)

    st.markdown("### 🔄 Trailing Stop")
    PARAMS["trailing_enabled"] = st.checkbox(
        "Activar Trailing", value=PARAMS["trailing_enabled"]
    )
    if PARAMS["trailing_enabled"]:
        PARAMS["trailing_start_pct"] = st.slider(
            "Inicio Trailing (%)", 0.5, 3.0, PARAMS["trailing_start_pct"], 0.1
        )
        PARAMS["trailing_step_pct"] = st.slider(
            "Paso Trailing (%)", 0.1, 1.0, PARAMS["trailing_step_pct"], 0.05
        )

    st.markdown("---")
    st.caption(f"ADX: {PARAMS['adx_period']} | Min: {PARAMS['adx_min']}")
    st.caption(f"ATR SL: ×{PARAMS['sl_atr_mult']} | TP: ×{PARAMS['tp_atr_mult']}")
    if PARAMS["trailing_enabled"]:
        st.caption(
            f"Trailing: {PARAMS['trailing_start_pct']}% / {PARAMS['trailing_step_pct']}%"
        )


def conectar_mt5():
    if not mt5.initialize():
        st.error("❌ Error al conectar MT5")
        return False
    if mt5.account_info() is None:
        st.error("❌ No hay cuenta conectada")
        return False
    return True


def obtener_datos(symbol, timeframe, n_bars):
    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "H1": mt5.TIMEFRAME_H1,
    }
    rates = mt5.copy_rates_from_pos(
        symbol, tf_map.get(timeframe, mt5.TIMEFRAME_M5), 0, n_bars
    )
    if rates is None:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


def calcular_indicadores(df):
    df = df.copy()
    p = PARAMS

    df["ema9"] = df["close"].ewm(span=p["ema_fast"], adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=p["ema_slow"], adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=p["ema_trend"], adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=p["rsi_period"]).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=p["rsi_period"]).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss))

    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = true_range.rolling(window=p["atr_period"]).mean()

    plus_dm = df["high"].diff().clip(lower=0)
    minus_dm = (-df["low"].diff()).clip(lower=0)
    atr_adx = df["atr"].rolling(window=p["adx_period"]).mean()
    plus_di = 100 * plus_dm.rolling(window=p["adx_period"]).mean() / atr_adx
    minus_di = 100 * minus_dm.rolling(window=p["adx_period"]).mean() / atr_adx
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    df["adx"] = dx.rolling(window=p["adx_period"]).mean()

    return df


def generar_senal(df):
    if len(df) < 2:
        return "ESPERAR", None, None

    ultimo = df.iloc[-1]
    anterior = df.iloc[-2]
    p = PARAMS

    precio_sobre_ema50 = ultimo["close"] > ultimo["ema50"]
    precio_bajo_ema50 = ultimo["close"] < ultimo["ema50"]
    adx_fuerte = ultimo["adx"] > p["adx_min"]

    long_signal = (
        anterior["ema9"] <= anterior["ema21"]
        and ultimo["ema9"] > ultimo["ema21"]
        and ultimo["rsi"] > p["rsi_long"]
        and precio_sobre_ema50
        and adx_fuerte
    )

    short_signal = (
        anterior["ema9"] >= anterior["ema21"]
        and ultimo["ema9"] < ultimo["ema21"]
        and ultimo["rsi"] < p["rsi_short"]
        and precio_bajo_ema50
        and adx_fuerte
    )

    if long_signal:
        sl = ultimo["close"] - (ultimo["atr"] * p["sl_atr_mult"])
        tp = ultimo["close"] + (ultimo["atr"] * p["tp_atr_mult"])
        return "LARGO", sl, tp
    elif short_signal:
        sl = ultimo["close"] + (ultimo["atr"] * p["sl_atr_mult"])
        tp = ultimo["close"] - (ultimo["atr"] * p["tp_atr_mult"])
        return "CORTO", sl, tp
    return "ESPERAR", None, None


def ejecutar_operacion(symbol, senal, precio, atr):
    p = PARAMS
    sl_atr = atr * p["sl_atr_mult"]
    tp_atr = atr * p["tp_atr_mult"]

    if senal == "LARGO":
        sl = precio - sl_atr
        tp = precio + tp_atr
        tipo = mt5.ORDER_TYPE_BUY
    else:
        sl = precio + sl_atr
        tp = precio - tp_atr
        tipo = mt5.ORDER_TYPE_SELL

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": p["lot_size"],
        "type": tipo,
        "price": precio,
        "sl": sl,
        "tp": tp,
        "deviation": 20,
        "magic": 234000,
        "comment": f"BotAutoV2 {senal}",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    return mt5.order_send(request)


# ==================== MAIN ====================
st.header("🔌 Conexión")
if st.button("🔌 Conectar MT5"):
    if conectar_mt5():
        account = mt5.account_info()
        st.success(f"✅ Conectado! Balance: ${account.balance:,.2f}")

st.header("📈 Análisis")

if mt5.terminal_info() is None:
    st.warning("⚠️ Conecta MT5 primero")
else:
    df = obtener_datos(symbol, timeframe, int(n_bars))

    if df is not None:
        df = calcular_indicadores(df)

        st.subheader("Últimas 5 velas")
        cols = ["time", "close", "ema9", "ema21", "ema50", "rsi", "adx", "atr"]
        st.dataframe(df[cols].tail(), use_container_width=True)

        senal, sl, tp = generar_senal(df)
        ultimo = df.iloc[-1]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("EMA9", f"{ultimo['ema9']:.5f}")
        col2.metric("EMA21", f"{ultimo['ema21']:.5f}")
        col3.metric("RSI", f"{ultimo['rsi']:.1f}")
        col4.metric("ADX", f"{ultimo['adx']:.1f}" if pd.notna(ultimo["adx"]) else "N/A")

        col5, col6, col7 = st.columns(3)
        trend = "🟢 Alcista" if ultimo["close"] > ultimo["ema50"] else "🔴 Bajista"
        col5.metric("Precio/EMA50", f"{ultimo['close']:.5f}", trend)
        col6.metric("ATR", f"{ultimo['atr']:.5f}" if pd.notna(ultimo["atr"]) else "N/A")
        col7.metric(
            "Trailing",
            "✅ Activado" if PARAMS["trailing_enabled"] else "❌ Desactivado",
        )

        st.subheader("🎯 Señal")

        if senal == "LARGO":
            st.success("🟢 **COMPRAR**")
            st.info(f"Precio: {ultimo['close']:.5f}")
            st.info(f"SL: {sl:.5f} (ATR×{PARAMS['sl_atr_mult']})")
            st.info(f"TP: {tp:.5f} (ATR×{PARAMS['tp_atr_mult']})")
            if PARAMS["trailing_enabled"]:
                st.info(
                    f"🔄 Trailing: {PARAMS['trailing_start_pct']}% / {PARAMS['trailing_step_pct']}%"
                )

            if st.button("🚀 Comprar", type="primary"):
                result = ejecutar_operacion(
                    symbol, "LARGO", ultimo["close"], ultimo["atr"]
                )
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    st.success("✅ Orden ejecutada!")
                else:
                    st.error(f"❌ Error: {result.comment}")

        elif senal == "CORTO":
            st.error("🔴 **VENDER**")
            st.info(f"Precio: {ultimo['close']:.5f}")
            st.info(f"SL: {sl:.5f} (ATR×{PARAMS['sl_atr_mult']})")
            st.info(f"TP: {tp:.5f} (ATR×{PARAMS['tp_atr_mult']})")
            if PARAMS["trailing_enabled"]:
                st.info(
                    f"🔄 Trailing: {PARAMS['trailing_start_pct']}% / {PARAMS['trailing_step_pct']}%"
                )

            if st.button("🚀 Vender", type="primary"):
                result = ejecutar_operacion(
                    symbol, "CORTO", ultimo["close"], ultimo["atr"]
                )
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    st.success("✅ Orden ejecutada!")
                else:
                    st.error(f"❌ Error: {result.comment}")

        else:
            st.warning("⏸️ SIN SEÑAL")
            razones = []
            if ultimo["adx"] < PARAMS["adx_min"]:
                razones.append(f"ADX={ultimo['adx']:.1f} < {PARAMS['adx_min']}")
            if ultimo["close"] < ultimo["ema50"]:
                razones.append("Precio bajo EMA50")
            for r in razones:
                st.caption(f"• {r}")

        st.subheader("📊 Chart")
        chart_data = df[["time", "close", "ema9", "ema21", "ema50"]].tail(100)
        st.line_chart(chart_data.set_index("time"))
    else:
        st.error("❌ Error al obtener datos")

st.markdown("---")
st.caption("Bot Auto V2 - EMA + RSI + ADX + ATR")

mt5.shutdown()
