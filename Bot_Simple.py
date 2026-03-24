"""
Bot de Trading Simple - Estrategia EMA Crossover con RSI
=========================================================
Basado en estrategias profesionales probadas:

SEÑALES:
- LONG: EMA9 cruza ARRIBA EMA21 + RSI > 50
- SHORT: EMA9 cruza ABAJO EMA21 + RSI < 50

GESTIÓN:
- Stop Loss: 1.5% del precio
- Take Profit: 3% del precio
- Risk/Reward: 1:2

Este bot es SIMPLE y EFECTIVO.
"""

import streamlit as st
import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import time
from datetime import datetime, timedelta

# ==================== CONFIGURACIÓN ====================
st.set_page_config(page_title="Bot Trading Simple", layout="wide")
st.title("🤖 Bot Trading Simple - EMA + RSI")

# ==================== PARÁMETROS DEL BOT ====================
PARAMS = {
    "ema_fast": 9,
    "ema_slow": 21,
    "ema_trend": 50,  # EMA filtro de tendencia
    "rsi_period": 14,
    "rsi_long": 55,  # Más alto que 50 para evitar falsos
    "rsi_short": 45,  # Más bajo que 50 para evitar falsos
    "atr_period": 14,  # Para SL/TP dinámicos
    "adx_period": 14,  # Para confirmar fuerza de tendencia
    "adx_min": 20,  # Mínimo ADX para entrar
    "sl_atr_mult": 1.5,  # Stop Loss = ATR × 1.5
    "tp_atr_mult": 3.0,  # Take Profit = ATR × 3.0 (ratio 1:2)
    "lot_size": 0.1,
}

# ==================== FUNCIONES ====================


def conectar_mt5():
    """Conectar a MetaTrader 5"""
    if not mt5.initialize():
        st.error("❌ Error al conectar MT5")
        return False
    account = mt5.account_info()
    if account is None:
        st.error("❌ No hay cuenta conectada")
        return False
    return True


def obtener_datos(symbol, timeframe, n_bars=500):
    """Obtener datos de MT5"""
    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "H1": mt5.TIMEFRAME_M1,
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
    """Calcular EMA, RSI, ATR y ADX"""
    df = df.copy()

    # EMAs
    df["ema9"] = df["close"].ewm(span=PARAMS["ema_fast"], adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=PARAMS["ema_slow"], adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=PARAMS["ema_trend"], adjust=False).mean()

    # RSI
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=PARAMS["rsi_period"]).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=PARAMS["rsi_period"]).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    # ATR (Average True Range)
    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    df["atr"] = true_range.rolling(window=PARAMS["atr_period"]).mean()

    # ADX (Average Directional Index)
    plus_dm = df["high"].diff()
    minus_dm = -df["low"].diff()
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0

    atr_adx = df["atr"].rolling(window=PARAMS["adx_period"]).mean()
    plus_di = 100 * (plus_dm.rolling(window=PARAMS["adx_period"]).mean() / atr_adx)
    minus_di = 100 * (minus_dm.rolling(window=PARAMS["adx_period"]).mean() / atr_adx)

    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    df["adx"] = dx.rolling(window=PARAMS["adx_period"]).mean()

    return df


def generar_senal(df):
    """Generar señal de trading con filtros mejorados"""
    if len(df) < 2:
        return "ESPERAR"

    ultimo = df.iloc[-1]
    anterior = df.iloc[-2]

    # Filtro de tendencia: precio debe estar encima de EMA50 (alcista) o debajo (bajista)
    precio_sobre_ema50 = ultimo["close"] > ultimo["ema50"]
    precio_bajo_ema50 = ultimo["close"] < ultimo["ema50"]

    # Filtro de fuerza de tendencia con ADX
    adx_fuerte = ultimo["adx"] > PARAMS["adx_min"]

    # Señal LONG: EMA9 cruza ARRIBA EMA21 + RSI > 55 + precio sobre EMA50 + ADX suficiente
    long_signal = (
        anterior["ema9"] <= anterior["ema21"]
        and ultimo["ema9"] > ultimo["ema21"]
        and ultimo["rsi"] > PARAMS["rsi_long"]
        and precio_sobre_ema50
        and adx_fuerte
    )

    # Señal SHORT: EMA9 cruza ABAJO EMA21 + RSI < 45 + precio bajo EMA50 + ADX suficiente
    short_signal = (
        anterior["ema9"] >= anterior["ema21"]
        and ultimo["ema9"] < ultimo["ema21"]
        and ultimo["rsi"] < PARAMS["rsi_short"]
        and precio_bajo_ema50
        and adx_fuerte
    )

    if long_signal:
        return "LARGO"
    elif short_signal:
        return "CORTO"
    return "ESPERAR"


def ejecutar_operacion(symbol, senal, precio_actual, atr):
    """Ejecutar operación en MT5 con SL/TP dinámicos basados en ATR"""
    punto = mt5.symbol_info(symbol).point

    # SL/TP dinámicos basados en ATR
    sl_atr = atr * PARAMS["sl_atr_mult"]
    tp_atr = atr * PARAMS["tp_atr_mult"]

    if senal == "LARGO":
        tipo = mt5.ORDER_TYPE_BUY
        sl = precio_actual - sl_atr
        tp = precio_actual + tp_atr
    else:
        tipo = mt5.ORDER_TYPE_SELL
        sl = precio_actual + sl_atr
        tp = precio_actual - tp_atr

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": PARAMS["lot_size"],
        "type": tipo,
        "price": precio_actual,
        "sl": sl,
        "tp": tp,
        "deviation": 20,
        "magic": 234000,
        "comment": f"Bot Simple {senal}",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    return result


# ==================== INTERFAZ ====================

# Sidebar
st.sidebar.header("⚙️ Configuración")

symbol = st.sidebar.text_input("Símbolo", value="EURUSD")
timeframe = st.sidebar.selectbox("Timeframe", ["M1", "M5", "M15"], index=1)
n_bars = st.sidebar.number_input("Velas para análisis", value=500, step=100)

# Mostrar parámetros
st.sidebar.markdown("### 📊 Parámetros de la Estrategia")
st.sidebar.write(f"**EMA Fast:** {PARAMS['ema_fast']}")
st.sidebar.write(f"**EMA Slow:** {PARAMS['ema_slow']}")
st.sidebar.write(f"**EMA Trend (filtro):** {PARAMS['ema_trend']}")
st.sidebar.write(f"**RSI Period:** {PARAMS['rsi_period']}")
st.sidebar.write(f"**RSI Long:** {PARAMS['rsi_long']}")
st.sidebar.write(f"**RSI Short:** {PARAMS['rsi_short']}")
st.sidebar.write(f"**ADX Min:** {PARAMS['adx_min']}")
st.sidebar.write(f"**ATR SL Mult:** {PARAMS['sl_atr_mult']}")
st.sidebar.write(f"**ATR TP Mult:** {PARAMS['tp_atr_mult']}")

# ==================== CONEXIÓN ====================
st.header("🔌 Conexión")

col1, col2 = st.columns([1, 3])

with col1:
    if st.button("🔌 Conectar MT5"):
        if conectar_mt5():
            st.success("✅ Conectado!")
            account = mt5.account_info()
            st.info(f"💰 Balance: ${account.balance:,.2f}")

# ==================== ANÁLISIS ====================
st.header("📈 Análisis del Mercado")

if mt5.terminal_info() is None:
    st.warning("⚠️ Conecta MT5 primero")
else:
    df = obtener_datos(symbol, timeframe, n_bars)

    if df is not None:
        df = calcular_indicadores(df)

        # Mostrar últimos datos
        st.subheader("Últimas 5 velas")
        display_cols = ["time", "close", "ema9", "ema21", "ema50", "rsi", "adx", "atr"]
        st.dataframe(df[display_cols].tail(), use_container_width=True)

        # Señal actual
        senal = generar_senal(df)

        st.subheader("🎯 Señal Actual")
        ultimo = df.iloc[-1]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("EMA9", f"{ultimo['ema9']:.5f}")
        with col2:
            st.metric("EMA21", f"{ultimo['ema21']:.5f}")
        with col3:
            st.metric("EMA50 (filtro)", f"{ultimo['ema50']:.5f}")
        with col4:
            st.metric("RSI", f"{ultimo['rsi']:.1f}")

        col5, col6, col7 = st.columns(3)
        with col5:
            st.metric("ADX", f"{ultimo['adx']:.1f}")
        with col6:
            st.metric("ATR", f"{ultimo['atr']:.5f}")
        with col7:
            precio_vs_ema50 = (
                "🟢 Sobre EMA50"
                if ultimo["close"] > ultimo["ema50"]
                else "🔴 Bajo EMA50"
            )
            st.write(precio_vs_ema50)

        # Mostrar señal
        if senal == "LARGO":
            st.success("🟢 **SEÑAL: COMPRAR**")
            sl_atr = ultimo["atr"] * PARAMS["sl_atr_mult"]
            tp_atr = ultimo["atr"] * PARAMS["tp_atr_mult"]
            st.info(f"Precio: {ultimo['close']}")
            st.info(f"SL: {ultimo['close'] - sl_atr:.5f} (ATR×{PARAMS['sl_atr_mult']})")
            st.info(f"TP: {ultimo['close'] + tp_atr:.5f} (ATR×{PARAMS['tp_atr_mult']})")

            if st.button("🚀 Ejecutar COMPRA"):
                result = ejecutar_operacion(
                    symbol, "LARGO", ultimo["close"], ultimo["atr"]
                )
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    st.success("✅ Orden ejecutada!")
                else:
                    st.error(f"❌ Error: {result.comment}")

        elif senal == "CORTO":
            st.error("🔴 **SEÑAL: VENDER**")
            sl_atr = ultimo["atr"] * PARAMS["sl_atr_mult"]
            tp_atr = ultimo["atr"] * PARAMS["tp_atr_mult"]
            st.info(f"Precio: {ultimo['close']}")
            st.info(f"SL: {ultimo['close'] + sl_atr:.5f} (ATR×{PARAMS['sl_atr_mult']})")
            st.info(f"TP: {ultimo['close'] - tp_atr:.5f} (ATR×{PARAMS['tp_atr_mult']})")

            if st.button("🚀 Ejecutar VENTA"):
                result = ejecutar_operacion(
                    symbol, "CORTO", ultimo["close"], ultimo["atr"]
                )
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    st.success("✅ Orden ejecutada!")
                else:
                    st.error(f"❌ Error: {result.comment}")
        else:
            st.warning("⏸️ **SIN SEÑAL** - Esperar")
            if ultimo["adx"] < PARAMS["adx_min"]:
                st.info(
                    f"ADX={ultimo['adx']:.1f} < {PARAMS['adx_min']} (tendencia débil)"
                )
            elif (
                ultimo["close"] < ultimo["ema50"] and ultimo["rsi"] > PARAMS["rsi_long"]
            ):
                st.info("Precio bajo EMA50 (no hay tendencia alcista clara)")
            elif (
                ultimo["close"] > ultimo["ema50"]
                and ultimo["rsi"] < PARAMS["rsi_short"]
            ):
                st.info("Precio sobre EMA50 (no hay tendencia bajista clara)")
            else:
                st.info("No hay cruce de EMAs en este momento")

        # Gráfico
        st.subheader("📊 Gráfico")
        chart_data = df[["time", "close", "ema9", "ema21", "ema50"]].tail(100)
        st.line_chart(chart_data.set_index("time"))

    else:
        st.error("❌ No se pudieron obtener datos")

# ==================== INFO ====================
st.markdown("---")
st.markdown("""
### 📖 Cómo funciona este bot (Estrategia Mejorada):

1. **EMA 9/21**: Detecta tendencia (cruce de EMAs)
2. **EMA 50**: Filtro de tendencia (precio debe estar encima/debajo)
3. **RSI 14**: Confirma momentum (RSI > 55 = alcista, RSI < 45 = bajista)
4. **ADX 14**: Confirma fuerza de tendencia (debe ser > 20)
5. **ATR**: Stop Loss y Take Profit dinámicos adaptados a la volatilidad
6. **Ratio riesgo/beneficio**: 1:2 (SL=ATR×1.5, TP=ATR×3.0)

**Filtros múltiples para evitar señales falsas en mercados laterales.**
""")

# Cerrar conexión al salir
mt5.shutdown()
