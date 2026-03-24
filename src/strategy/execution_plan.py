from __future__ import annotations

from typing import Dict


def is_crypto_symbol(symbol_name: str) -> bool:
    symbol_upper = str(symbol_name).upper()
    return ("BTC" in symbol_upper) or ("ETH" in symbol_upper) or ("XBT" in symbol_upper)


def is_jpy_symbol(symbol_name: str) -> bool:
    return "JPY" in str(symbol_name).upper()


def calculate_backtest_position_size(
    *,
    symbol: str,
    equity: float,
    risk_pct: float,
    sl_distance: float,
) -> Dict[str, float | str]:
    risk_amount = float(equity) * float(risk_pct)
    sl_distance = float(sl_distance)

    if is_crypto_symbol(symbol):
        size_display = risk_amount / sl_distance
        size_display = max(0.01, min(size_display, 10.0))
        return {
            "size_display": float(size_display),
            "size_exec": float(size_display),
            "size_type": "units",
        }

    pip_value = 10.0
    pip_size = 0.01 if is_jpy_symbol(symbol) else 0.0001
    sl_pips = sl_distance / pip_size
    size_lots = risk_amount / (sl_pips * pip_value)
    size_lots = max(0.01, min(size_lots, 100.0))
    return {
        "size_display": float(size_lots),
        "size_exec": float(size_lots),
        "size_type": "lots",
    }


def calculate_live_order_lot(
    *,
    equity: float,
    risk_per_trade_pct: float,
    sl_distance: float,
) -> float:
    risk_amount = float(equity) * (float(risk_per_trade_pct) / 100.0)
    lot = risk_amount / (float(sl_distance) * 10000)
    return float(max(min(lot, 10.0), 0.01))


def build_bracket_levels(
    *, direction: str, price: float, sl_distance: float, tp_distance: float
) -> Dict[str, float]:
    direction_upper = str(direction).upper()
    if direction_upper == "LONG":
        return {
            "entry_price": float(price),
            "sl": float(price - sl_distance),
            "tp": float(price + tp_distance),
        }
    return {
        "entry_price": float(price),
        "sl": float(price + sl_distance),
        "tp": float(price - tp_distance),
    }
