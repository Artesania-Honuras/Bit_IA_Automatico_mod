from __future__ import annotations

import pandas as pd


def ensure_time_column(df: pd.DataFrame, time_col: str = "time") -> pd.DataFrame:
    """Ensure a UTC-aware time column exists for reliable exports and joins."""
    out = df.copy()

    if time_col in out.columns:
        return out

    if isinstance(out.index, pd.DatetimeIndex):
        idx = out.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        else:
            idx = idx.tz_convert("UTC")
        out.insert(0, time_col, idx)
        return out

    out.insert(0, time_col, out.index)
    return out
