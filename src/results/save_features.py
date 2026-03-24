from __future__ import annotations

from typing import List

import pandas as pd

from src.core.df_utils import ensure_time_column


def save_features_parquet(
    run_logger,
    df_feat: pd.DataFrame,
    used_feature_cols: List[str],
    filename: str = "features.parquet",
) -> None:
    """Persist OHLCV + feature columns actually used in the run."""
    df = ensure_time_column(df_feat, time_col="time")

    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    cols = ["time"] + [c for c in ohlcv_cols if c in df.columns]

    used = [c for c in used_feature_cols if c in df.columns]
    missing = [c for c in used_feature_cols if c not in df.columns]
    if missing:
        run_logger.log(f"WARNING missing feature cols: {missing}")

    cols += used
    out = df[cols].copy()
    run_logger.save_parquet(filename, out)
