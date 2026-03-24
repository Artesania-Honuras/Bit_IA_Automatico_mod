from __future__ import annotations

from typing import List


def get_used_features_for_run(mode: str = "research_minimal") -> List[str]:
    """Official list of features used for each run mode."""
    base = [
        "ema_9",
        "ema_21",
        "rsi",
        "atr",
        "adx",
        "bb_width",
        "macd_hist",
        "stoch_k",
        "stoch_d",
        "volatility_ratio",
        "trending",
        "is_london",
        "is_ny",
        "ml_prob",
    ]

    if mode == "hybrid":
        base += []

    return base
