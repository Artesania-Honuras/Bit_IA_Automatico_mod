from __future__ import annotations

from typing import Any, Dict, Optional


def compute_confluence_counts(
    *,
    tech_long: bool,
    tech_short: bool,
    macd_hist: float,
    rsi: float,
    bb_pos: float,
) -> Dict[str, int]:
    long_conf = (
        int(tech_long) + int(macd_hist > 0) + int(rsi >= 52) + int(bb_pos >= 0.65)
    )
    short_conf = (
        int(tech_short) + int(macd_hist < 0) + int(rsi <= 48) + int(bb_pos <= 0.35)
    )
    return {
        "long_conf": int(long_conf),
        "short_conf": int(short_conf),
    }


def compute_ml_signal(
    *,
    prob_up: Optional[float],
    threshold: float,
    short_threshold: float,
    ml_min_confidence: float,
) -> Dict[str, Any]:
    if prob_up is None:
        return {
            "ml_long": False,
            "ml_short": False,
            "ml_conf_ok": False,
            "prob_up": None,
            "short_threshold": float(max(0.0, min(1.0, short_threshold))),
        }

    prob = float(prob_up)
    short_thr = float(max(0.0, min(1.0, short_threshold)))
    ml_conf_ok = abs(prob - 0.5) >= float(ml_min_confidence)
    ml_long = (prob >= float(threshold)) and ml_conf_ok
    ml_short = (prob <= short_thr) and ml_conf_ok
    return {
        "ml_long": bool(ml_long),
        "ml_short": bool(ml_short),
        "ml_conf_ok": bool(ml_conf_ok),
        "prob_up": prob,
        "short_threshold": short_thr,
    }


def evaluate_hybrid_decision(
    *,
    prob_up: Optional[float],
    threshold: float,
    short_threshold: float,
    ml_min_confidence: float,
    confluence_min: int,
    tech_long: bool,
    tech_short: bool,
    macd_hist: float,
    rsi: float,
    bb_pos: float,
) -> Dict[str, Any]:
    ml_state = compute_ml_signal(
        prob_up=prob_up,
        threshold=threshold,
        short_threshold=short_threshold,
        ml_min_confidence=ml_min_confidence,
    )
    conf_state = compute_confluence_counts(
        tech_long=tech_long,
        tech_short=tech_short,
        macd_hist=macd_hist,
        rsi=rsi,
        bb_pos=bb_pos,
    )

    ml_long = bool(ml_state["ml_long"])
    ml_short = bool(ml_state["ml_short"])
    long_conf = int(conf_state["long_conf"])
    short_conf = int(conf_state["short_conf"])
    go_long = ml_long and (long_conf >= int(confluence_min))
    go_short = ml_short and (short_conf >= int(confluence_min))

    raw_signal = "NONE"
    if ml_long:
        raw_signal = "ML_LONG"
    elif ml_short:
        raw_signal = "ML_SHORT"

    return {
        "prob_up": ml_state["prob_up"],
        "short_threshold": float(ml_state["short_threshold"]),
        "ml_conf_ok": bool(ml_state["ml_conf_ok"]),
        "ml_long": ml_long,
        "ml_short": ml_short,
        "long_conf": long_conf,
        "short_conf": short_conf,
        "go_long": bool(go_long),
        "go_short": bool(go_short),
        "raw_signal": raw_signal,
    }
