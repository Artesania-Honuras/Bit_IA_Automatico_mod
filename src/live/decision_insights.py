from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd


def build_threshold_state(
    *,
    configured_long: float,
    configured_short: float,
    active_long: float,
    active_short: float,
    ml_min_confidence: float,
    adaptive_enabled: bool = False,
    adaptive_found: bool = False,
    source: str = "profile",
) -> Dict[str, Any]:
    return {
        "configured_long": float(configured_long),
        "configured_short": float(configured_short),
        "active_long": float(active_long),
        "active_short": float(active_short),
        "ml_min_confidence": float(ml_min_confidence),
        "adaptive_enabled": bool(adaptive_enabled),
        "adaptive_found": bool(adaptive_found),
        "source": str(source),
    }


def build_decision_trace(
    *,
    context: str,
    price: float,
    prob_up: Optional[float],
    tech_long: bool,
    tech_short: bool,
    ml_long: bool,
    ml_short: bool,
    long_conf: int,
    short_conf: int,
    confluence_min: int,
    threshold_state: Dict[str, Any],
    multiagent_enabled: bool = False,
    multiagent_decision: Optional[Dict[str, Any]] = None,
    risk_ok_value: bool = True,
    risk_message: str = "",
    can_open_position: bool = True,
) -> Dict[str, Any]:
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

    if long_conf >= int(confluence_min) or short_conf >= int(confluence_min):
        gates_passed.append("confluence")
    else:
        gates_failed.append("confluence")
        reason_codes.append("LOW_CONFLUENCE")

    if risk_ok_value:
        gates_passed.append("risk")
    else:
        gates_failed.append("risk")
        reason_codes.append("RISK_BLOCKED")

    if can_open_position:
        gates_passed.append("position_limit")
    else:
        gates_failed.append("position_limit")
        reason_codes.append("MAX_POSITIONS")

    if multiagent_enabled:
        if isinstance(multiagent_decision, dict):
            ma_pass = bool(
                multiagent_decision.get("go_long", False)
                or multiagent_decision.get("go_short", False)
            )
            if ma_pass:
                gates_passed.append("multiagent")
            else:
                gates_failed.append("multiagent")
                reason_codes.append("MULTIAGENT_BLOCKED")
        else:
            gates_failed.append("multiagent")
            reason_codes.append("MULTIAGENT_MISSING")

    primary_blocked_gate = gates_failed[0] if gates_failed else ""
    primary_reason_code = reason_codes[0] if reason_codes else ""

    multiagent_long_agents = []
    multiagent_short_agents = []
    if isinstance(multiagent_decision, dict):
        for agent_name, agent_votes in (
            multiagent_decision.get("agents") or {}
        ).items():
            if bool(agent_votes.get("long", False)):
                multiagent_long_agents.append(str(agent_name))
            if bool(agent_votes.get("short", False)):
                multiagent_short_agents.append(str(agent_name))

    action = "HOLD"
    if can_open_position and risk_ok_value:
        if multiagent_enabled and isinstance(multiagent_decision, dict):
            if bool(multiagent_decision.get("go_long", False)):
                action = "BUY"
            elif bool(multiagent_decision.get("go_short", False)):
                action = "SELL"
        else:
            if ml_long and long_conf >= int(confluence_min):
                action = "BUY"
            elif ml_short and short_conf >= int(confluence_min):
                action = "SELL"

    return {
        "context": str(context),
        "action": action,
        "price": float(price),
        "ml_prob": None if prob_up is None else float(prob_up),
        "tech_long": bool(tech_long),
        "tech_short": bool(tech_short),
        "ml_long": bool(ml_long),
        "ml_short": bool(ml_short),
        "long_conf": int(long_conf),
        "short_conf": int(short_conf),
        "confluence_min": int(confluence_min),
        "risk_ok": bool(risk_ok_value),
        "risk_message": str(risk_message),
        "can_open_position": bool(can_open_position),
        "gates_passed": gates_passed,
        "gates_failed": gates_failed,
        "reason_codes": reason_codes,
        "primary_blocked_gate": primary_blocked_gate,
        "primary_reason_code": primary_reason_code,
        "threshold_source": str(threshold_state.get("source", "profile")),
        "threshold_long_configured": float(threshold_state.get("configured_long", 0.0)),
        "threshold_short_configured": float(
            threshold_state.get("configured_short", 0.0)
        ),
        "threshold_long_active": float(threshold_state.get("active_long", 0.0)),
        "threshold_short_active": float(threshold_state.get("active_short", 0.0)),
        "ml_min_confidence": float(threshold_state.get("ml_min_confidence", 0.0)),
        "adaptive_enabled": bool(threshold_state.get("adaptive_enabled", False)),
        "adaptive_found": bool(threshold_state.get("adaptive_found", False)),
        "multiagent_enabled": bool(multiagent_enabled),
        "multiagent_long_votes": int(
            (multiagent_decision or {}).get("long_votes", 0)
            if isinstance(multiagent_decision, dict)
            else 0
        ),
        "multiagent_short_votes": int(
            (multiagent_decision or {}).get("short_votes", 0)
            if isinstance(multiagent_decision, dict)
            else 0
        ),
        "multiagent_long_score": float(
            (multiagent_decision or {}).get("long_score", 0.0)
            if isinstance(multiagent_decision, dict)
            else 0.0
        ),
        "multiagent_short_score": float(
            (multiagent_decision or {}).get("short_score", 0.0)
            if isinstance(multiagent_decision, dict)
            else 0.0
        ),
        "multiagent_long_agents": multiagent_long_agents,
        "multiagent_short_agents": multiagent_short_agents,
        "multiagent_long_agents_label": ", ".join(multiagent_long_agents),
        "multiagent_short_agents_label": ", ".join(multiagent_short_agents),
    }


def summarize_blocked_gate(
    history_rows: Iterable[Dict[str, Any]], limit: int = 50
) -> Optional[Dict[str, Any]]:
    history_rows = list(history_rows or [])
    if not history_rows:
        return None

    counts: Dict[str, int] = {}
    for row in history_rows[-int(limit) :]:
        failed = row.get("gates_failed", []) or []
        if isinstance(failed, str):
            failed = [x for x in failed.split(",") if x]
        for gate in failed:
            gate_key = str(gate)
            counts[gate_key] = counts.get(gate_key, 0) + 1

    if not counts:
        return None

    top_gate = max(counts.items(), key=lambda kv: kv[1])
    return {"gate": top_gate[0], "count": int(top_gate[1]), "window": int(limit)}


def summarize_gate_counts(
    rows: Any, gate_col: str = "primary_blocked_gate", limit: Optional[int] = None
) -> pd.DataFrame:
    if rows is None:
        return pd.DataFrame({"gate": [], "count": [], "pct": []})
    df_rows = (
        rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    )
    if df_rows.empty or gate_col not in df_rows.columns:
        return pd.DataFrame({"gate": [], "count": [], "pct": []})
    if limit is not None and len(df_rows) > int(limit):
        df_rows = df_rows.tail(int(limit)).copy()
    gates = df_rows[gate_col].fillna("").astype(str).str.strip()
    gates = gates[gates != ""]
    if gates.empty:
        return pd.DataFrame({"gate": [], "count": [], "pct": []})
    counts = gates.value_counts().reset_index()
    counts.columns = ["gate", "count"]
    total = float(counts["count"].sum())
    counts["pct"] = np.where(total > 0, (counts["count"] / total) * 100.0, 0.0)
    return counts


def build_multiagent_health_table(trades_source: Any) -> pd.DataFrame:
    columns = {
        "agent": [],
        "trades": [],
        "win_rate": [],
        "profit_factor": [],
        "expectancy": [],
        "long_supports": [],
        "short_supports": [],
    }
    if trades_source is None:
        return pd.DataFrame(columns)
    df_t = (
        trades_source.copy()
        if isinstance(trades_source, pd.DataFrame)
        else pd.DataFrame(trades_source)
    )
    if df_t.empty:
        return pd.DataFrame(columns)

    closed_df = df_t.copy()
    if "status" in closed_df.columns:
        closed_df = closed_df[closed_df["status"].astype(str) == "CLOSED"].copy()

    agent_names = ["trend", "momentum", "structure", "session", "regime", "ml"]
    rows = []

    def _label_mask(frame: pd.DataFrame, cols: list[str], agent: str) -> pd.Series:
        mask = pd.Series(False, index=frame.index)
        for col in cols:
            if col in frame.columns:
                vals = frame[col].fillna("").astype(str).str.lower()
                mask = mask | vals.str.contains(rf"(^|,\s*){agent}(\s*,|$)", regex=True)
        return mask

    for agent in agent_names:
        bool_col = f"ma_agent_{agent}"
        label_cols = [
            "ma_long_agents",
            "ma_short_agents",
            "multiagent_long_agents",
            "multiagent_short_agents",
        ]

        if not closed_df.empty and bool_col in closed_df.columns:
            support_mask = closed_df[bool_col].fillna(False).astype(bool)
        else:
            support_mask = _label_mask(closed_df, label_cols, agent)

        part = (
            closed_df[support_mask].copy() if not closed_df.empty else closed_df.copy()
        )
        pnl = (
            pd.to_numeric(part["pnl"], errors="coerce")
            if "pnl" in part.columns
            else pd.Series(dtype=float)
        )
        pnl = pnl.dropna()
        n = int(len(pnl))
        gross_profit = float(pnl[pnl > 0].sum()) if n > 0 else 0.0
        gross_loss = abs(float(pnl[pnl < 0].sum())) if n > 0 else 0.0
        pf = (
            float(gross_profit / gross_loss)
            if gross_loss > 0
            else (2.0 if gross_profit > 0 else 0.0)
        )
        win_rate = float(((pnl > 0).sum() / n) * 100.0) if n > 0 else 0.0
        expectancy = float(pnl.mean()) if n > 0 else 0.0

        if bool_col in df_t.columns:
            support_total = int(df_t[bool_col].fillna(False).astype(bool).sum())
            long_supports = support_total
            short_supports = support_total
        else:
            long_supports = int(
                _label_mask(
                    df_t, ["ma_long_agents", "multiagent_long_agents"], agent
                ).sum()
            )
            short_supports = int(
                _label_mask(
                    df_t, ["ma_short_agents", "multiagent_short_agents"], agent
                ).sum()
            )

        rows.append(
            {
                "agent": agent,
                "trades": n,
                "win_rate": win_rate,
                "profit_factor": pf,
                "expectancy": expectancy,
                "long_supports": long_supports,
                "short_supports": short_supports,
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["expectancy", "profit_factor"], ascending=False
    )
