from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class DecisionRow:
    time: Any
    decision_final: str
    raw_signal: str = "NONE"
    reason_codes: List[str] = field(default_factory=list)
    gates_passed: List[str] = field(default_factory=list)
    gates_failed: List[str] = field(default_factory=list)
    position_state: str = "FLAT"
    risk_state: str = "OK"
    ml_prob: Optional[float] = None
    price: Optional[float] = None
    volume: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class DecisionRecorder:
    """Collect per-bar decisions to remove black-box behavior in backtests/live."""

    def __init__(self) -> None:
        self._rows: List[Dict[str, Any]] = []

    def add(self, row: DecisionRow) -> None:
        payload = asdict(row)
        payload["time"] = self._normalize_time(payload.get("time"))
        payload["reason_codes"] = list(payload.get("reason_codes", []))
        payload["gates_passed"] = list(payload.get("gates_passed", []))
        payload["gates_failed"] = list(payload.get("gates_failed", []))
        self._rows.append(payload)

    def add_dict(self, row: Dict[str, Any]) -> None:
        payload = dict(row)
        payload["time"] = self._normalize_time(payload.get("time"))
        payload.setdefault("decision_final", "HOLD")
        payload.setdefault("raw_signal", "NONE")
        payload.setdefault("reason_codes", [])
        payload.setdefault("gates_passed", [])
        payload.setdefault("gates_failed", [])
        payload.setdefault("position_state", "FLAT")
        payload.setdefault("risk_state", "OK")
        payload.setdefault("extra", {})
        self._rows.append(payload)

    def _normalize_time(self, value: Any) -> str:
        if value is None:
            return datetime.now(timezone.utc).isoformat()

        if isinstance(value, datetime):
            dt = value
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()

        dt = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(dt):
            return str(value)
        return dt.to_pydatetime().isoformat()

    def to_frame(self) -> pd.DataFrame:
        if not self._rows:
            return pd.DataFrame(
                columns=[
                    "time",
                    "decision_final",
                    "raw_signal",
                    "reason_codes",
                    "gates_passed",
                    "gates_failed",
                    "position_state",
                    "risk_state",
                    "ml_prob",
                    "price",
                    "volume",
                    "extra",
                ]
            )
        return pd.DataFrame(self._rows)

    def save(self, run_logger, filename: str = "decisions.parquet") -> None:
        df = self.to_frame()
        run_logger.save_parquet(filename, df)
        run_logger.log(f"DECISIONS_SAVED rows={len(df)} file={filename}")
