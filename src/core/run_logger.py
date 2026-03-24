from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


@dataclass
class RunMeta:
    symbol: str
    timeframe: str
    run_type: str
    horizon: Optional[int] = None
    mode: str = "research"
    model_version: Optional[str] = None
    config_hash: Optional[str] = None
    data_hash: Optional[str] = None
    notes: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class RunLogger:
    """Filesystem-first run logger for reproducible experiment/live traces."""

    def __init__(
        self,
        project_root: str,
        symbol: str,
        timeframe: str,
        run_type: str,
        meta: RunMeta,
        run_id: Optional[str] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.symbol = symbol
        self.timeframe = timeframe
        self.run_type = run_type
        self.meta = meta
        self.started_at = datetime.now(timezone.utc)
        self.run_id = run_id or self._make_run_id(run_type)

        self.run_dir = (
            self.project_root
            / "assets"
            / symbol
            / timeframe
            / "runs"
            / self.run_id
        )
        self.run_dir.mkdir(parents=True, exist_ok=False)

        self._logs_path = self.run_dir / "logs.txt"
        self._meta_path = self.run_dir / "meta.json"
        self._status_path = self.run_dir / "status.json"

        self._write_meta()
        self.log(
            "RUN_START"
            f" symbol={self.symbol} timeframe={self.timeframe}"
            f" run_type={self.run_type} mode={self.meta.mode}"
        )

    def _make_run_id(self, run_type: str) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short = uuid.uuid4().hex[:8]
        return f"{run_type}_{ts}_{short}"

    def _write_meta(self) -> None:
        payload = {
            "run_id": self.run_id,
            "created_at_utc": self.started_at.isoformat(),
            "run_dir": str(self.run_dir),
            "meta": asdict(self.meta),
            "host": {
                "pid": os.getpid(),
                "cwd": str(Path.cwd()),
            },
        }
        self.save_json("meta.json", payload)

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def path(self, rel_name: str) -> Path:
        return self.run_dir / rel_name

    def log(self, message: str) -> None:
        line = f"[{self._now()}] {message}\n"
        with self._logs_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def save_text(self, rel_name: str, text: str) -> Path:
        p = self.path(rel_name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        self.log(f"SAVE_TEXT file={rel_name}")
        return p

    def save_json(self, rel_name: str, data: Dict[str, Any]) -> Path:
        p = self.path(rel_name)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=True, indent=2, default=str)
        self.log(f"SAVE_JSON file={rel_name}")
        return p

    def save_csv(self, rel_name: str, df: pd.DataFrame) -> Path:
        p = self.path(rel_name)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        self.log(f"SAVE_CSV file={rel_name} rows={len(df)}")
        return p

    def save_parquet(self, rel_name: str, df: pd.DataFrame) -> Path:
        p = self.path(rel_name)
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            df.to_parquet(p, index=False)
            self.log(f"SAVE_PARQUET file={rel_name} rows={len(df)}")
            return p
        except Exception as ex:
            fallback = p.with_suffix(".csv")
            df.to_csv(fallback, index=False)
            self.log(
                "SAVE_PARQUET_FAILED"
                f" file={rel_name} error={type(ex).__name__}: {ex}"
                f" fallback={fallback.name}"
            )
            return fallback

    def finish(self, status: str, extra: Optional[Dict[str, Any]] = None) -> Path:
        ended = datetime.now(timezone.utc)
        payload = {
            "run_id": self.run_id,
            "status": status,
            "started_at_utc": self.started_at.isoformat(),
            "ended_at_utc": ended.isoformat(),
            "duration_sec": round((ended - self.started_at).total_seconds(), 3),
            "extra": extra or {},
        }
        out = self.save_json("status.json", payload)
        self.log(f"RUN_END status={status}")
        return out
