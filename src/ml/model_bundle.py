from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib


@dataclass
class ModelBundleMeta:
    symbol: str
    timeframe: str
    model_type: str
    run_id: Optional[str]
    mode: str
    features: List[str] = field(default_factory=list)
    thresholds: Dict[str, float] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    trained_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ModelBundleManager:
    """Versioned model storage with candidate and approved lanes."""

    def __init__(self, project_root: str, symbol: str, timeframe: str) -> None:
        self.project_root = Path(project_root).resolve()
        self.symbol = symbol
        self.timeframe = timeframe

        self.base = self.project_root / "assets" / symbol / timeframe / "models"
        self.candidates = self.base / "candidates"
        self.approved = self.base / "approved"
        self.candidates.mkdir(parents=True, exist_ok=True)
        self.approved.mkdir(parents=True, exist_ok=True)

    def _stamp(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    def _sha256_file(self, path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def save_candidate(
        self,
        model: Any,
        meta: ModelBundleMeta,
        calibrator: Any = None,
        preprocessor: Any = None,
        extras: Optional[Dict[str, Any]] = None,
        candidate_name: Optional[str] = None,
    ) -> Path:
        name = candidate_name or f"candidate_{self._stamp()}.joblib"
        path = self.candidates / name

        payload = {
            "meta": asdict(meta),
            "model": model,
            "calibrator": calibrator,
            "preprocessor": preprocessor,
            "extras": extras or {},
        }
        joblib.dump(payload, path)

        sidecar = path.with_suffix(".json")
        sidecar_payload = {
            "file": path.name,
            "sha256": self._sha256_file(path),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "meta": asdict(meta),
        }
        sidecar.write_text(json.dumps(sidecar_payload, indent=2), encoding="utf-8")
        return path

    def list_candidates(self) -> List[Path]:
        return sorted(self.candidates.glob("*.joblib"))

    def load_candidate(self, filename: str) -> Dict[str, Any]:
        path = self.candidates / filename
        if not path.exists():
            raise FileNotFoundError(f"Candidate not found: {path}")
        return joblib.load(path)

    def promote_candidate(
        self,
        candidate_filename: str,
        approved_name: str = "approved_bundle.joblib",
        archive_old: bool = True,
    ) -> Path:
        src = self.candidates / candidate_filename
        if not src.exists():
            raise FileNotFoundError(f"Candidate not found: {src}")

        dst = self.approved / approved_name

        if dst.exists() and archive_old:
            archive_name = f"approved_archive_{self._stamp()}.joblib"
            dst.rename(self.approved / archive_name)

        shutil.copy2(src, dst)

        src_sidecar = src.with_suffix(".json")
        if src_sidecar.exists():
            dst_sidecar = dst.with_suffix(".json")
            shutil.copy2(src_sidecar, dst_sidecar)

        pointer = self.approved / "ACTIVE_MODEL.json"
        pointer_payload = {
            "active_model": dst.name,
            "sha256": self._sha256_file(dst),
            "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_candidate": src.name,
        }
        pointer.write_text(json.dumps(pointer_payload, indent=2), encoding="utf-8")
        return dst

    def load_approved(self, approved_name: str = "approved_bundle.joblib") -> Dict[str, Any]:
        path = self.approved / approved_name
        if not path.exists():
            raise FileNotFoundError(f"Approved model not found: {path}")
        return joblib.load(path)

    def active_approved_path(self) -> Optional[Path]:
        pointer = self.approved / "ACTIVE_MODEL.json"
        if pointer.exists():
            payload = json.loads(pointer.read_text(encoding="utf-8"))
            p = self.approved / payload.get("active_model", "")
            return p if p.exists() else None

        default = self.approved / "approved_bundle.joblib"
        return default if default.exists() else None
