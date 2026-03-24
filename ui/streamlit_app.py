from __future__ import annotations

import runpy
from pathlib import Path


def launch_legacy_app() -> None:
    root = Path(__file__).resolve().parents[1]
    legacy = root / "Bot_IA_Hibido.py"
    runpy.run_path(str(legacy), run_name="__main__")


if __name__ == "__main__":
    launch_legacy_app()
