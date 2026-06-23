from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATE_ROOT = PROJECT_ROOT / "data" / "state_history"
SNAPSHOT_ROOT = STATE_ROOT / "snapshots"
MANIFEST_PATH = STATE_ROOT / "manifest.json"


def ensure_state_dirs() -> None:
    SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_PATH.exists():
        write_json(MANIFEST_PATH, {"versions": []})


def read_json(path: str | Path, default: Any = None) -> Any:
    target = Path(path)
    if not target.exists():
        return default
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def write_json(path: str | Path, payload: Any) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(target)


def relpath(path: str | Path) -> str:
    target = Path(path)
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    try:
        return target.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return target.name


def project_path(path: str | Path) -> Path:
    target = Path(path)
    return target if target.is_absolute() else PROJECT_ROOT / target
