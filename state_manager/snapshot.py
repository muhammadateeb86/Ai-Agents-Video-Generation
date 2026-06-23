from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from state_manager.history import add_history_entry, get_history_entry, latest_version, next_version
from state_manager.storage import PROJECT_ROOT, SNAPSHOT_ROOT, ensure_state_dirs, project_path, read_json, relpath, write_json


STANDARD_OUTPUTS = [
    "data/outputs/story_output.json",
    "data/outputs/phase2_output.json",
    "data/outputs/phase3_output.json",
    "data/outputs/final_output.mp4",
    "data/outputs/final_output_draft.mp4",
    "data/outputs/full_audio.mp3",
    "data/outputs/subtitles.srt",
]


def _paths_from_phase3() -> list[str]:
    payload = read_json(PROJECT_ROOT / "data" / "outputs" / "phase3_output.json", {})
    paths: list[str] = []
    if not isinstance(payload, dict):
        return paths
    for key in ("subtitle_file", "final_video"):
        value = payload.get(key)
        if value:
            paths.append(str(value))
    for asset in payload.get("scene_assets", []):
        if not isinstance(asset, dict):
            continue
        for key in ("image_file", "clip_file", "lipsync_clip_file"):
            value = asset.get(key)
            if value:
                paths.append(str(value))
    return paths


def collect_asset_paths(extra_paths: list[str] | None = None) -> list[Path]:
    seen: set[str] = set()
    collected: list[Path] = []
    for item in [*STANDARD_OUTPUTS, *_paths_from_phase3(), *(extra_paths or [])]:
        target = project_path(item)
        if not target.exists() or not target.is_file():
            continue
        key = str(target.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        collected.append(target)
    return collected


def create_snapshot(
    *,
    reason: str,
    intent: dict[str, Any] | None = None,
    extra_paths: list[str] | None = None,
) -> dict[str, Any]:
    ensure_state_dirs()
    version = next_version()
    version_dir = SNAPSHOT_ROOT / f"v{version:04d}"
    version_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for source in collect_asset_paths(extra_paths):
        relative = relpath(source)
        target = version_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(relative)

    entry = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "intent": intent or {},
        "snapshot_dir": relpath(version_dir),
        "asset_paths": copied,
    }
    write_json(version_dir / "snapshot.json", entry)
    add_history_entry(entry)
    return entry


def restore_snapshot(version: int | None = None) -> dict[str, Any]:
    restore_version = version if version is not None else latest_version()
    if restore_version is None:
        raise RuntimeError("No snapshots are available to restore.")

    entry = get_history_entry(int(restore_version))
    if not entry:
        raise RuntimeError(f"Snapshot version not found: {restore_version}")

    snapshot_dir = project_path(entry["snapshot_dir"])
    restored: list[str] = []
    for relative in entry.get("asset_paths", []):
        source = snapshot_dir / relative
        target = PROJECT_ROOT / relative
        if not source.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        restored.append(relative)

    return {
        "version": restore_version,
        "restored_files": restored,
        "message": f"Restored snapshot v{restore_version}.",
    }
