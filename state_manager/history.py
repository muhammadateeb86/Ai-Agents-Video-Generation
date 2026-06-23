from __future__ import annotations

from typing import Any

from state_manager.storage import MANIFEST_PATH, ensure_state_dirs, read_json, write_json


def load_manifest() -> dict[str, Any]:
    ensure_state_dirs()
    manifest = read_json(MANIFEST_PATH, {"versions": []})
    if not isinstance(manifest, dict):
        manifest = {"versions": []}
    manifest.setdefault("versions", [])
    return manifest


def save_manifest(manifest: dict[str, Any]) -> str:
    return write_json(MANIFEST_PATH, manifest)


def list_history() -> list[dict[str, Any]]:
    return load_manifest().get("versions", [])


def next_version() -> int:
    versions = list_history()
    if not versions:
        return 1
    return max(int(item.get("version", 0)) for item in versions) + 1


def latest_version() -> int | None:
    versions = list_history()
    if not versions:
        return None
    return max(int(item.get("version", 0)) for item in versions)


def add_history_entry(entry: dict[str, Any]) -> None:
    manifest = load_manifest()
    versions = manifest.setdefault("versions", [])
    versions.append(entry)
    versions.sort(key=lambda item: int(item.get("version", 0)))
    save_manifest(manifest)


def get_history_entry(version: int) -> dict[str, Any] | None:
    for entry in list_history():
        if int(entry.get("version", -1)) == int(version):
            return entry
    return None
