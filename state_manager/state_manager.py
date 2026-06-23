from __future__ import annotations

from typing import Any

from state_manager.history import list_history
from state_manager.snapshot import create_snapshot, restore_snapshot


class StateManager:
    """File-based snapshot manager for pipeline JSON and generated assets."""

    def snapshot(
        self,
        reason: str,
        *,
        intent: dict[str, Any] | None = None,
        extra_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        return create_snapshot(reason=reason, intent=intent, extra_paths=extra_paths)

    def revert(self, version: int | None = None) -> dict[str, Any]:
        return restore_snapshot(version)

    def history(self) -> list[dict[str, Any]]:
        return list_history()
