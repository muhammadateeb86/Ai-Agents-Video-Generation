from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


TargetType = Literal["audio", "video_frame", "video", "script", "state", "unknown"]
IntentType = Literal[
    "change_voice_tone",
    "add_background_music",
    "apply_visual_filter",
    "change_character_design",
    "remove_subtitles",
    "speed_up_scene",
    "regenerate_script",
    "undo",
    "history",
    "unknown",
]


class EditIntent(BaseModel):
    """Structured edit request produced by the edit intent classifier."""

    raw_query: str
    intent: IntentType
    target: TargetType
    scope: str = "project"
    parameters: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class EditResult(BaseModel):
    """Result returned after executing an edit intent."""

    status: str
    intent: EditIntent
    version: int | None = None
    message: str
    changed_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
