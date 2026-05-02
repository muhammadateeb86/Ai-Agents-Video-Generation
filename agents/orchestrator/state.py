from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class PipelineState(TypedDict, total=False):
	project_id: str
	prompt: str
	story: Dict[str, Any]
	scenes: List[Dict[str, Any]]
	characters: List[Dict[str, Any]]
	phase2_audio_handoff: Dict[str, Any]
	phase3_video_handoff: Dict[str, Any]
	summary: Dict[str, Any]
	errors: List[str]
	version: int
