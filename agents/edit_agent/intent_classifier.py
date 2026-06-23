from __future__ import annotations

import json
import logging
import re
from typing import Any

from agents.edit_agent.planner import EditIntent

logger = logging.getLogger(__name__)


_SCENE_RE = re.compile(r"\b(?:scene|s)\s*([1-5])\b", re.IGNORECASE)
_VERSION_RE = re.compile(r"\b(?:version|v)\s*(\d+)\b", re.IGNORECASE)
_FACTOR_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*x\b", re.IGNORECASE)


def _scene_scope(text: str) -> str:
    match = _SCENE_RE.search(text)
    return f"s{match.group(1)}" if match else "project"


def _version(text: str) -> int | None:
    match = _VERSION_RE.search(text)
    return int(match.group(1)) if match else None


def _filter_name(text: str) -> str:
    filters = {
        "darker": ("dark", "darker", "dim", "night"),
        "brighter": ("bright", "brighter", "lighten", "lighter", "light mode", "more light"),
        "grayscale": ("black and white", "grayscale", "monochrome"),
        "sepia": ("sepia", "vintage", "old film"),
        "blur": ("blur", "soft"),
        "sharpen": ("sharp", "sharpen"),
        "contrast": ("contrast", "dramatic"),
    }
    for name, keywords in filters.items():
        if any(keyword in text for keyword in keywords):
            return name
    return "darker"


def _character_name(raw_query: str, story_payload: dict[str, Any] | None) -> str:
    if story_payload:
        lowered = raw_query.lower()
        for character in story_payload.get("characters", []):
            name = str(character.get("name", "")).strip()
            if name and name.lower() in lowered:
                return name
    match = re.search(r"\b(?:character|for)\s+([A-Z][A-Za-z0-9_. -]{1,40})", raw_query)
    return match.group(1).strip() if match else ""


def _project_context(story_payload: dict[str, Any] | None) -> dict[str, Any]:
    story_payload = story_payload or {}
    scenes = [
        {
            "scene_id": scene.get("scene_id"),
            "description": scene.get("description", ""),
            "tone": scene.get("tone", ""),
            "dialogue_characters": [
                line.get("character", "")
                for line in scene.get("dialogue", [])
                if line.get("character")
            ],
        }
        for scene in story_payload.get("scenes", [])
    ]
    characters = [
        {
            "name": character.get("name", ""),
            "role": character.get("role", ""),
            "voice_personality": character.get("voice_personality", ""),
            "visual_description": character.get("visual_description", ""),
        }
        for character in story_payload.get("characters", [])
    ]
    return {
        "project_id": story_payload.get("project_id", ""),
        "prompt": story_payload.get("prompt", ""),
        "scenes": scenes,
        "characters": characters,
    }


def _classification_prompt(raw_query: str, story_payload: dict[str, Any] | None) -> str:
    context = json.dumps(_project_context(story_payload), ensure_ascii=False, indent=2)
    return f"""
You are the Phase 5 edit intent classifier for an AI video generation pipeline.
The user gives a free-text edit request. Infer the target component, concrete action, scope, and parameters.

Return only valid JSON matching this schema:
{{
  "raw_query": "<original user query>",
  "intent": "<change_voice_tone|add_background_music|apply_visual_filter|change_character_design|remove_subtitles|speed_up_scene|regenerate_script|undo|history|unknown>",
  "target": "<audio|video_frame|video|script|state|unknown>",
  "scope": "<project|s1|s2|s3|s4|s5|version|previous>",
  "parameters": {{}},
  "confidence": 0.0
}}

Intent rules:
- Audio voice edits => intent change_voice_tone, target audio, parameters include "tone" and optional "character".
- Background music/BGM edits => intent add_background_music, target audio, parameters include "mood".
- Still-frame or visual look edits => intent apply_visual_filter, target video_frame.
- Character appearance edits => intent change_character_design, target video_frame, parameters include "character" if known and "style".
- Removing/hiding subtitles => intent remove_subtitles, target video.
- Timing/speed changes => intent speed_up_scene, target video, parameters include numeric "factor".
- Story/script regeneration => intent regenerate_script, target script, parameters include revised "prompt".
- Undo/revert/restore => intent undo, target state, parameters include "version" if user named one.
- Version list/history => intent history, target state.

Visual filter parameters:
- For lighter/brighten/light mode, use {{"filter": "brighter"}}.
- For darker/night/dim, use {{"filter": "darker"}}.
- For black-and-white/mono, use {{"filter": "grayscale"}}.
- For vintage/old film, use {{"filter": "sepia"}}.
- For softer, use {{"filter": "blur"}}.
- For clearer/crisper, use {{"filter": "sharpen"}}.
- For more dramatic visual intensity, use {{"filter": "contrast"}}.
- Always include the original visual request in parameters.user_instruction.

Scope rules:
- If the user names a scene number, use that scene id, e.g. "scene 2" => "s2".
- If no scene is named, use "project".
- If the user asks to undo a named version, scope is "version"; otherwise "previous".

Project context:
{context}

User query: {raw_query}
""".strip()


def _classify_with_llm(raw_query: str, story_payload: dict[str, Any] | None) -> EditIntent:
    from mcp.tools.llm_tools.json_structurer import JSONStructurer
    from mcp.tools.llm_tools.text_generator import LLMTextGenerator

    generator = LLMTextGenerator(temperature=0.0)
    raw = generator.generate(_classification_prompt(raw_query, story_payload))
    intent = JSONStructurer().structure(raw, EditIntent)
    return intent.model_copy(update={"raw_query": raw_query.strip()})


def _classify_fallback(raw_query: str, story_payload: dict[str, Any] | None = None) -> EditIntent:
    text = raw_query.strip()
    lowered = text.lower()
    scope = _scene_scope(lowered)

    if any(word in lowered for word in ("undo", "revert", "restore", "rollback")):
        version = _version(lowered)
        return EditIntent(
            raw_query=text,
            intent="undo",
            target="state",
            scope="version" if version is not None else "previous",
            parameters={"version": version},
            confidence=0.95,
        )

    if any(word in lowered for word in ("history", "versions", "snapshots")):
        return EditIntent(raw_query=text, intent="history", target="state", confidence=0.95)

    if "script" in lowered or "story" in lowered and "regenerate" in lowered:
        return EditIntent(
            raw_query=text,
            intent="regenerate_script",
            target="script",
            parameters={"prompt": text},
            confidence=0.82,
        )

    if "subtitle" in lowered and any(word in lowered for word in ("remove", "hide", "without", "delete")):
        return EditIntent(raw_query=text, intent="remove_subtitles", target="video", confidence=0.92)

    if any(word in lowered for word in ("speed up", "faster", "increase speed")):
        match = _FACTOR_RE.search(lowered)
        factor = float(match.group(1)) if match else 1.25
        return EditIntent(
            raw_query=text,
            intent="speed_up_scene",
            target="video",
            scope=scope,
            parameters={"factor": factor},
            confidence=0.9,
        )

    if "voice" in lowered or "tone" in lowered or "tts" in lowered:
        tone = "whispered" if "whisper" in lowered else "energetic" if "energetic" in lowered else "calm"
        return EditIntent(
            raw_query=text,
            intent="change_voice_tone",
            target="audio",
            scope=scope,
            parameters={"tone": tone, "character": _character_name(text, story_payload)},
            confidence=0.84,
        )

    if "music" in lowered or "bgm" in lowered or "background" in lowered:
        mood = next(
            (mood for mood in ("ethereal", "tense", "upbeat", "melancholic", "dramatic") if mood in lowered),
            "dramatic",
        )
        return EditIntent(
            raw_query=text,
            intent="add_background_music",
            target="audio",
            scope=scope,
            parameters={"mood": mood},
            confidence=0.86,
        )

    if "character design" in lowered or "change character" in lowered or "redesign" in lowered:
        return EditIntent(
            raw_query=text,
            intent="change_character_design",
            target="video_frame",
            scope=scope,
            parameters={"character": _character_name(text, story_payload), "style": text},
            confidence=0.8,
        )

    if any(
        word in lowered
        for word in (
            "dark",
            "dim",
            "night",
            "bright",
            "lighter",
            "lighten",
            "light mode",
            "filter",
            "sepia",
            "grayscale",
            "monochrome",
            "blur",
            "soft",
            "sharpen",
            "contrast",
        )
    ):
        return EditIntent(
            raw_query=text,
            intent="apply_visual_filter",
            target="video_frame",
            scope=scope,
            parameters={"filter": _filter_name(lowered)},
            confidence=0.9,
        )

    return EditIntent(raw_query=text, intent="unknown", target="unknown", confidence=0.2)


def classify(
    raw_query: str,
    story_payload: dict[str, Any] | None = None,
    *,
    use_llm: bool = True,
) -> EditIntent:
    """
    Classify a free-text edit request.

    The primary path is LLM-based so new phrasings such as "lighter mode" or
    "give scene three a softer look" do not require hardcoded examples. The
    fallback keeps the CLI usable when no LLM key/network is available.
    """
    if use_llm:
        try:
            return _classify_with_llm(raw_query, story_payload)
        except Exception as exc:
            logger.warning("LLM edit intent classification failed; using fallback: %s", exc)
    return _classify_fallback(raw_query, story_payload)
