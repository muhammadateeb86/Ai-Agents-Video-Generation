"""
Audio Agent — Phase 2: Audio Generation
LangGraph StateGraph that orchestrates TTS, BGM, merging, and serialisation.

Entry point:
    from agents.audio_agent.agent import run
    result = run("data/outputs/phase2_audio_handoff.json")
"""

from __future__ import annotations

import json
import importlib.util
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Windows PATH hydration
# ---------------------------------------------------------------------------
def _hydrate_windows_path() -> None:
    """
    Some runners/IDEs launch Python with a truncated PATH on Windows.
    Merge user + machine PATH entries from the registry into this process so
    executables like ffmpeg remain discoverable.
    """
    if os.name != "nt":
        return

    try:
        import winreg

        current = os.environ.get("PATH", "")
        current_parts = [p for p in current.split(os.pathsep) if p]
        seen = {p.lower() for p in current_parts}
        merged = list(current_parts)

        registry_paths: list[str] = []

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, r"Environment"
        ) as key:
            try:
                registry_paths.append(winreg.QueryValueEx(key, "Path")[0])
            except FileNotFoundError:
                pass

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ) as key:
            try:
                registry_paths.append(winreg.QueryValueEx(key, "Path")[0])
            except FileNotFoundError:
                pass

        for raw in registry_paths:
            expanded = os.path.expandvars(raw)
            for part in expanded.split(os.pathsep):
                cleaned = part.strip()
                if not cleaned or cleaned.lower() in seen:
                    continue
                merged.append(cleaned)
                seen.add(cleaned.lower())

        os.environ["PATH"] = os.pathsep.join(merged)
    except Exception as exc:
        logger.debug("Could not hydrate Windows PATH from registry: %s", exc)


_hydrate_windows_path()

# ---------------------------------------------------------------------------
# ffmpeg guard — must be available before pydub is used
# ---------------------------------------------------------------------------
if not shutil.which("ffmpeg"):
    print(
        "\n[CRITICAL] ffmpeg is not installed or not on PATH.\n"
        "  macOS :  brew install ffmpeg\n"
        "  Ubuntu:  sudo apt install ffmpeg\n"
        "Continuing anyway — audio encoding will fail without it.\n"
    )

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so sibling packages resolve correctly
# ---------------------------------------------------------------------------
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _ensure_audio_runtime() -> None:
    """
    Fail fast on Python 3.13+ when pydub's audioop dependency is missing.
    Python 3.13 removed stdlib audioop, so audioop-lts must be installed.
    """
    if sys.version_info < (3, 13):
        return

    has_audioop = importlib.util.find_spec("audioop") is not None
    has_pyaudioop = importlib.util.find_spec("pyaudioop") is not None
    if has_audioop or has_pyaudioop:
        return

    raise RuntimeError(
        "Audio pipeline dependency missing: Python 3.13+ removed stdlib 'audioop'. "
        "Install the compatibility package with "
        "'pip install audioop-lts' or reinstall from requirements.txt."
    )


_ensure_audio_runtime()

from mcp.tools.audio_tools.tts_tool import TTSTool          # noqa: E402
from mcp.tools.audio_tools.bgm_tool import BGMTool          # noqa: E402
from mcp.tools.audio_tools.audio_merger import AudioMerger  # noqa: E402

# ---------------------------------------------------------------------------
# LangGraph imports
# ---------------------------------------------------------------------------
from langgraph.graph import StateGraph, END          # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

# ---------------------------------------------------------------------------
# Pipeline state schema
# ---------------------------------------------------------------------------


class AudioPipelineState(TypedDict):
    _input_path: str
    project_id: str
    scenes: list[dict]
    characters: list[dict]
    voice_configs: list[dict]
    timing_manifest: list[dict]
    full_audio_track: str
    errors: list[str]


# ---------------------------------------------------------------------------
# Singleton tool instances (created once, reused across nodes)
# ---------------------------------------------------------------------------
_tts_tool = TTSTool()
_bgm_tool = BGMTool()
_merger = AudioMerger()


# ===========================================================================
# Node functions
# ===========================================================================


def _infer_character_gender(character: dict) -> str:
    text = " ".join(
        str(character.get(key, ""))
        for key in ("name", "role", "voice_personality", "visual_description")
    ).lower()
    female_terms = {
        "female",
        "woman",
        "girl",
        "mother",
        "sister",
        "daughter",
        "wife",
        "aunt",
        "amira",
        "aisha",
        "fatima",
        "zainab",
        "sara",
        "sarah",
        "maryam",
        "ayesha",
    }
    male_terms = {
        "male",
        "man",
        "boy",
        "father",
        "brother",
        "son",
        "husband",
        "uncle",
        "teacher",
        "mr.",
        "owais",
        "idrees",
        "ali",
        "ahmed",
        "ahmad",
        "muhammad",
        "mohammad",
        "ateeb",
    }
    if any(term in text for term in female_terms):
        return "female"
    if any(term in text for term in male_terms):
        return "male"
    return "unknown"


def load_input_node(state: AudioPipelineState) -> AudioPipelineState:
    """Read story_output.json (preferred) or legacy handoff and populate state."""
    input_path = state.get("_input_path", "data/outputs/story_output.json")
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "scenes" in data:
            state["project_id"] = data.get("project_id", "unknown")
            state["scenes"] = data.get("scenes", [])
            state["characters"] = data.get("characters", [])
            handoff = data.get("phase2_audio_handoff", {})
        else:
            handoff = data
            story_path = Path("data/outputs/story_output.json")
            if story_path.exists():
                with story_path.open("r", encoding="utf-8") as handle:
                    story_data = json.load(handle)
                state["project_id"] = story_data.get("project_id", "unknown")
                state["scenes"] = story_data.get("scenes", [])
                state["characters"] = story_data.get("characters", [])
                story_handoff = story_data.get("phase2_audio_handoff", {})
                if story_handoff and isinstance(story_handoff, dict):
                    handoff = {**story_handoff, **handoff}
            else:
                state["project_id"] = data.get("project_id", "unknown")
                state["scenes"] = data.get("scenes", [])
                state["characters"] = data.get("characters", [])

        state["voice_configs"] = handoff.get("voice_configs", []) if isinstance(handoff, dict) else []
        if not state["voice_configs"] and state.get("characters"):
            state["voice_configs"] = [
                {
                    "character": character.get("name", ""),
                    "tts_model": "eleven_monolingual_v1",
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                }
                for character in state["characters"]
                if character.get("name")
            ]

        logger.info(
            "Loaded input: project_id=%s  scenes=%d",
            state["project_id"],
            len(state["scenes"]),
        )
        if not state["scenes"]:
            msg = f"No scenes found in input: {input_path}"
            logger.error(msg)
            state["errors"].append(msg)
    except FileNotFoundError:
        msg = f"Input file not found: {input_path}"
        logger.error(msg)
        state["errors"].append(msg)
    except json.JSONDecodeError as exc:
        msg = f"Invalid JSON in input file: {exc}"
        logger.error(msg)
        state["errors"].append(msg)

    return state


def tts_node(state: AudioPipelineState) -> AudioPipelineState:
    """Synthesise dialogue audio for every scene."""
    character_meta = {
        character.get("name"): character
        for character in state.get("characters", [])
        if character.get("name")
    }
    voice_configs = []
    for config in state.get("voice_configs", []):
        enriched = dict(config)
        meta = character_meta.get(enriched.get("character"), {})
        if meta:
            enriched.setdefault("voice_personality", meta.get("voice_personality", ""))
            enriched.setdefault("role", meta.get("role", ""))
            enriched.setdefault("gender", _infer_character_gender(meta))
        voice_configs.append(enriched)

    for scene in state.get("scenes", []):
        scene_id = scene["scene_id"]
        dialogue = scene.get("dialogue", [])
        try:
            path = _tts_tool.synthesize_scene(scene_id, dialogue, voice_configs)
            scene["_dialogue_audio"] = path
            logger.info("TTS done for %s → %s", scene_id, path)
        except Exception as exc:
            msg = f"TTS failed for scene {scene_id}: {exc}"
            logger.error(msg)
            state["errors"].append(msg)
            scene["_dialogue_audio"] = ""

    return state


def bgm_node(state: AudioPipelineState) -> AudioPipelineState:
    """Generate BGM for every scene."""
    for scene in state.get("scenes", []):
        scene_id = scene["scene_id"]
        mood = scene.get("music_mood", "ethereal")
        duration_sec = scene.get("duration_seconds", 8)
        duration_ms = int(duration_sec * 1000)
        try:
            path = _bgm_tool.get_bgm(mood, duration_ms, scene_id, scene=scene)
            scene["_bgm_audio"] = path
            logger.info("BGM done for %s → %s", scene_id, path)
        except Exception as exc:
            msg = f"BGM failed for scene {scene_id}: {exc}"
            logger.error(msg)
            state["errors"].append(msg)
            scene["_bgm_audio"] = ""

    return state


def merge_node(state: AudioPipelineState) -> AudioPipelineState:
    """Merge dialogue + BGM for every scene."""
    for scene in state.get("scenes", []):
        scene_id = scene["scene_id"]
        dialogue_path = scene.get("_dialogue_audio", "")
        bgm_path = scene.get("_bgm_audio", "")
        out_path = f"data/temp/{scene_id}_merged.mp3"
        try:
            _merger.merge(dialogue_path, bgm_path, out_path)
            scene["_merged_audio"] = out_path
            logger.info("Merge done for %s → %s", scene_id, out_path)
        except Exception as exc:
            msg = f"Merge failed for scene {scene_id}: {exc}"
            logger.error(msg)
            state["errors"].append(msg)
            scene["_merged_audio"] = ""

    return state


def concat_node(state: AudioPipelineState) -> AudioPipelineState:
    """Concatenate all scene merged audios into full_audio.mp3."""
    merged_paths = [
        scene.get("_merged_audio", "")
        for scene in state.get("scenes", [])
    ]
    full_audio_path = "data/outputs/full_audio.mp3"
    try:
        _merger.concatenate_all(merged_paths, full_audio_path)
        state["full_audio_track"] = full_audio_path
        logger.info("Full audio track → %s", full_audio_path)
    except Exception as exc:
        msg = f"Concatenation failed: {exc}"
        logger.error(msg)
        state["errors"].append(msg)
        state["full_audio_track"] = ""

    return state


def serialize_node(state: AudioPipelineState) -> AudioPipelineState:
    """Build the timing manifest and write phase2_output.json."""
    from pydub import AudioSegment

    timing_manifest = []
    cumulative_ms = 0

    for scene in state.get("scenes", []):
        scene_id = scene["scene_id"]
        dialogue_audio = scene.get("_dialogue_audio", "")
        bgm_audio = scene.get("_bgm_audio", "")
        merged_audio = scene.get("_merged_audio", "")

        # Determine actual duration from the merged file
        duration_ms = int(scene.get("duration_seconds", 8) * 1000)
        if merged_audio and Path(merged_audio).exists():
            try:
                seg = AudioSegment.from_mp3(merged_audio)
                duration_ms = len(seg)
            except Exception:
                pass  # fall back to declared duration

        start_ms = cumulative_ms
        end_ms = cumulative_ms + duration_ms
        cumulative_ms = end_ms

        timing_manifest.append(
            {
                "scene_id": scene_id,
                "dialogue_audio_file": dialogue_audio,
                "bgm_audio_file": bgm_audio,
                "merged_audio_file": merged_audio,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": duration_ms,
            }
        )

    state["timing_manifest"] = timing_manifest

    output = {
        "project_id": state.get("project_id", "unknown"),
        "timing_manifest": timing_manifest,
        "full_audio_track": state.get("full_audio_track", ""),
        "summary": {
            "total_scenes": len(state.get("scenes", [])),
            "total_duration_ms": cumulative_ms,
            "run_status": "success" if not state.get("errors") else "partial",
            "errors": state.get("errors", []),
        },
    }

    out_path = "data/outputs/phase2_output.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    logger.info("Saved phase2_output.json  (total_duration_ms=%d)", cumulative_ms)
    return state


# ===========================================================================
# Graph construction
# ===========================================================================

def _build_graph() -> Any:
    """Build and compile the LangGraph StateGraph."""
    builder = StateGraph(AudioPipelineState)

    builder.add_node("load_input_node", load_input_node)
    builder.add_node("tts_node", tts_node)
    builder.add_node("bgm_node", bgm_node)
    builder.add_node("merge_node", merge_node)
    builder.add_node("concat_node", concat_node)
    builder.add_node("serialize_node", serialize_node)

    builder.set_entry_point("load_input_node")
    builder.add_edge("load_input_node", "tts_node")
    builder.add_edge("tts_node", "bgm_node")
    builder.add_edge("bgm_node", "merge_node")
    builder.add_edge("merge_node", "concat_node")
    builder.add_edge("concat_node", "serialize_node")
    builder.add_edge("serialize_node", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


_graph = _build_graph()


# ===========================================================================
# Public entrypoint — called by Member 3 and the backend
# ===========================================================================


def run(input_path: str = "data/outputs/phase2_audio_handoff.json") -> dict:
    """
    Execute the full Phase 2 audio pipeline.

    Parameters
    ----------
    input_path : Path to story_output.json (preferred) or legacy handoff.

    Returns
    -------
    dict  Contents of phase2_output.json (timing_manifest + full_audio_track + summary).
    """
    initial_state: AudioPipelineState = {
        "_input_path": input_path,
        "project_id": "",
        "scenes": [],
        "characters": [],
        "voice_configs": [],
        "timing_manifest": [],
        "full_audio_track": "",
        "errors": [],
    }

    config = {"configurable": {"thread_id": "phase2-run"}}
    final_state = _graph.invoke(initial_state, config=config)

    # Load and return the saved output JSON
    out_path = "data/outputs/phase2_output.json"
    if Path(out_path).exists():
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Fallback: build return dict from state directly
    return {
        "project_id": final_state.get("project_id", ""),
        "timing_manifest": final_state.get("timing_manifest", []),
        "full_audio_track": final_state.get("full_audio_track", ""),
        "summary": {
            "total_scenes": len(final_state.get("scenes", [])),
            "total_duration_ms": sum(
                e.get("duration_ms", 0) for e in final_state.get("timing_manifest", [])
            ),
            "run_status": "error",
            "errors": final_state.get("errors", []),
        },
    }


# ===========================================================================
# CLI — python -m agents.audio_agent.agent
# ===========================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Phase 2 Audio Generation pipeline.")
    parser.add_argument(
        "--input",
        default="data/outputs/story_output.json",
        help="Path to story_output.json (preferred) or legacy handoff JSON",
    )
    args = parser.parse_args()

    result = run(args.input)
    print("\n=== Phase 2 Complete ===")
    print(f"Full audio track : {result.get('full_audio_track')}")
    print(f"Total scenes     : {result['summary']['total_scenes']}")
    print(f"Total duration   : {result['summary']['total_duration_ms']} ms")
    print(f"Run status       : {result['summary']['run_status']}")
    if result["summary"]["errors"]:
        print("Errors:")
        for e in result["summary"]["errors"]:
            print(f"  - {e}")
