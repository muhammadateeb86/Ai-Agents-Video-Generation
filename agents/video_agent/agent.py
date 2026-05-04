"""
Phase 3 - Video Generation & Composition

Consumes:
- Phase 1 story output (scenes + phase3 handoff metadata)
- Phase 2 timing manifest and merged audio

Produces:
- per-scene rendered images
- per-scene animated clips
- optional subtitles
- final_output.mp4
- phase3_output.json manifest
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, TypedDict

from mcp.tools.video_tools.compositor_tool import CompositorTool
from mcp.tools.video_tools.ffmpeg_tool import FFmpegTool
from mcp.tools.video_tools.subtitle_tool import SubtitleTool
from mcp.tools.vision_tools.image_gen_tool import Automatic1111ImageTool

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_ffmpeg = FFmpegTool()
_compositor = CompositorTool(_ffmpeg)
_subtitles = SubtitleTool()
_image_tool = Automatic1111ImageTool()


class VideoPipelineState(TypedDict):
    project_id: str
    scenes: list[dict]
    characters: list[dict]
    phase3_video_handoff: dict
    timing_manifest: list[dict]
    full_audio_track: str
    scene_images: list[str]
    scene_clips: list[str]
    scene_image_sources: list[str]
    subtitle_file: str
    final_video: str
    errors: list[str]


def _load_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def _normalize_transitions(transitions: list[str], scene_count: int) -> list[str]:
    if scene_count <= 0:
        return []
    if len(transitions) >= scene_count:
        return transitions[:scene_count]
    if len(transitions) == scene_count - 1:
        return ["cut", *transitions]
    if not transitions:
        return ["cut"] * scene_count
    extended = list(transitions)
    while len(extended) < scene_count:
        extended.append(extended[-1])
    return extended[:scene_count]


def run(
    story_input: str = "data/outputs/story_output.json",
    audio_input: str = "data/outputs/phase2_output.json",
    *,
    include_subtitles: bool = True,
) -> dict[str, Any]:
    story_payload = _load_json(story_input)
    audio_payload = _load_json(audio_input)

    state: VideoPipelineState = {
        "project_id": story_payload.get("project_id", ""),
        "scenes": story_payload.get("scenes", []),
        "characters": story_payload.get("characters", []),
        "phase3_video_handoff": story_payload.get("phase3_video_handoff", {}),
        "timing_manifest": audio_payload.get("timing_manifest", []),
        "full_audio_track": audio_payload.get("full_audio_track", ""),
        "scene_images": [],
        "scene_clips": [],
        "scene_image_sources": [],
        "subtitle_file": "",
        "final_video": "",
        "errors": [],
    }

    output_dir = _ensure_dir(_PROJECT_ROOT / "data" / "outputs")
    temp_dir = _ensure_dir(_PROJECT_ROOT / "data" / "temp" / "video")

    try:
        _ffmpeg.require()
    except Exception as exc:
        msg = f"Video composition requires ffmpeg: {exc}"
        logger.error(msg)
        state["errors"].append(msg)
        return _serialize_output(state, output_dir)

    scenes = state["scenes"]
    handoff = state["phase3_video_handoff"]
    prompts = handoff.get("visual_prompts", [])
    camera_movements = handoff.get("camera_movements", [])
    transitions = _normalize_transitions(handoff.get("transitions", []), len(scenes))
    timing_by_scene = {
        item.get("scene_id"): item for item in state["timing_manifest"] if item.get("scene_id")
    }

    for idx, scene in enumerate(scenes):
        scene_id = scene.get("scene_id", f"s{idx+1}")
        prompt = prompts[idx] if idx < len(prompts) else scene.get("visual_prompt", "")
        camera = camera_movements[idx] if idx < len(camera_movements) else "static"
        timing = timing_by_scene.get(scene_id, {})
        duration_ms = int(
            timing.get("duration_ms", int(scene.get("duration_seconds", 8) * 1000))
        )
        audio_path = str(timing.get("merged_audio_file", "")).strip()
        if not audio_path:
            msg = f"Missing merged audio for scene {scene_id}"
            logger.error(msg)
            state["errors"].append(msg)
            continue

        image_path = temp_dir / f"{scene_id}.png"
        clip_path = temp_dir / f"{scene_id}.mp4"
        transition_in = transitions[idx]
        transition_out = transitions[idx + 1] if idx + 1 < len(transitions) else None

        try:
            image_source = "storyboard_fallback"
            try:
                _image_tool.generate_scene_image(
                    scene=scene,
                    visual_prompt=prompt,
                    characters=state["characters"],
                    output_path=str(image_path),
                )
                image_source = "automatic1111"
            except Exception as exc:
                logger.warning(
                    "Automatic1111 image generation failed for %s; using storyboard fallback. Reason: %s",
                    scene_id,
                    exc,
                )
                _compositor.render_scene_image(
                    scene,
                    prompt,
                    camera,
                    str(image_path),
                    characters=state["characters"],
                )
            state["scene_images"].append(str(image_path))
            state["scene_image_sources"].append(image_source)
            _compositor.create_scene_clip(
                str(image_path),
                audio_path,
                str(clip_path),
                duration_ms,
                camera,
                transition_in=transition_in,
                transition_out=transition_out,
            )
            state["scene_clips"].append(str(clip_path))
            logger.info("Scene clip created for %s → %s", scene_id, clip_path)
        except Exception as exc:
            msg = f"Scene composition failed for {scene_id}: {exc}"
            logger.exception(msg)
            state["errors"].append(msg)

    if state["scene_clips"]:
        try:
            draft_path = output_dir / "final_output_draft.mp4"
            _compositor.concatenate_clips(state["scene_clips"], str(draft_path))
            final_path = output_dir / "final_output.mp4"

            if include_subtitles:
                subtitle_path = output_dir / "subtitles.srt"
                state["subtitle_file"] = _subtitles.build_srt(
                    scenes,
                    state["timing_manifest"],
                    str(subtitle_path),
                )
                try:
                    _compositor.burn_subtitles(
                        str(draft_path),
                        state["subtitle_file"],
                        str(final_path),
                    )
                except Exception as exc:
                    msg = f"Subtitle burn-in failed, keeping unsubtitled draft: {exc}"
                    logger.warning(msg)
                    state["errors"].append(msg)
                    final_path.write_bytes(draft_path.read_bytes())
            else:
                final_path.write_bytes(draft_path.read_bytes())

            state["final_video"] = str(final_path)
            logger.info("Final video exported → %s", final_path)
        except Exception as exc:
            msg = f"Final video composition failed: {exc}"
            logger.exception(msg)
            state["errors"].append(msg)

    return _serialize_output(state, output_dir)


def _serialize_output(state: VideoPipelineState, output_dir: Path) -> dict[str, Any]:
    payload = {
        "project_id": state.get("project_id", ""),
        "scene_assets": [
            {
                "scene_id": scene.get("scene_id", ""),
                "image_file": state.get("scene_images", [None] * len(state["scenes"]))[idx]
                if idx < len(state.get("scene_images", []))
                else "",
                "image_source": state.get("scene_image_sources", [None] * len(state["scenes"]))[idx]
                if idx < len(state.get("scene_image_sources", []))
                else "",
                "clip_file": state.get("scene_clips", [None] * len(state["scenes"]))[idx]
                if idx < len(state.get("scene_clips", []))
                else "",
            }
            for idx, scene in enumerate(state.get("scenes", []))
        ],
        "subtitle_file": state.get("subtitle_file", ""),
        "final_video": state.get("final_video", ""),
        "summary": {
            "total_scenes": len(state.get("scenes", [])),
            "rendered_images": len(state.get("scene_images", [])),
            "rendered_clips": len(state.get("scene_clips", [])),
            "run_status": "success" if not state.get("errors") else "partial",
            "errors": state.get("errors", []),
        },
    }
    out_path = output_dir / "phase3_output.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved phase3_output.json")
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Phase 3 Video Generation pipeline.")
    parser.add_argument(
        "--story-input",
        default="data/outputs/story_output.json",
        help="Path to story_output.json from Phase 1",
    )
    parser.add_argument(
        "--audio-input",
        default="data/outputs/phase2_output.json",
        help="Path to phase2_output.json from Phase 2",
    )
    parser.add_argument(
        "--no-subtitles",
        action="store_true",
        help="Skip subtitle generation and burn-in.",
    )
    args = parser.parse_args()

    result = run(
        story_input=args.story_input,
        audio_input=args.audio_input,
        include_subtitles=not args.no_subtitles,
    )
    print("\n=== Phase 3 Complete ===")
    print(f"Final video      : {result.get('final_video', '')}")
    print(f"Rendered scenes  : {result['summary']['rendered_clips']}")
    print(f"Run status       : {result['summary']['run_status']}")
    if result["summary"]["errors"]:
        print("Errors:")
        for error in result["summary"]["errors"]:
            print(f"  - {error}")
