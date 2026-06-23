"""
Phase 3 - Video Generation & Composition

Consumes:
- Phase 1 story output (scenes[]; phase3 handoff metadata is optional)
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

from dotenv import load_dotenv
from PIL import Image, ImageFilter

from mcp.tools.video_tools.compositor_tool import CompositorTool
from mcp.tools.video_tools.ffmpeg_tool import FFmpegTool
from mcp.tools.video_tools.lipsync_tool import Wav2LipTool
from mcp.tools.video_tools.subtitle_tool import SubtitleTool
from mcp.tools.vision_tools.image_gen_tool import Automatic1111ImageTool

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

load_dotenv()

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
    lipsync_scene_clips: list[str]
    lipsync_line_clips: list[list[str]]
    face_assets: dict[str, str]
    lipsync_enabled: bool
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


def _camera_movement_for_scene(scene: dict) -> str:
    visual_prompt = str(scene.get("visual_prompt", "")).lower()
    tone = str(scene.get("tone", "")).lower()
    if "wide" in visual_prompt or "landscape" in visual_prompt:
        return "pan_left"
    if "dynamic" in visual_prompt or tone in {"joyful", "tense"}:
        return "pan_right"
    if "close-up" in visual_prompt or "close up" in visual_prompt or tone in {"wonder", "triumphant"}:
        return "zoom_in"
    return "static"


def _transition_for_scene(scene: dict) -> str:
    tone = str(scene.get("tone", "")).lower()
    if tone == "sad":
        return "fade"
    if tone == "mysterious":
        return "dissolve"
    return "cut"


def _build_phase3_handoff_from_scenes(scenes: list[dict]) -> dict[str, list[str]]:
    transitions = [
        _transition_for_scene(scene)
        for scene in scenes[1:]
    ]
    return {
        "visual_prompts": [str(scene.get("visual_prompt", "")).strip() for scene in scenes],
        "camera_movements": [_camera_movement_for_scene(scene) for scene in scenes],
        "transitions": transitions or (["cut"] if scenes else []),
    }


def _resolve_phase3_handoff(story_payload: dict[str, Any]) -> dict[str, list[str]]:
    scenes = story_payload.get("scenes", [])
    derived = _build_phase3_handoff_from_scenes(scenes)
    raw = story_payload.get("phase3_video_handoff", {})
    if not isinstance(raw, dict):
        return derived

    resolved = dict(derived)
    for key in ("visual_prompts", "camera_movements", "transitions"):
        value = raw.get(key)
        if isinstance(value, list) and value:
            resolved[key] = value
    return resolved


def _characters_for_visual_scene(scene: dict, characters: list[dict]) -> list[dict]:
    """
    Dialogue speakers are not always visible. Use the scene description and
    visual prompt as the source of truth for who should be drawn.
    """
    visual_text = f"{scene.get('description', '')} {scene.get('visual_prompt', '')}".lower()
    dialogue_names = {
        str(line.get("character", "")).strip()
        for line in scene.get("dialogue", [])
        if str(line.get("character", "")).strip()
    }

    visible: list[dict] = []
    for character in characters:
        name = str(character.get("name", "")).strip()
        if not name or name not in dialogue_names:
            continue
        desc = str(character.get("visual_description", "")).lower()
        role_words = {
            name.lower(),
            "child" if "child" in desc or "young" in desc else "",
            "mother" if "mother" in name.lower() or "mother" in desc else "",
            "father" if "father" in name.lower() or "father" in desc else "",
        }
        if any(word and word in visual_text for word in role_words):
            visible.append(character)

    if visible:
        return visible

    first_speaker = next(iter(dialogue_names), "")
    if first_speaker:
        return [
            character
            for character in characters
            if character.get("name") == first_speaker
        ][:1] or [{"name": first_speaker, "visual_description": ""}]
    return []


def _validate_phase_alignment(story_payload: dict[str, Any], audio_payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    story_scene_ids = [scene.get("scene_id") for scene in story_payload.get("scenes", [])]
    audio_scene_ids = [item.get("scene_id") for item in audio_payload.get("timing_manifest", [])]

    if story_scene_ids and audio_scene_ids and story_scene_ids != audio_scene_ids:
        errors.append(
            "Scene order mismatch between story_output.json and phase2_output.json. "
            "Ensure both phases use the same scene ordering and IDs."
        )

    missing_audio = [scene_id for scene_id in story_scene_ids if scene_id not in audio_scene_ids]
    if missing_audio:
        errors.append(
            "Missing timing_manifest entries for scenes: " + ", ".join(missing_audio)
        )
    return errors


def _build_face_prompt(character: dict, scene: dict, visual_prompt: str) -> str:
    name = str(character.get("name", "")).strip()
    visual_desc = str(character.get("visual_description", "")).strip()
    tone = str(scene.get("tone", "")).strip()
    nonhuman_keywords = {
        "robot",
        "android",
        "mech",
        "cyborg",
        "droid",
        "machine",
        "synthetic",
        "ai",
    }
    visual_desc_lower = visual_desc.lower()
    nonhuman_desc = any(keyword in visual_desc_lower for keyword in nonhuman_keywords)
    base = (
        "single front-facing human portrait, exactly one person, exactly one face, "
        "shoulders-up, neutral background, photorealistic, centered face, unobstructed mouth"
    )
    prompt_parts = [
        base,
        f"Character: {name}" if name else "",
        f"Visual details: {visual_desc}" if visual_desc and not nonhuman_desc else "",
        f"Scene tone: {tone}" if tone else "",
        f"Scene prompt: {visual_prompt}" if visual_prompt else "",
        "sharp focus, expressive eyes, consistent lighting, cinematic portrait photo",
        "human face, natural skin texture, no helmet, no mask, no robot, no mech",
        "human likeness, organic skin, natural human facial features",
        "solo subject, symmetrical portrait, clean background",
    ]
    return ", ".join(part for part in prompt_parts if part)


def _prepare_lipsync_face_asset(face_path: str, output_dir: Path) -> str:
    """
    Wav2Lip is most stable with a single centered face. Generated 16:9 portraits
    can include duplicated side faces or extra objects, so crop to the central
    square and place that on a simple blurred canvas before inference.
    """
    source = Path(face_path)
    target = output_dir / f"{source.stem}_lipsync.png"
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return str(target)

    with Image.open(source) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        side = min(width, height)
        left = max((width - side) // 2, 0)
        top = max((height - side) // 2, 0)
        portrait = rgb.crop((left, top, left + side, top + side)).resize((720, 720))
        background = portrait.resize((1280, 720)).filter(ImageFilter.GaussianBlur(radius=24))
        background.paste(portrait, ((1280 - 720) // 2, 0))
        target.parent.mkdir(parents=True, exist_ok=True)
        background.save(target, format="PNG")
    return str(target)


def _ensure_face_asset(
    *,
    character: dict,
    scene: dict,
    visual_prompt: str,
    output_dir: Path,
    image_tool: Automatic1111ImageTool,
    compositor: CompositorTool,
    cache: dict[str, str],
) -> str:
    name = str(character.get("name", "")).strip() or "speaker"
    if name in cache and Path(cache[name]).exists():
        return cache[name]

    output_path = output_dir / f"face_{name.replace(' ', '_')}.png"
    prompt = _build_face_prompt(character, scene, visual_prompt)
    face_negative = (
        "robot, android, mech, cyborg, droid, machine, synthetic, ai, "
        "helmet, mask, visor, screen face, metal skin, plastic skin, "
        "cartoon, anime, illustration, duplicate, duplicated face, two faces, "
        "multiple people, extra person, crowd, split face, mirrored face, extra head, "
        "extra mouth, extra eyes, extra limbs, object covering mouth"
    )
    try:
        image_tool.generate_scene_image(
            scene=scene,
            visual_prompt=prompt,
            characters=[character],
            output_path=str(output_path),
            negative_prompt=face_negative,
        )
        cache[name] = _prepare_lipsync_face_asset(str(output_path), output_dir)
        return cache[name]
    except Exception as exc:
        logger.warning("Face image generation failed for %s: %s", name, exc)
        fallback_path = compositor.render_face_card(character, str(output_path))
        cache[name] = _prepare_lipsync_face_asset(fallback_path, output_dir)
        return cache[name]


def _collect_line_audio(
    *,
    scene_id: str,
    dialogue: list[dict],
    merged_audio_path: str,
    temp_dir: Path,
) -> list[tuple[str, int]]:
    from pydub import AudioSegment

    line_paths: list[str] = []
    for idx, line in enumerate(dialogue):
        character = str(line.get("character", "")).strip().replace("/", "-")
        candidate = Path(f"data/temp/{scene_id}_{character}_{idx}.mp3")
        line_paths.append(str(candidate))

    if line_paths and all(Path(path).exists() for path in line_paths):
        clips = [AudioSegment.from_mp3(path) for path in line_paths]
        return [(path, len(clip)) for path, clip in zip(line_paths, clips)]

    if not merged_audio_path or not Path(merged_audio_path).exists():
        return []

    merged = AudioSegment.from_mp3(merged_audio_path)
    total_ms = len(merged)
    if not dialogue:
        return []

    slice_ms = max(total_ms // len(dialogue), 800)
    line_audio: list[tuple[str, int]] = []
    for idx in range(len(dialogue)):
        start = idx * slice_ms
        end = total_ms if idx == len(dialogue) - 1 else min(total_ms, start + slice_ms)
        segment = merged[start:end]
        output_path = temp_dir / f"{scene_id}_line_{idx}.mp3"
        segment.export(output_path, format="mp3")
        line_audio.append((str(output_path), len(segment)))
    return line_audio


def _ensure_silence_audio(duration_ms: int, output_path: Path) -> str:
    from pydub import AudioSegment

    output_path.parent.mkdir(parents=True, exist_ok=True)
    silence = AudioSegment.silent(duration=max(duration_ms, 500))
    silence.export(output_path, format="mp3")
    return str(output_path)


def _apply_scene_fades(
    ffmpeg: FFmpegTool,
    input_path: str,
    output_path: str,
    duration_ms: int,
    transition_in: str | None,
    transition_out: str | None,
) -> str:
    duration_sec = max(duration_ms / 1000.0, 1.0)
    fade_window = min(0.4, duration_sec / 4)
    vf_parts: list[str] = []
    af_parts: list[str] = []

    if transition_in in {"fade", "dissolve"}:
        vf_parts.append(f"fade=t=in:st=0:d={fade_window}")
        af_parts.append(f"afade=t=in:st=0:d={fade_window}")
    if transition_out in {"fade", "dissolve"}:
        vf_parts.append(
            f"fade=t=out:st={max(duration_sec - fade_window, 0):.3f}:d={fade_window}"
        )
        af_parts.append(
            f"afade=t=out:st={max(duration_sec - fade_window, 0):.3f}:d={fade_window}"
        )

    if not vf_parts and not af_parts:
        Path(output_path).write_bytes(Path(input_path).read_bytes())
        return output_path

    args = [
        "-y",
        "-i",
        input_path,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
    ]
    if vf_parts:
        args.extend(["-vf", ",".join(vf_parts)])
    if af_parts:
        args.extend(["-af", ",".join(af_parts)])
    args.append(output_path)
    ffmpeg.run(args)
    return output_path


def run(
    story_input: str = "data/outputs/story_output.json",
    audio_input: str = "data/outputs/phase2_output.json",
    *,
    include_subtitles: bool = True,
    enable_lipsync: bool = True,
) -> dict[str, Any]:
    story_payload = _load_json(story_input)
    audio_payload = _load_json(audio_input)

    state: VideoPipelineState = {
        "project_id": story_payload.get("project_id", ""),
        "scenes": story_payload.get("scenes", []),
        "characters": story_payload.get("characters", []),
        "phase3_video_handoff": _resolve_phase3_handoff(story_payload),
        "timing_manifest": audio_payload.get("timing_manifest", []),
        "full_audio_track": audio_payload.get("full_audio_track", ""),
        "scene_images": [],
        "scene_clips": [],
        "scene_image_sources": [],
        "lipsync_scene_clips": [],
        "lipsync_line_clips": [],
        "face_assets": {},
        "lipsync_enabled": enable_lipsync,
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

    alignment_errors = _validate_phase_alignment(story_payload, audio_payload)
    state["errors"].extend(alignment_errors)

    lipsync_tool = Wav2LipTool()
    lipsync_available = enable_lipsync and lipsync_tool.is_available()
    if enable_lipsync and not lipsync_available:
        msg = "Lip-sync enabled but Wav2Lip is not configured; falling back to static scenes."
        logger.warning(msg)
        state["errors"].append(msg)

    face_dir = _ensure_dir(temp_dir / "faces")
    lipsync_dir = _ensure_dir(temp_dir / "lipsync")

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
            used_lipsync = False
            dialogue = scene.get("dialogue", [])
            if lipsync_available and dialogue:
                line_audio = _collect_line_audio(
                    scene_id=scene_id,
                    dialogue=dialogue,
                    merged_audio_path=audio_path,
                    temp_dir=temp_dir,
                )
                line_clips: list[str] = []
                for line_idx, line in enumerate(dialogue):
                    if line_idx >= len(line_audio):
                        break
                    line_audio_path, _ = line_audio[line_idx]
                    character_name = str(line.get("character", "")).strip()
                    character = next(
                        (c for c in state["characters"] if c.get("name") == character_name),
                        {"name": character_name, "visual_description": ""},
                    )
                    face_path = _ensure_face_asset(
                        character=character,
                        scene=scene,
                        visual_prompt=prompt,
                        output_dir=face_dir,
                        image_tool=_image_tool,
                        compositor=_compositor,
                        cache=state["face_assets"],
                    )
                    out_path = lipsync_dir / f"{scene_id}_line_{line_idx}.mp4"
                    try:
                        lipsync_tool.synthesize(face_path, line_audio_path, str(out_path))
                        line_clips.append(str(out_path))
                    except Exception as exc:
                        msg = f"Lip-sync failed for {scene_id} line {line_idx}: {exc}"
                        logger.warning(msg)
                        state["errors"].append(msg)
                        line_clips = []
                        break

                if line_clips:
                    state["lipsync_line_clips"].append(line_clips)
                    combined_path = lipsync_dir / f"{scene_id}_lipsync.mp4"
                    _compositor.concatenate_clips(line_clips, str(combined_path))

                    try:
                        current_ms = _ffmpeg.probe_duration_ms(combined_path)
                    except Exception:
                        current_ms = 0

                    if current_ms and current_ms < duration_ms:
                        silence_path = Path(temp_dir) / f"{scene_id}_pad_silence.mp3"
                        _ensure_silence_audio(duration_ms - current_ms, silence_path)
                        pad_clip = lipsync_dir / f"{scene_id}_pad.mp4"
                        last_face = face_path
                        _compositor.create_scene_clip(
                            last_face,
                            str(silence_path),
                            str(pad_clip),
                            duration_ms - current_ms,
                            "static",
                        )
                        _compositor.concatenate_clips(
                            [str(combined_path), str(pad_clip)],
                            str(combined_path),
                        )

                    faded_path = lipsync_dir / f"{scene_id}_lipsync_faded.mp4"
                    _apply_scene_fades(
                        _ffmpeg,
                        str(combined_path),
                        str(faded_path),
                        duration_ms,
                        transition_in,
                        transition_out,
                    )
                    state["lipsync_scene_clips"].append(str(faded_path))
                    state["scene_clips"].append(str(faded_path))
                    used_lipsync = True
                    logger.info("Lip-sync clip created for %s → %s", scene_id, faded_path)

            if not used_lipsync:
                image_source = "storyboard_fallback"
                visible_characters = _characters_for_visual_scene(scene, state["characters"])
                try:
                    _image_tool.generate_scene_image(
                        scene=scene,
                        visual_prompt=prompt,
                        characters=visible_characters,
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
                        characters=visible_characters,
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
                "lipsync_clip_file": state.get("lipsync_scene_clips", [None] * len(state["scenes"]))[idx]
                if idx < len(state.get("lipsync_scene_clips", []))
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
            "lipsync_enabled": state.get("lipsync_enabled", False),
            "lipsync_scenes": len(state.get("lipsync_scene_clips", [])),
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
    parser.add_argument(
        "--no-lipsync",
        action="store_true",
        help="Disable lip-sync generation even if Wav2Lip is configured.",
    )
    args = parser.parse_args()

    result = run(
        story_input=args.story_input,
        audio_input=args.audio_input,
        include_subtitles=not args.no_subtitles,
        enable_lipsync=not args.no_lipsync,
    )
    print("\n=== Phase 3 Complete ===")
    print(f"Final video      : {result.get('final_video', '')}")
    print(f"Rendered scenes  : {result['summary']['rendered_clips']}")
    print(f"Run status       : {result['summary']['run_status']}")
    if result["summary"]["errors"]:
        print("Errors:")
        for error in result["summary"]["errors"]:
            print(f"  - {error}")
