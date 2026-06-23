from __future__ import annotations

import json
import os
import sys
import tempfile
from base64 import b64encode
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _sample_story_payload() -> dict:
    return {
        "project_id": "video-test-project",
        "scenes": [
            {
                "scene_id": "s1",
                "description": "A curious robot notices color for the first time.",
                "dialogue": [
                    {"character": "Unit 734", "line": "What is this sensation?"}
                ],
                "visual_prompt": "A cinematic laboratory scene with a chrome robot and glowing paint.",
                "tone": "wonder",
                "duration_seconds": 3,
                "music_mood": "ethereal",
            },
            {
                "scene_id": "s2",
                "description": "The robot paints an original abstract canvas.",
                "dialogue": [
                    {"character": "Unit 734", "line": "This output is... mine."}
                ],
                "visual_prompt": "A warm studio with expressive paint strokes and dramatic light.",
                "tone": "triumphant",
                "duration_seconds": 2,
                "music_mood": "dramatic",
            },
        ],
        "phase3_video_handoff": {
            "visual_prompts": [
                "A cinematic laboratory scene with a chrome robot and glowing paint.",
                "A warm studio with expressive paint strokes and dramatic light.",
            ],
            "camera_movements": ["zoom_in", "pan_left"],
            "transitions": ["fade"],
        },
    }


def _sample_story_payload_without_handoff() -> dict:
    payload = _sample_story_payload()
    payload.pop("phase3_video_handoff", None)
    return payload


def _sample_audio_payload(tmp_root: str) -> dict:
    return {
        "project_id": "video-test-project",
        "timing_manifest": [
            {
                "scene_id": "s1",
                "merged_audio_file": str(Path(tmp_root) / "data" / "temp" / "s1_merged.mp3"),
                "start_ms": 0,
                "end_ms": 3000,
                "duration_ms": 3000,
            },
            {
                "scene_id": "s2",
                "merged_audio_file": str(Path(tmp_root) / "data" / "temp" / "s2_merged.mp3"),
                "start_ms": 3000,
                "end_ms": 5000,
                "duration_ms": 2000,
            },
        ],
        "full_audio_track": str(Path(tmp_root) / "data" / "outputs" / "full_audio.mp3"),
        "summary": {"run_status": "success", "errors": []},
    }


def test_subtitle_tool_distributes_lines():
    from mcp.tools.video_tools.subtitle_tool import SubtitleTool

    tool = SubtitleTool()
    tmp_dir = tempfile.mkdtemp()
    out_path = os.path.join(tmp_dir, "subtitles.srt")
    result = tool.build_srt(
        scenes=_sample_story_payload()["scenes"],
        timing_manifest=_sample_audio_payload(tmp_dir)["timing_manifest"],
        out_path=out_path,
    )
    text = Path(result).read_text(encoding="utf-8")
    assert "Unit 734: What is this sensation?" in text
    assert "00:00:00,000 --> 00:00:03,000" in text


def test_compositor_renders_scene_image():
    from mcp.tools.video_tools.compositor_tool import CompositorTool

    tool = CompositorTool()
    tmp_dir = tempfile.mkdtemp()
    output = Path(tmp_dir) / "scene.png"
    scene = _sample_story_payload()["scenes"][0]
    result = tool.render_scene_image(
        scene,
        scene["visual_prompt"],
        "zoom_in",
        str(output),
    )
    assert Path(result).exists()
    assert Path(result).stat().st_size > 0


def test_automatic1111_image_tool_saves_png():
    from mcp.tools.vision_tools.image_gen_tool import Automatic1111ImageTool

    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    encoded = b64encode(png_bytes).decode("ascii")
    tool = Automatic1111ImageTool(base_url="http://127.0.0.1:7860")
    scene = _sample_story_payload()["scenes"][0]
    tmp_dir = tempfile.mkdtemp()
    output = Path(tmp_dir) / "generated.png"

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"images": [encoded]}

    with patch("mcp.tools.vision_tools.image_gen_tool.requests.post", return_value=_Resp()):
        result = tool.generate_scene_image(
            scene=scene,
            visual_prompt=scene["visual_prompt"],
            characters=[],
            output_path=str(output),
        )

    assert Path(result).exists()
    assert Path(result).read_bytes().startswith(b"\x89PNG")


def test_automatic1111_prompt_omits_dialogue_context_and_limits_single_subject():
    from mcp.tools.vision_tools.image_gen_tool import Automatic1111ImageTool

    scene = _sample_story_payload()["scenes"][0]
    prompt = Automatic1111ImageTool._build_prompt(
        scene,
        scene["visual_prompt"],
        [{"name": "Unit 734", "visual_description": "chrome robot"}],
    )

    assert "Dialogue context" not in prompt
    assert "Exactly one visible person/character" in prompt


def test_video_agent_returns_manifest_when_ffmpeg_missing():
    from agents.video_agent.agent import run

    tmp_dir = tempfile.mkdtemp()
    story_path = Path(tmp_dir) / "story_output.json"
    audio_path = Path(tmp_dir) / "phase2_output.json"
    story_path.write_text(json.dumps(_sample_story_payload()), encoding="utf-8")
    audio_path.write_text(json.dumps(_sample_audio_payload(tmp_dir)), encoding="utf-8")

    with patch("agents.video_agent.agent._ffmpeg.require", side_effect=RuntimeError("missing ffmpeg")):
        result = run(str(story_path), str(audio_path))

    assert result["summary"]["run_status"] == "partial"
    assert "missing ffmpeg" in result["summary"]["errors"][0]


def test_video_agent_accepts_story_output_without_phase3_handoff():
    from agents.video_agent.agent import run

    tmp_dir = tempfile.mkdtemp()
    story_path = Path(tmp_dir) / "story_output.json"
    audio_path = Path(tmp_dir) / "phase2_output.json"
    story_path.write_text(json.dumps(_sample_story_payload_without_handoff()), encoding="utf-8")
    audio_path.write_text(json.dumps(_sample_audio_payload(tmp_dir)), encoding="utf-8")

    with patch("agents.video_agent.agent._ffmpeg.require", side_effect=RuntimeError("missing ffmpeg")):
        result = run(str(story_path), str(audio_path))

    assert result["summary"]["total_scenes"] == 2
    assert result["summary"]["run_status"] == "partial"


def test_lipsync_face_asset_is_centered_single_frame():
    from PIL import Image

    from agents.video_agent.agent import _prepare_lipsync_face_asset

    tmp_dir = Path(tempfile.mkdtemp())
    source = tmp_dir / "wide_face.png"
    Image.new("RGB", (1280, 720), (240, 220, 200)).save(source)

    result = _prepare_lipsync_face_asset(str(source), tmp_dir)

    with Image.open(result) as image:
        assert image.size == (1280, 720)
        assert Path(result).name == "wide_face_lipsync.png"


def test_video_agent_filters_visual_characters_from_scene_text():
    from agents.video_agent.agent import _characters_for_visual_scene

    scene = {
        "description": "Father returns empty-handed from the market.",
        "dialogue": [
            {"character": "Father", "line": "No milk today."},
            {"character": "Ateeb", "line": "But I am hungry."},
        ],
        "visual_prompt": "A dramatic shot of a worn-out father standing alone at a market stall.",
    }
    characters = [
        {"name": "Father", "visual_description": "worn-out father"},
        {"name": "Ateeb", "visual_description": "young child"},
    ]

    visible = _characters_for_visual_scene(scene, characters)

    assert [character["name"] for character in visible] == ["Father"]


def test_video_agent_falls_back_when_automatic1111_fails():
    from agents.video_agent.agent import run

    tmp_dir = tempfile.mkdtemp()
    story_path = Path(tmp_dir) / "story_output.json"
    audio_path = Path(tmp_dir) / "phase2_output.json"
    story_path.write_text(json.dumps(_sample_story_payload()), encoding="utf-8")
    audio_path.write_text(json.dumps(_sample_audio_payload(tmp_dir)), encoding="utf-8")

    with patch("agents.video_agent.agent._ffmpeg.require", side_effect=RuntimeError("missing ffmpeg")), \
         patch("mcp.tools.vision_tools.image_gen_tool.requests.post", side_effect=RuntimeError("a1111 down")):
        result = run(str(story_path), str(audio_path))

    assert result["summary"]["run_status"] == "partial"


@pytest.mark.skipif(os.environ.get("RUN_FFMPEG_TESTS") != "1", reason="ffmpeg integration is optional")
def test_video_agent_full_pipeline_with_ffmpeg():
    from pydub import AudioSegment

    from agents.video_agent.agent import run

    tmp_dir = tempfile.mkdtemp()
    data_root = Path(tmp_dir) / "data"
    (data_root / "temp").mkdir(parents=True, exist_ok=True)
    (data_root / "outputs").mkdir(parents=True, exist_ok=True)

    for name, duration in [("s1_merged.mp3", 3000), ("s2_merged.mp3", 2000), ("full_audio.mp3", 5000)]:
        clip = AudioSegment.silent(duration=duration).set_channels(1).set_frame_rate(44100)
        clip.export(data_root / "temp" / name if name != "full_audio.mp3" else data_root / "outputs" / name, format="mp3")

    story = _sample_story_payload()
    audio = _sample_audio_payload(tmp_dir)
    story_path = Path(tmp_dir) / "story_output.json"
    audio_path = Path(tmp_dir) / "phase2_output.json"
    story_path.write_text(json.dumps(story), encoding="utf-8")
    audio_path.write_text(json.dumps(audio), encoding="utf-8")

    original_cwd = os.getcwd()
    os.chdir(PROJECT_ROOT)
    try:
        result = run(str(story_path), str(audio_path))
    finally:
        os.chdir(original_cwd)

    assert result["summary"]["rendered_clips"] == 2
    assert result["final_video"]
    assert Path(result["final_video"]).exists()
