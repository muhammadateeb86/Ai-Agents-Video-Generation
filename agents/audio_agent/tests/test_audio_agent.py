"""
Unit tests for Phase 2 — Audio Generation Pipeline.

Run with:
    python -m pytest agents/audio_agent/tests/test_audio_agent.py -v

Requirements:
    pip install pytest responses pydub
    ffmpeg must be installed on the system.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_silent_mp3(path: str, duration_ms: int = 2000) -> str:
    """Create a silent mp3 file for testing purposes."""
    from pydub import AudioSegment

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    silence = AudioSegment.silent(duration=duration_ms).set_channels(1).set_frame_rate(44100)
    silence.export(path, format="mp3")
    return path


def _sample_handoff(tmp_dir: str) -> dict:
    """Return a minimal phase2_audio_handoff structure."""
    return {
        "project_id": "test-project-001",
        "scenes": [
            {
                "scene_id": "s1",
                "dialogue": [
                    {"character": "Astronaut", "line": "I can't believe this."},
                    {"character": "Robot", "line": "Fascinating discovery."},
                ],
                "tone": "wonder",
                "music_mood": "ethereal",
                "duration_seconds": 4,
            },
            {
                "scene_id": "s2",
                "dialogue": [
                    {"character": "Astronaut", "line": "We must report back."},
                ],
                "tone": "tense",
                "music_mood": "tense",
                "duration_seconds": 4,
            },
        ],
        "characters": [
            {"name": "Astronaut", "voice_personality": "calm and thoughtful"},
            {"name": "Robot", "voice_personality": "precise and analytical"},
        ],
        "phase2_audio_handoff": {
            "voice_configs": [
                {
                    "character": "Astronaut",
                    "tts_model": "eleven_monolingual_v1",
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                },
                {
                    "character": "Robot",
                    "tts_model": "eleven_monolingual_v1",
                    "stability": 0.6,
                    "similarity_boost": 0.8,
                },
            ],
            "music_moods": ["ethereal", "tense"],
        },
    }


# ===========================================================================
# TTSTool tests
# ===========================================================================


class TestTTSTool(unittest.TestCase):
    """Tests for mcp/tools/audio_tools/tts_tool.py"""

    def setUp(self):
        from mcp.tools.audio_tools.tts_tool import TTSTool

        self.tool = TTSTool()
        self.tmp = tempfile.mkdtemp()

    # -----------------------------------------------------------------------
    # test_tts_produces_audio_file
    # -----------------------------------------------------------------------
    @patch("mcp.tools.audio_tools.tts_tool.requests.post")
    def test_tts_produces_audio_file(self, mock_post):
        """TTSTool.synthesize() must create a non-empty .mp3 file."""
        from pydub import AudioSegment

        # Build a valid mp3 byte payload from a silent AudioSegment
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            seg = AudioSegment.silent(duration=1000).set_channels(1).set_frame_rate(44100)
            seg.export(tmp.name, format="mp3")
            mp3_bytes = Path(tmp.name).read_bytes()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = mp3_bytes
        mock_post.return_value = mock_response

        # Give the tool an API key so it tries ElevenLabs
        self.tool.api_key = "fake-key"

        out_path = os.path.join(self.tmp, "s1_Astronaut_0.mp3")
        with patch.object(self.tool, "synthesize", wraps=self.tool.synthesize) as _:
            # Directly test _elevenlabs_synthesize
            result = self.tool._elevenlabs_synthesize(
                "Astronaut", "Hello world.", out_path, 0.5, 0.75
            )

        self.assertTrue(result, "ElevenLabs synthesize should return True on HTTP 200")
        self.assertTrue(Path(out_path).exists(), "Output mp3 file must exist")
        self.assertGreater(Path(out_path).stat().st_size, 0, "Output mp3 must be non-empty")

    # -----------------------------------------------------------------------
    # test_tts_silent_fallback
    # -----------------------------------------------------------------------
    def test_tts_silent_fallback_creates_file(self):
        """_silent_fallback must produce a non-empty mp3 even without ElevenLabs."""
        from mcp.tools.audio_tools.tts_tool import TTSTool

        out_path = os.path.join(self.tmp, "fallback.mp3")
        TTSTool._silent_fallback("Test line.", out_path)
        self.assertTrue(Path(out_path).exists())
        self.assertGreater(Path(out_path).stat().st_size, 0)

    def test_fallback_profiles_are_character_specific(self):
        """Local fallback profiles should create distinct voices per character."""
        teacher = self.tool._voice_profile(
            "Teacher",
            {"voice_personality": "authoritative and frustrated"},
        )
        student = self.tool._voice_profile(
            "Student",
            {"voice_personality": "young defensive student"},
        )

        self.assertNotEqual(teacher["pitch"], student["pitch"])
        self.assertNotEqual(teacher["filter"], student["filter"])


# ===========================================================================
# BGMTool tests
# ===========================================================================


class TestBGMTool(unittest.TestCase):
    """Tests for mcp/tools/audio_tools/bgm_tool.py"""

    def setUp(self):
        from mcp.tools.audio_tools.bgm_tool import BGMTool

        self.tool = BGMTool()
        self.tmp = tempfile.mkdtemp()

    # -----------------------------------------------------------------------
    # test_bgm_produces_audio_file
    # -----------------------------------------------------------------------
    def test_bgm_produces_audio_file(self):
        """BGMTool.get_bgm() must create a non-empty .mp3 file at the correct path."""
        # Redirect output to temp dir
        with patch("mcp.tools.audio_tools.bgm_tool.BGMTool.get_bgm", wraps=self.tool.get_bgm):
            out_path = self.tool.get_bgm("ethereal", 3000, "s1_test")

        self.assertTrue(Path(out_path).exists(), f"BGM file not found: {out_path}")
        self.assertGreater(Path(out_path).stat().st_size, 0, "BGM file must be non-empty")

    # -----------------------------------------------------------------------
    # test_bgm_duration_matches
    # -----------------------------------------------------------------------
    def test_bgm_duration_matches_target(self):
        """get_bgm() must produce audio within ±200 ms of the requested duration."""
        from pydub import AudioSegment

        target_ms = 5000
        out_path = self.tool.get_bgm("tense", target_ms, "s_dur_test")
        audio = AudioSegment.from_mp3(out_path)

        self.assertAlmostEqual(len(audio), target_ms, delta=200)

    # -----------------------------------------------------------------------
    # test_bgm_unknown_mood_uses_default
    # -----------------------------------------------------------------------
    def test_bgm_unknown_mood_falls_back_to_default(self):
        """get_bgm() should not raise for an unknown mood."""
        try:
            out_path = self.tool.get_bgm("unknown_mood_xyz", 2000, "s_unknown")
            self.assertTrue(Path(out_path).exists())
        except Exception as exc:
            self.fail(f"get_bgm raised unexpectedly for unknown mood: {exc}")


# ===========================================================================
# AudioMerger tests
# ===========================================================================


class TestAudioMerger(unittest.TestCase):
    """Tests for mcp/tools/audio_tools/audio_merger.py"""

    def setUp(self):
        from mcp.tools.audio_tools.audio_merger import AudioMerger

        self.merger = AudioMerger()
        self.tmp = tempfile.mkdtemp()

        self.dialogue_path = os.path.join(self.tmp, "dialogue.mp3")
        self.bgm_path = os.path.join(self.tmp, "bgm.mp3")
        _make_silent_mp3(self.dialogue_path, 2000)
        _make_silent_mp3(self.bgm_path, 3000)

    # -----------------------------------------------------------------------
    # test_merge_produces_combined_file
    # -----------------------------------------------------------------------
    def test_merge_produces_combined_file(self):
        """AudioMerger.merge() must create a non-empty merged .mp3."""
        out_path = os.path.join(self.tmp, "merged.mp3")
        result = self.merger.merge(self.dialogue_path, self.bgm_path, out_path)
        self.assertEqual(result, out_path)
        self.assertTrue(Path(out_path).exists())
        self.assertGreater(Path(out_path).stat().st_size, 0)

    # -----------------------------------------------------------------------
    # test_merge_handles_missing_dialogue
    # -----------------------------------------------------------------------
    def test_merge_handles_missing_dialogue(self):
        """merge() must not raise when dialogue file does not exist."""
        out_path = os.path.join(self.tmp, "merged_no_dialogue.mp3")
        try:
            self.merger.merge("/nonexistent/dialogue.mp3", self.bgm_path, out_path)
            self.assertTrue(Path(out_path).exists())
        except Exception as exc:
            self.fail(f"merge raised unexpectedly: {exc}")


# ===========================================================================
# Integration tests — full pipeline
# ===========================================================================


class TestAudioAgentIntegration(unittest.TestCase):
    """
    Integration tests that exercise the full LangGraph pipeline.
    ElevenLabs HTTP calls are mocked; real pydub/ffmpeg is used.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.input_path = os.path.join(self.tmp, "phase2_audio_handoff.json")
        self.output_path = os.path.join(self.tmp, "phase2_output.json")

        # Write sample handoff JSON
        handoff = _sample_handoff(self.tmp)
        with open(self.input_path, "w") as f:
            json.dump(handoff, f)

        # Patch data paths so all output lands in self.tmp
        self._patches = []
        for mod_path, attr, new_val in [
            ("agents.audio_agent.agent", "_graph", None),  # rebuilt per test
        ]:
            pass  # We patch via environment / monkeypatch below

    def _run_pipeline(self) -> dict:
        """Run the pipeline with ElevenLabs mocked to return silent mp3."""
        from pydub import AudioSegment

        # Build silent mp3 bytes to return from mocked ElevenLabs
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            seg = AudioSegment.silent(duration=1500).set_channels(1).set_frame_rate(44100)
            seg.export(tmp.name, format="mp3")
            mp3_bytes = Path(tmp.name).read_bytes()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = mp3_bytes

        with patch("mcp.tools.audio_tools.tts_tool.requests.post", return_value=mock_response), \
             patch.dict(os.environ, {"ELEVENLABS_API_KEY": "fake-test-key"}), \
             patch("agents.audio_agent.agent._tts_tool.api_key", "fake-test-key"):

            # Redirect output paths by monkeypatching the path strings isn't trivial;
            # instead we temporarily change working directory to tmp
            original_cwd = os.getcwd()
            os.makedirs(os.path.join(self.tmp, "data", "outputs"), exist_ok=True)
            os.makedirs(os.path.join(self.tmp, "data", "temp"), exist_ok=True)
            os.makedirs(os.path.join(self.tmp, "data", "bgm"), exist_ok=True)
            os.chdir(self.tmp)
            try:
                from agents.audio_agent.agent import run
                result = run(self.input_path)
            finally:
                os.chdir(original_cwd)

        return result

    # -----------------------------------------------------------------------
    # test_timing_manifest_has_all_scenes
    # -----------------------------------------------------------------------
    def test_timing_manifest_has_all_scenes(self):
        """timing_manifest must contain one entry per scene."""
        result = self._run_pipeline()
        self.assertIn("timing_manifest", result)
        self.assertEqual(len(result["timing_manifest"]), 2)

    # -----------------------------------------------------------------------
    # test_timing_ms_fields_are_positive
    # -----------------------------------------------------------------------
    def test_timing_ms_fields_are_positive(self):
        """start_ms, end_ms, duration_ms must all be >= 0 and end > start."""
        result = self._run_pipeline()
        for entry in result["timing_manifest"]:
            self.assertGreaterEqual(entry["start_ms"], 0)
            self.assertGreater(entry["end_ms"], 0)
            self.assertGreater(entry["duration_ms"], 0)
            self.assertGreater(entry["end_ms"], entry["start_ms"])

    # -----------------------------------------------------------------------
    # test_full_audio_track_exists
    # -----------------------------------------------------------------------
    def test_full_audio_track_exists(self):
        """full_audio_track field must point to an existing mp3 file."""
        result = self._run_pipeline()
        full_track = result.get("full_audio_track", "")
        self.assertTrue(full_track, "full_audio_track should not be empty")
        self.assertTrue(
            Path(full_track).exists() or
            Path(os.path.join(self.tmp, full_track)).exists(),
            f"full_audio.mp3 not found at: {full_track}",
        )

    # -----------------------------------------------------------------------
    # test_output_json_matches_schema
    # -----------------------------------------------------------------------
    def test_output_json_matches_schema(self):
        """phase2_output.json must match the exact required schema."""
        result = self._run_pipeline()

        # Top-level keys
        for key in ("project_id", "timing_manifest", "full_audio_track", "summary"):
            self.assertIn(key, result, f"Missing top-level key: {key}")

        # Summary keys
        summary = result["summary"]
        for key in ("total_scenes", "total_duration_ms", "run_status", "errors"):
            self.assertIn(key, summary, f"Missing summary key: {key}")

        # Manifest entry keys
        if result["timing_manifest"]:
            entry = result["timing_manifest"][0]
            for key in (
                "scene_id",
                "dialogue_audio_file",
                "bgm_audio_file",
                "merged_audio_file",
                "start_ms",
                "end_ms",
                "duration_ms",
            ):
                self.assertIn(key, entry, f"Missing timing_manifest key: {key}")

    # -----------------------------------------------------------------------
    # test_cumulative_timing
    # -----------------------------------------------------------------------
    def test_cumulative_timing_across_scenes(self):
        """end_ms of scene N must equal start_ms of scene N+1."""
        result = self._run_pipeline()
        manifest = result["timing_manifest"]
        for i in range(len(manifest) - 1):
            self.assertEqual(
                manifest[i]["end_ms"],
                manifest[i + 1]["start_ms"],
                "Timing must be cumulative: scene[i].end_ms == scene[i+1].start_ms",
            )

    # -----------------------------------------------------------------------
    # test_project_id_propagated
    # -----------------------------------------------------------------------
    def test_project_id_propagated(self):
        """project_id in output must match the one from input."""
        result = self._run_pipeline()
        self.assertEqual(result["project_id"], "test-project-001")


# ===========================================================================
# Run directly
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
