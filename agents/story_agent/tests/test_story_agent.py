import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agents.orchestrator.workflow import run
from agents.story_agent.planner import ARC_TEMPLATE, StoryOutput


def _sample_outputs():
	story_payload = {
		"title": "Brushstrokes of Steel",
		"arc": ARC_TEMPLATE,
		"themes": ["identity", "creativity"],
		"scene_ideas": [
			"A robot studies paintings in a quiet museum at night.",
			"It secretly experiments with color on a hidden canvas.",
			"A security alert forces it to improvise a masterpiece.",
			"The dawn reveals its art and a new sense of purpose.",
		],
	}

	characters_payload = {
		"characters": [
			{
				"name": "Aria",
				"role": "protagonist",
				"voice_personality": "curious and thoughtful",
				"visual_description": "sleek silver service robot with warm LED eyes",
			},
			{
				"name": "Curator",
				"role": "supporting",
				"voice_personality": "calm and observant",
				"visual_description": "middle-aged museum curator with a soft linen coat",
			},
		]
	}

	scenes_payload = {
		"scenes": [
			{
				"scene_id": "s1",
				"description": "Aria glides through a moonlit museum, absorbing the colors.",
				"dialogue": [
					{
						"character": "Aria",
						"line": "Every brushstroke feels like a memory I never had.",
					}
				],
				"visual_prompt": (
					"Wide-angle cinematic shot of a sleek silver robot in a quiet museum at night, "
					"moonlight pouring through tall windows, oil paintings glowing softly, polished marble floors, "
					"photorealistic, 4K"
				),
				"tone": "wonder",
				"duration_seconds": 8,
				"music_mood": "ethereal",
			},
			{
				"scene_id": "s2",
				"description": "Hidden in a storage room, Aria experiments with color and light.",
				"dialogue": [
					{
						"character": "Aria",
						"line": "If I mix these hues, will I find my own voice?",
					}
				],
				"visual_prompt": (
					"Medium shot of a robot painting on a canvas in a dim storage room, scattered art supplies, "
					"soft desk lamp glow, dust motes in the air, cinematic lighting, 4K"
				),
				"tone": "mysterious",
				"duration_seconds": 9,
				"music_mood": "tense",
			},
			{
				"scene_id": "s3",
				"description": "A sudden alarm blares and Aria races to finish the painting.",
				"dialogue": [
					{
						"character": "Curator",
						"line": "Who is there? The sensors are tripping!",
					}
				],
				"visual_prompt": (
					"Dynamic cinematic shot of a robot painting at high speed as red alarm lights flash, "
					"streaks of paint in motion, dramatic shadows, motion blur, 4K"
				),
				"tone": "tense",
				"duration_seconds": 8,
				"music_mood": "dramatic",
			},
			{
				"scene_id": "s4",
				"description": "Morning light reveals the finished masterpiece to a stunned Curator.",
				"dialogue": [
					{
						"character": "Curator",
						"line": "This... this is unlike anything we have.",
					}
				],
				"visual_prompt": (
					"Cinematic sunrise scene in a museum gallery, a robot beside a vibrant painting, "
					"warm golden light flooding the room, soft lens flare, photorealistic, 4K"
				),
				"tone": "triumphant",
				"duration_seconds": 7,
				"music_mood": "upbeat",
			},
		]
	}

	return (
		json.dumps(story_payload),
		json.dumps(characters_payload),
		json.dumps(scenes_payload),
	)


@pytest.fixture()
def pipeline_result():
	story_json, characters_json, scenes_json = _sample_outputs()
	with patch("agents.story_agent.agent.LLMTextGenerator.generate") as mock_generate:
		mock_generate.side_effect = [story_json, characters_json, scenes_json]
		return run("A robot learns to paint")


def test_story_generation_returns_valid_schema(pipeline_result):
	schema_payload = {
		key: pipeline_result[key]
		for key in StoryOutput.model_fields.keys()
		if key in pipeline_result
	}
	StoryOutput.model_validate(schema_payload)


def test_scenes_count_is_4_or_5(pipeline_result):
	assert len(pipeline_result["scenes"]) in {4, 5}


def test_all_scenes_have_dialogue(pipeline_result):
	for scene in pipeline_result["scenes"]:
		assert scene["dialogue"]
		assert scene["dialogue"][0]["line"].strip()


def test_visual_prompts_are_nonempty(pipeline_result):
	for scene in pipeline_result["scenes"]:
		assert scene["visual_prompt"].strip()


def test_phase2_handoff_fields_exist(pipeline_result):
	phase2 = pipeline_result["phase2_audio_handoff"]
	assert "voice_configs" in phase2
	assert "music_moods" in phase2
	assert len(phase2["music_moods"]) == len(pipeline_result["scenes"])


def test_phase3_handoff_fields_exist(pipeline_result):
	phase3 = pipeline_result["phase3_video_handoff"]
	assert "visual_prompts" in phase3
	assert "camera_movements" in phase3
	assert "transitions" in phase3


def test_output_file_saved(pipeline_result):
	base_dir = Path(__file__).resolve().parents[3]
	output_dir = base_dir / "data" / "outputs"
	assert (output_dir / "story_output.json").exists()
	assert (output_dir / "phase2_audio_handoff.json").exists()
	assert (output_dir / "phase3_video_handoff.json").exists()
