from __future__ import annotations

from pathlib import Path

from PIL import Image

from agents.edit_agent.intent_classifier import classify
from agents.edit_agent.executor import EditExecutor
from state_manager.state_manager import StateManager


def test_classifier_detects_required_examples():
    assert classify("Change voice tone", use_llm=False).target == "audio"
    assert classify("Make scene 2 darker", use_llm=False).intent == "apply_visual_filter"
    assert classify("Add background music", use_llm=False).intent == "add_background_music"
    assert classify("Remove the subtitle", use_llm=False).target == "video"
    assert classify("Speed up scene 3", use_llm=False).intent == "speed_up_scene"
    assert classify("Regenerate the script", use_llm=False).target == "script"
    assert classify("Undo version 1", use_llm=False).target == "state"


def test_classifier_fallback_understands_lighter_mode():
    intent = classify("apply lighter mode to scene 2", use_llm=False)

    assert intent.intent == "apply_visual_filter"
    assert intent.scope == "s2"
    assert intent.parameters["filter"] == "brighter"


def test_filter_image_darker(tmp_path: Path):
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (10, 10), (200, 200, 200)).save(image_path)

    EditExecutor()._filter_image(image_path, "darker")

    with Image.open(image_path) as image:
        assert image.getpixel((0, 0))[0] < 200


def test_filter_image_lighter_alias(tmp_path: Path):
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (10, 10), (100, 100, 100)).save(image_path)

    EditExecutor()._filter_image(image_path, "lighter")

    with Image.open(image_path) as image:
        assert image.getpixel((0, 0))[0] > 100


def test_state_manager_history_is_list():
    assert isinstance(StateManager().history(), list)
