from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agents.orchestrator.state import PipelineState
from mcp.tools.llm_tools.json_structurer import JSONStructurer
from mcp.tools.llm_tools.text_generator import LLMTextGenerator

from .planner import (
	ARC_TEMPLATE,
	CHARACTER_PROMPT,
	SCRIPT_PROMPT,
	STORY_PROMPT,
	CharactersPayload,
	ScenesPayload,
	StoryOutline,
	StoryOutput,
	VoiceConfig,
)

_LLM = LLMTextGenerator()
_STRUCTURER = JSONStructurer()


def _ensure_summary(state: Dict[str, Any]) -> Dict[str, Any]:
	summary = state.get("summary")
	if not isinstance(summary, dict):
		summary = {
			"total_scenes": 0,
			"estimated_duration_seconds": 0,
			"run_status": "running",
			"errors": [],
			"tools_log": [],
		}
	summary.setdefault("errors", [])
	summary.setdefault("tools_log", [])
	state["summary"] = summary
	if "errors" not in state or not isinstance(state["errors"], list):
		state["errors"] = list(summary["errors"])
	return summary


def _add_tool_log(state: Dict[str, Any], entry: str) -> None:
	summary = _ensure_summary(state)
	summary["tools_log"].append(entry)


def _story_summary_payload(story: Dict[str, Any]) -> Dict[str, Any]:
	return {
		"title": story.get("title", ""),
		"arc": story.get("arc", ARC_TEMPLATE),
		"themes": story.get("themes", []),
		"scene_ideas": story.get("scene_ideas", []),
	}


def story_node(state: PipelineState) -> PipelineState:
	state = dict(state)
	_ensure_summary(state)
	prompt = STORY_PROMPT.format(user_prompt=state.get("prompt", ""))
	_add_tool_log(state, f"story_node:{_LLM.model_name}")
	raw = _LLM.generate(prompt)
	outline = _STRUCTURER.structure(raw, StoryOutline)
	story = outline.model_dump()
	if story.get("arc") != ARC_TEMPLATE:
		story["arc"] = ARC_TEMPLATE
	state["story"] = story
	return state


def character_node(state: PipelineState) -> PipelineState:
	state = dict(state)
	_ensure_summary(state)
	story_summary = json.dumps(
		_story_summary_payload(state.get("story", {})),
		ensure_ascii=False,
	)
	prompt = CHARACTER_PROMPT.format(story_summary=story_summary)
	_add_tool_log(state, f"character_node:{_LLM.model_name}")
	raw = _LLM.generate(prompt)
	payload = _STRUCTURER.structure(raw, CharactersPayload)
	state["characters"] = [item.model_dump() for item in payload.characters]
	return state


def script_node(state: PipelineState) -> PipelineState:
	state = dict(state)
	_ensure_summary(state)
	story_summary = json.dumps(
		_story_summary_payload(state.get("story", {})),
		ensure_ascii=False,
	)
	characters = json.dumps(state.get("characters", []), ensure_ascii=False)
	prompt = SCRIPT_PROMPT.format(story_summary=story_summary, characters=characters)
	_add_tool_log(state, f"script_node:{_LLM.model_name}")
	raw = _LLM.generate(prompt)
	payload = _STRUCTURER.structure(raw, ScenesPayload)
	state["scenes"] = [item.model_dump() for item in payload.scenes]
	return state


def _camera_movement(tone: str) -> str:
	mapping = {
		"wonder": "zoom_in",
		"tense": "pan_left",
		"joyful": "pan_right",
		"sad": "static",
		"mysterious": "pan_left",
		"triumphant": "zoom_in",
	}
	return mapping.get(tone, "static")


def _transition_for_tone(tone: str) -> str:
	mapping = {
		"sad": "fade",
		"mysterious": "dissolve",
	}
	return mapping.get(tone, "cut")


def _build_transitions(scenes: List[Dict[str, Any]]) -> List[str]:
	transitions: List[str] = []
	for index in range(len(scenes) - 1):
		tone = scenes[index + 1].get("tone", "")
		transitions.append(_transition_for_tone(tone))
	if not transitions and scenes:
		transitions.append("cut")
	return transitions


def _build_story_output(state: Dict[str, Any]) -> StoryOutput:
	story_raw = state.get("story", {})
	arc = story_raw.get("arc") or ARC_TEMPLATE
	if arc != ARC_TEMPLATE:
		arc = ARC_TEMPLATE
	story = {
		"title": story_raw.get("title", ""),
		"arc": arc,
		"themes": story_raw.get("themes", []),
	}
	scenes = state.get("scenes", [])
	characters = state.get("characters", [])

	voice_configs = [
		VoiceConfig(character=character.get("name", "")).model_dump()
		for character in characters
	]
	phase2_audio_handoff = {
		"voice_configs": voice_configs,
		"music_moods": [scene.get("music_mood") for scene in scenes],
	}

	phase3_video_handoff = {
		"visual_prompts": [scene.get("visual_prompt") for scene in scenes],
		"camera_movements": [
			_camera_movement(scene.get("tone", "")) for scene in scenes
		],
		"transitions": _build_transitions(scenes),
	}

	total_scenes = len(scenes)
	estimated_duration_seconds = sum(
		int(scene.get("duration_seconds", 0)) for scene in scenes
	)

	summary = _ensure_summary(state)
	summary.update(
		{
			"total_scenes": total_scenes,
			"estimated_duration_seconds": estimated_duration_seconds,
			"run_status": "success",
			"errors": state.get("errors", []),
			"tools_log": summary.get("tools_log", []),
		}
	)

	payload = {
		"project_id": state.get("project_id", ""),
		"prompt": state.get("prompt", ""),
		"story": story,
		"scenes": scenes,
		"characters": characters,
		"phase2_audio_handoff": phase2_audio_handoff,
		"phase3_video_handoff": phase3_video_handoff,
		"summary": summary,
	}
	return StoryOutput.model_validate(payload)


def validate_node(state: PipelineState) -> PipelineState:
	state = dict(state)
	_ensure_summary(state)
	state.setdefault("version", 0)
	state["errors"] = []
	try:
		output = _build_story_output(state)
	except Exception as exc:
		state["errors"].append(str(exc))
		state["version"] += 1
		summary = state["summary"]
		summary["errors"] = state["errors"]
		summary["run_status"] = "failed" if state["version"] >= 2 else "retrying"
		return state

	payload = output.model_dump()
	state["story"] = payload["story"]
	state["scenes"] = payload["scenes"]
	state["characters"] = payload["characters"]
	state["phase2_audio_handoff"] = payload["phase2_audio_handoff"]
	state["phase3_video_handoff"] = payload["phase3_video_handoff"]
	state["summary"] = payload["summary"]
	state["errors"] = payload["summary"]["errors"]
	return state


def serialize_node(state: PipelineState) -> PipelineState:
	state = dict(state)
	_ensure_summary(state)
	if "phase2_audio_handoff" not in state or "phase3_video_handoff" not in state:
		output = _build_story_output(state)
		payload = output.model_dump()
		state.update(payload)
	else:
		payload = {
			"project_id": state.get("project_id", ""),
			"prompt": state.get("prompt", ""),
			"story": state.get("story", {}),
			"scenes": state.get("scenes", []),
			"characters": state.get("characters", []),
			"summary": state.get("summary", {}),
		}

	base_dir = Path(__file__).resolve().parents[2]
	output_dir = base_dir / "data" / "outputs"
	output_dir.mkdir(parents=True, exist_ok=True)

	story_path = output_dir / "story_output.json"

	narrative_payload = {
		"project_id": payload.get("project_id", ""),
		"prompt": payload.get("prompt", ""),
		"story": payload.get("story", {}),
		"scenes": payload.get("scenes", []),
		"characters": payload.get("characters", []),
		"summary": payload.get("summary", {}),
	}
	story_path.write_text(
		json.dumps(narrative_payload, indent=2, ensure_ascii=False),
		encoding="utf-8",
	)

	return state


def _route_after_validate(state: PipelineState) -> str:
	summary = state.get("summary", {})
	status = summary.get("run_status")
	if status == "success":
		return "serialize_node"
	if state.get("version", 0) < 2:
		return "story_node"
	return "serialize_node"


def build_story_graph():
	graph = StateGraph(PipelineState)
	graph.add_node("story_node", story_node)
	graph.add_node("character_node", character_node)
	graph.add_node("script_node", script_node)
	graph.add_node("validate_node", validate_node)
	graph.add_node("serialize_node", serialize_node)

	graph.set_entry_point("story_node")
	graph.add_edge("story_node", "character_node")
	graph.add_edge("character_node", "script_node")
	graph.add_edge("script_node", "validate_node")
	graph.add_conditional_edges(
		"validate_node",
		_route_after_validate,
		{
			"story_node": "story_node",
			"serialize_node": "serialize_node",
		},
	)
	graph.add_edge("serialize_node", END)

	return graph.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
	import argparse

	from agents.orchestrator.workflow import run

	parser = argparse.ArgumentParser(description="Run Phase 1 Story Generation.")
	parser.add_argument(
		"--prompt",
		default=None,
		help="Story prompt to seed the pipeline.",
	)
	args = parser.parse_args()

	prompt = args.prompt
	if not prompt:
		prompt = input("Enter story prompt: ").strip()
		if not prompt:
			raise SystemExit("Prompt is required.")

	result = run(prompt)
	output_dir = Path(__file__).resolve().parents[2] / "data" / "outputs"
	print("\n=== Phase 1 Complete ===")
	print(f"Story output   : {output_dir / 'story_output.json'}")
	print(f"Run status     : {result.get('summary', {}).get('run_status', '')}")
