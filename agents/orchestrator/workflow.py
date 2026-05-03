from __future__ import annotations

import uuid

from agents.orchestrator.graph import compiled_graph


def run(prompt: str) -> dict:
	project_id = str(uuid.uuid4())
	initial_state = {
		"project_id": project_id,
		"prompt": prompt,
		"story": {},
		"scenes": [],
		"characters": [],
		"phase2_audio_handoff": {},
		"phase3_video_handoff": {},
		"summary": {
			"total_scenes": 0,
			"estimated_duration_seconds": 0,
			"run_status": "running",
			"errors": [],
			"tools_log": [],
		},
		"errors": [],
		"version": 0,
	}

	result = compiled_graph.invoke(
		initial_state,
		config={"configurable": {"thread_id": project_id}},
	)

	scenes = result.get("scenes", [])
	characters = result.get("characters", [])
	duration = result.get("summary", {}).get("estimated_duration_seconds", 0)
	print(
		f"Scenes generated: {len(scenes)} | "
		f"Characters: {len(characters)} | "
		f"Estimated duration: {duration}s"
	)
	return result
