from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ARC_TEMPLATE = "intro \u2192 conflict \u2192 climax \u2192 resolution"

ToneLiteral = Literal["wonder", "tense", "joyful", "sad", "mysterious", "triumphant"]
MusicMoodLiteral = Literal["ethereal", "tense", "upbeat", "melancholic", "dramatic"]
RoleLiteral = Literal["protagonist", "antagonist", "supporting", "narrator"]
CameraMoveLiteral = Literal["zoom_in", "pan_left", "pan_right", "static"]
TransitionLiteral = Literal["fade", "cut", "dissolve"]


class DialogueLine(BaseModel):
	model_config = ConfigDict(extra="forbid")

	character: str
	line: str

	@field_validator("character", "line")
	@classmethod
	def _non_empty(cls, value: str) -> str:
		if not value or not value.strip():
			raise ValueError("Value must be non-empty")
		return value.strip()


class Scene(BaseModel):
	model_config = ConfigDict(extra="forbid")

	scene_id: str
	description: str
	dialogue: List[DialogueLine]
	visual_prompt: str
	tone: ToneLiteral
	duration_seconds: int = Field(ge=1, le=60)
	music_mood: MusicMoodLiteral

	@field_validator("scene_id")
	@classmethod
	def _scene_id_format(cls, value: str) -> str:
		if value not in {"s1", "s2", "s3", "s4", "s5"}:
			raise ValueError("scene_id must be s1-s5")
		return value

	@field_validator("dialogue")
	@classmethod
	def _has_dialogue(cls, value: List[DialogueLine]) -> List[DialogueLine]:
		if not value:
			raise ValueError("dialogue must include at least one line")
		return value

	@field_validator("description", "visual_prompt")
	@classmethod
	def _non_empty_text(cls, value: str) -> str:
		if not value or not value.strip():
			raise ValueError("Text must be non-empty")
		return value.strip()


class Character(BaseModel):
	model_config = ConfigDict(extra="forbid")

	name: str
	role: RoleLiteral
	voice_personality: str
	visual_description: str

	@field_validator("name", "voice_personality", "visual_description")
	@classmethod
	def _non_empty_text(cls, value: str) -> str:
		if not value or not value.strip():
			raise ValueError("Text must be non-empty")
		return value.strip()


class VoiceConfig(BaseModel):
	model_config = ConfigDict(extra="forbid")

	character: str
	tts_model: str = "eleven_monolingual_v1"
	stability: float = Field(default=0.5, ge=0.0, le=1.0)
	similarity_boost: float = Field(default=0.75, ge=0.0, le=1.0)


class Phase2Handoff(BaseModel):
	model_config = ConfigDict(extra="forbid")

	voice_configs: List[VoiceConfig]
	music_moods: List[MusicMoodLiteral]


class Phase3Handoff(BaseModel):
	model_config = ConfigDict(extra="forbid")

	visual_prompts: List[str]
	camera_movements: List[CameraMoveLiteral]
	transitions: List[TransitionLiteral]


class Story(BaseModel):
	model_config = ConfigDict(extra="forbid")

	title: str
	arc: str
	themes: List[str]

	@field_validator("title")
	@classmethod
	def _non_empty_text(cls, value: str) -> str:
		if not value or not value.strip():
			raise ValueError("Text must be non-empty")
		return value.strip()

	@field_validator("arc")
	@classmethod
	def _arc_format(cls, value: str) -> str:
		if not value or not value.strip():
			raise ValueError("Text must be non-empty")
		if value.strip() != ARC_TEMPLATE:
			raise ValueError("arc must match the required template")
		return value.strip()

	@field_validator("themes")
	@classmethod
	def _themes_non_empty(cls, value: List[str]) -> List[str]:
		if not value:
			raise ValueError("themes must be non-empty")
		return [item.strip() for item in value if item.strip()]


class Summary(BaseModel):
	model_config = ConfigDict(extra="forbid")

	total_scenes: int
	estimated_duration_seconds: int
	run_status: str
	errors: List[str]
	tools_log: List[str]


class StoryOutput(BaseModel):
	model_config = ConfigDict(extra="forbid")

	project_id: str
	prompt: str
	story: Story
	scenes: List[Scene]
	characters: List[Character]
	phase2_audio_handoff: Phase2Handoff
	phase3_video_handoff: Phase3Handoff
	summary: Summary

	@model_validator(mode="after")
	def _validate_scene_counts(self) -> "StoryOutput":
		if len(self.scenes) not in {4, 5}:
			raise ValueError("scenes must have 4 or 5 entries")
		scene_ids = [scene.scene_id for scene in self.scenes]
		expected_ids = [f"s{i}" for i in range(1, len(self.scenes) + 1)]
		if scene_ids != expected_ids:
			raise ValueError("scene_id values must be sequential s1..sN")
		if len(self.phase2_audio_handoff.music_moods) != len(self.scenes):
			raise ValueError("music_moods length must match scenes length")
		if len(self.phase3_video_handoff.visual_prompts) != len(self.scenes):
			raise ValueError("visual_prompts length must match scenes length")
		if len(self.phase3_video_handoff.camera_movements) != len(self.scenes):
			raise ValueError("camera_movements length must match scenes length")
		transitions_len = len(self.phase3_video_handoff.transitions)
		if transitions_len not in {len(self.scenes) - 1, len(self.scenes)}:
			raise ValueError("transitions length must match scenes or scenes-1")
		return self


class StoryOutline(BaseModel):
	model_config = ConfigDict(extra="forbid")

	title: str
	arc: str
	themes: List[str]
	scene_ideas: List[str]

	@field_validator("scene_ideas")
	@classmethod
	def _scene_ideas_count(cls, value: List[str]) -> List[str]:
		if len(value) not in {4, 5}:
			raise ValueError("scene_ideas must be 4 or 5 entries")
		return value


class CharactersPayload(BaseModel):
	model_config = ConfigDict(extra="forbid")

	characters: List[Character]


class ScenesPayload(BaseModel):
	model_config = ConfigDict(extra="forbid")

	scenes: List[Scene]


STORY_PROMPT = """
You are a story planner for a cinematic short film.
Return only valid JSON with this exact schema:
{{
	"title": "<story title>",
	"arc": "intro \u2192 conflict \u2192 climax \u2192 resolution",
	"themes": ["theme1", "theme2"],
	"scene_ideas": ["scene 1", "scene 2", "scene 3", "scene 4" ]
}}
Rules:
- Use 4-5 scene_ideas, short and concrete.
- Keep the arc string exactly as shown.

User prompt: {user_prompt}
""".strip()


CHARACTER_PROMPT = """
You are a character designer for a cinematic short film.
Return only valid JSON with this exact schema:
{{
  "characters": [
	{{
	  "name": "<character name>",
	  "role": "<protagonist|antagonist|supporting|narrator>",
	  "voice_personality": "<voice style>",
	  "visual_description": "<visual description>"
	}}
  ]
}}
Rules:
- 2-4 characters.
- Each character must be distinct.

Story summary: {story_summary}
""".strip()


SCRIPT_PROMPT = """
You are a screenplay generator. Return only valid JSON with this exact schema:
{{
  "scenes": [
	{{
	  "scene_id": "s1",
	  "description": "<what happens>",
	  "dialogue": [
		{{ "character": "<name>", "line": "<spoken line>" }}
	  ],
	  "visual_prompt": "<cinematic DALL-E 3 prompt>",
	  "tone": "<wonder|tense|joyful|sad|mysterious|triumphant>",
	  "duration_seconds": 8,
	  "music_mood": "<ethereal|tense|upbeat|melancholic|dramatic>"
	}}
  ]
}}
Rules:
- 4-5 scenes, scene_id must be s1..sN in order.
- dialogue must include at least 1 line per scene.
- visual_prompt must be cinematic, self-contained, and detailed for DALL-E 3.
- duration_seconds must be 6-12.

Story summary: {story_summary}
Characters: {characters}
""".strip()
