from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from agents.edit_agent.planner import EditIntent, EditResult
from mcp.tools.audio_tools.audio_merger import AudioMerger
from mcp.tools.audio_tools.bgm_tool import BGMTool
from mcp.tools.audio_tools.tts_tool import TTSTool
from mcp.tools.video_tools.compositor_tool import CompositorTool
from mcp.tools.video_tools.ffmpeg_tool import FFmpegTool
from mcp.tools.video_tools.subtitle_tool import SubtitleTool
from state_manager.state_manager import StateManager
from state_manager.storage import PROJECT_ROOT, project_path, read_json, write_json


OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"
TEMP_VIDEO_DIR = PROJECT_ROOT / "data" / "temp" / "video"


class EditExecutor:
    def __init__(self) -> None:
        self.state_manager = StateManager()
        self.ffmpeg = FFmpegTool()
        self.compositor = CompositorTool(self.ffmpeg)
        self.subtitles = SubtitleTool()
        self.bgm = BGMTool()
        self.merger = AudioMerger()
        self.tts = TTSTool()

    def execute(self, intent: EditIntent) -> EditResult:
        if intent.intent == "history":
            return EditResult(
                status="success",
                intent=intent,
                message="Loaded version history.",
                changed_files=[],
            )
        if intent.intent == "undo":
            version = intent.parameters.get("version")
            restored = self.state_manager.revert(version)
            return EditResult(
                status="success",
                intent=intent,
                version=restored["version"],
                message=restored["message"],
                changed_files=restored["restored_files"],
            )
        if intent.intent == "unknown":
            return EditResult(status="failed", intent=intent, message="Could not classify edit request.")

        snapshot = self.state_manager.snapshot(
            f"before:{intent.intent}",
            intent=intent.model_dump(),
        )

        try:
            changed = self._dispatch(intent)
            return EditResult(
                status="success",
                intent=intent,
                version=snapshot["version"],
                message=f"Applied edit '{intent.intent}'. Snapshot v{snapshot['version']} can restore the previous state.",
                changed_files=changed,
            )
        except Exception as exc:
            return EditResult(
                status="failed",
                intent=intent,
                version=snapshot["version"],
                message=f"Edit failed after snapshot v{snapshot['version']}: {exc}",
                errors=[str(exc)],
            )

    def _dispatch(self, intent: EditIntent) -> list[str]:
        if intent.intent == "apply_visual_filter":
            changed = self._apply_visual_filter(intent)
            return [*changed, *self._recompose_video(include_subtitles=True)]
        if intent.intent == "change_character_design":
            changed = self._change_character_design(intent)
            return [*changed, *self._recompose_video(include_subtitles=True)]
        if intent.intent == "remove_subtitles":
            return self._remove_subtitles()
        if intent.intent == "speed_up_scene":
            return [*self._speed_up_scene(intent), *self._recompose_video(include_subtitles=True)]
        if intent.intent == "add_background_music":
            changed = self._add_background_music(intent)
            return [*changed, *self._recompose_video(include_subtitles=True)]
        if intent.intent == "change_voice_tone":
            changed = self._change_voice_tone(intent)
            return [*changed, *self._recompose_video(include_subtitles=True)]
        if intent.intent == "regenerate_script":
            return self._regenerate_script(intent)
        raise RuntimeError(f"Unsupported intent: {intent.intent}")

    def _story(self) -> dict[str, Any]:
        return read_json(OUTPUT_DIR / "story_output.json", {})

    def _audio(self) -> dict[str, Any]:
        return read_json(OUTPUT_DIR / "phase2_output.json", {})

    def _phase3(self) -> dict[str, Any]:
        return read_json(OUTPUT_DIR / "phase3_output.json", {})

    def _target_scene_ids(self, intent: EditIntent) -> list[str]:
        story = self._story()
        scene_ids = [scene.get("scene_id") for scene in story.get("scenes", []) if scene.get("scene_id")]
        if intent.scope.startswith("s"):
            return [intent.scope] if intent.scope in scene_ids else []
        return scene_ids

    def _scene_assets_by_id(self) -> dict[str, dict[str, Any]]:
        return {
            asset.get("scene_id"): asset
            for asset in self._phase3().get("scene_assets", [])
            if asset.get("scene_id")
        }

    def _apply_visual_filter(self, intent: EditIntent) -> list[str]:
        filter_name = self._normalize_filter_name(str(intent.parameters.get("filter", "darker")))
        assets = self._scene_assets_by_id()
        changed: list[str] = []
        for scene_id in self._target_scene_ids(intent):
            image_file = assets.get(scene_id, {}).get("image_file")
            if not image_file:
                continue
            image_path = project_path(image_file)
            if not image_path.exists():
                continue
            self._filter_image(image_path, filter_name)
            changed.append(str(image_path))
            clip_file = assets.get(scene_id, {}).get("clip_file")
            if clip_file:
                changed.append(self._rebuild_scene_clip(scene_id, image_path, project_path(clip_file)))
        return changed

    def _change_character_design(self, intent: EditIntent) -> list[str]:
        story = self._story()
        character_name = str(intent.parameters.get("character", "")).strip()
        style = str(intent.parameters.get("style", "")).strip()
        changed = False
        for character in story.get("characters", []):
            if character_name and character.get("name") != character_name:
                continue
            if character_name or not changed:
                current = str(character.get("visual_description", "")).strip()
                character["visual_description"] = f"{current}; revised design: {style}".strip("; ")
                changed = True
        if not changed:
            raise RuntimeError("No matching character found for design edit.")
        write_json(OUTPUT_DIR / "story_output.json", story)
        return [str(OUTPUT_DIR / "story_output.json"), *self._apply_visual_filter(
            EditIntent(
                raw_query=intent.raw_query,
                intent="apply_visual_filter",
                target="video_frame",
                scope=intent.scope,
                parameters={"filter": "contrast"},
            )
        )]

    def _remove_subtitles(self) -> list[str]:
        draft = OUTPUT_DIR / "final_output_draft.mp4"
        final = OUTPUT_DIR / "final_output.mp4"
        if draft.exists():
            shutil.copy2(draft, final)
        else:
            self._recompose_video(include_subtitles=False)
        phase3 = self._phase3()
        phase3["subtitle_file"] = ""
        write_json(OUTPUT_DIR / "phase3_output.json", phase3)
        return [str(final), str(OUTPUT_DIR / "phase3_output.json")]

    def _speed_up_scene(self, intent: EditIntent) -> list[str]:
        factor = max(float(intent.parameters.get("factor", 1.25)), 1.01)
        assets = self._scene_assets_by_id()
        changed: list[str] = []
        for scene_id in self._target_scene_ids(intent):
            clip_file = assets.get(scene_id, {}).get("clip_file")
            if not clip_file:
                continue
            clip_path = project_path(clip_file)
            temp_path = clip_path.with_name(f"{clip_path.stem}_speedtmp{clip_path.suffix}")
            atempo = min(factor, 2.0)
            self.ffmpeg.run(
                [
                    "-y",
                    "-i",
                    str(clip_path),
                    "-filter_complex",
                    f"[0:v]setpts=PTS/{factor}[v];[0:a]atempo={atempo}[a]",
                    "-map",
                    "[v]",
                    "-map",
                    "[a]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(temp_path),
                ]
            )
            shutil.move(str(temp_path), clip_path)
            changed.append(str(clip_path))
        return changed

    def _add_background_music(self, intent: EditIntent) -> list[str]:
        story = self._story()
        audio = self._audio()
        timing_by_scene = {item.get("scene_id"): item for item in audio.get("timing_manifest", [])}
        changed: list[str] = []
        mood = str(intent.parameters.get("mood", "dramatic"))
        for scene in story.get("scenes", []):
            scene_id = scene.get("scene_id")
            if scene_id not in self._target_scene_ids(intent):
                continue
            timing = timing_by_scene.get(scene_id, {})
            duration_ms = int(timing.get("duration_ms", scene.get("duration_seconds", 8) * 1000))
            scene["music_mood"] = mood
            bgm_path = self.bgm.get_bgm(mood, duration_ms, scene_id, scene=scene)
            dialogue = timing.get("dialogue_audio_file", f"data/temp/{scene_id}_dialogue.mp3")
            merged = timing.get("merged_audio_file", f"data/temp/{scene_id}_merged.mp3")
            self.merger.merge(dialogue, bgm_path, merged)
            timing["bgm_audio_file"] = bgm_path
            timing["merged_audio_file"] = merged
            changed.extend([bgm_path, merged])
            asset = self._scene_assets_by_id().get(scene_id, {})
            if asset.get("image_file") and asset.get("clip_file"):
                changed.append(self._rebuild_scene_clip(scene_id, project_path(asset["image_file"]), project_path(asset["clip_file"])))
        write_json(OUTPUT_DIR / "story_output.json", story)
        write_json(OUTPUT_DIR / "phase2_output.json", audio)
        return [str(project_path(path)) for path in changed]

    def _change_voice_tone(self, intent: EditIntent) -> list[str]:
        story = self._story()
        audio = self._audio()
        character_name = str(intent.parameters.get("character", "")).strip()
        tone = str(intent.parameters.get("tone", "calm"))
        touched = False
        for character in story.get("characters", []):
            if character_name and character.get("name") != character_name:
                continue
            character["voice_personality"] = tone
            touched = True
            if character_name:
                break
        if not touched:
            raise RuntimeError("No matching character found for voice edit.")

        voice_configs = [
            {
                "character": character.get("name", ""),
                "tts_model": "eleven_monolingual_v1",
                "stability": 0.25 if tone == "energetic" else 0.75 if tone == "calm" else 0.45,
                "similarity_boost": 0.82,
                "voice_personality": character.get("voice_personality", ""),
                "role": character.get("role", ""),
                "gender": self._infer_character_gender(character),
            }
            for character in story.get("characters", [])
            if character.get("name")
        ]

        timing_by_scene = {item.get("scene_id"): item for item in audio.get("timing_manifest", [])}
        changed: list[str] = [str(OUTPUT_DIR / "story_output.json")]
        for scene in story.get("scenes", []):
            scene_id = scene.get("scene_id")
            if scene_id not in self._target_scene_ids(intent):
                continue
            if character_name and not any(line.get("character") == character_name for line in scene.get("dialogue", [])):
                continue
            dialogue_path = self.tts.synthesize_scene(scene_id, scene.get("dialogue", []), voice_configs)
            timing = timing_by_scene.get(scene_id, {})
            bgm_path = timing.get("bgm_audio_file", f"data/temp/{scene_id}_bgm.mp3")
            merged_path = timing.get("merged_audio_file", f"data/temp/{scene_id}_merged.mp3")
            self.merger.merge(dialogue_path, bgm_path, merged_path)
            timing["dialogue_audio_file"] = dialogue_path
            timing["merged_audio_file"] = merged_path
            changed.extend([dialogue_path, merged_path])
            asset = self._scene_assets_by_id().get(scene_id, {})
            if asset.get("image_file") and asset.get("clip_file"):
                changed.append(self._rebuild_scene_clip(scene_id, project_path(asset["image_file"]), project_path(asset["clip_file"])))

        merged_paths = [
            item.get("merged_audio_file", "")
            for item in audio.get("timing_manifest", [])
            if item.get("merged_audio_file")
        ]
        if merged_paths:
            full_audio = audio.get("full_audio_track", "data/outputs/full_audio.mp3")
            self.merger.concatenate_all(merged_paths, full_audio)
            changed.append(str(project_path(full_audio)))

        write_json(OUTPUT_DIR / "story_output.json", story)
        write_json(OUTPUT_DIR / "phase2_output.json", audio)
        changed.append(str(OUTPUT_DIR / "phase2_output.json"))
        return [str(project_path(path)) for path in changed]

    @staticmethod
    def _infer_character_gender(character: dict) -> str:
        text = " ".join(
            str(character.get(key, ""))
            for key in ("name", "role", "voice_personality", "visual_description")
        ).lower()
        female_terms = {"female", "woman", "girl", "mother", "sister", "daughter", "amira", "aisha", "fatima", "zainab", "sara", "maryam"}
        male_terms = {"male", "man", "boy", "father", "brother", "son", "teacher", "mr.", "owais", "idrees", "ali", "ahmed", "muhammad", "ateeb"}
        if any(term in text for term in female_terms):
            return "female"
        if any(term in text for term in male_terms):
            return "male"
        return "unknown"

    def _regenerate_script(self, intent: EditIntent) -> list[str]:
        from agents.orchestrator.workflow import run as run_story

        prompt = str(intent.parameters.get("prompt") or self._story().get("prompt", "")).strip()
        if not prompt:
            raise RuntimeError("No prompt available for script regeneration.")
        run_story(prompt)
        return [str(OUTPUT_DIR / "story_output.json")]

    def _filter_image(self, image_path: Path, filter_name: str) -> None:
        filter_name = self._normalize_filter_name(filter_name)
        with Image.open(image_path) as image:
            img = image.convert("RGB")
            if filter_name == "darker":
                img = ImageEnhance.Brightness(img).enhance(0.62)
            elif filter_name == "brighter":
                img = ImageEnhance.Brightness(img).enhance(1.35)
            elif filter_name == "grayscale":
                img = ImageOps.grayscale(img).convert("RGB")
            elif filter_name == "sepia":
                gray = ImageOps.grayscale(img)
                img = ImageOps.colorize(gray, "#2f1b0c", "#f2d2a2")
            elif filter_name == "blur":
                img = img.filter(ImageFilter.GaussianBlur(radius=2.2))
            elif filter_name == "sharpen":
                img = img.filter(ImageFilter.SHARPEN)
            elif filter_name == "contrast":
                img = ImageEnhance.Contrast(img).enhance(1.35)
            else:
                raise RuntimeError(f"Unsupported visual filter: {filter_name}")
            img.save(image_path)

    @staticmethod
    def _normalize_filter_name(filter_name: str) -> str:
        value = filter_name.strip().lower().replace("-", " ").replace("_", " ")
        aliases = {
            "darker": {"dark", "darker", "dim", "night", "low light"},
            "brighter": {"bright", "brighter", "brighten", "lighter", "light", "light mode", "more light"},
            "grayscale": {"black and white", "black white", "bw", "b w", "grayscale", "grey", "gray", "monochrome"},
            "sepia": {"sepia", "vintage", "old film", "warm vintage"},
            "blur": {"blur", "blurry", "soft", "softer", "soft focus"},
            "sharpen": {"sharp", "sharper", "sharpen", "clear", "clearer", "crisp", "crisper"},
            "contrast": {"contrast", "dramatic", "intense", "more dramatic"},
        }
        for canonical, names in aliases.items():
            if value == canonical or value in names:
                return canonical
        return value

    def _rebuild_scene_clip(self, scene_id: str, image_path: Path, clip_path: Path) -> str:
        story = self._story()
        audio = self._audio()
        scene = next((item for item in story.get("scenes", []) if item.get("scene_id") == scene_id), {})
        timing = next((item for item in audio.get("timing_manifest", []) if item.get("scene_id") == scene_id), {})
        if not scene or not timing:
            raise RuntimeError(f"Missing scene or timing metadata for {scene_id}.")
        duration_ms = int(timing.get("duration_ms", scene.get("duration_seconds", 8) * 1000))
        audio_path = timing.get("merged_audio_file", "")
        self.compositor.create_scene_clip(
            str(image_path),
            str(project_path(audio_path)),
            str(clip_path),
            duration_ms,
            "static",
        )
        return str(clip_path)

    def _recompose_video(self, *, include_subtitles: bool) -> list[str]:
        phase3 = self._phase3()
        clips = [
            str(project_path(asset.get("clip_file", "")))
            for asset in phase3.get("scene_assets", [])
            if asset.get("clip_file") and project_path(asset.get("clip_file", "")).exists()
        ]
        if not clips:
            return []
        draft = OUTPUT_DIR / "final_output_draft.mp4"
        final = OUTPUT_DIR / "final_output.mp4"
        self.compositor.concatenate_clips(clips, str(draft))
        changed = [str(draft)]

        if include_subtitles:
            subtitle_path = OUTPUT_DIR / "subtitles.srt"
            self.subtitles.build_srt(self._story().get("scenes", []), self._audio().get("timing_manifest", []), str(subtitle_path))
            try:
                self.compositor.burn_subtitles(str(draft), str(subtitle_path), str(final))
                phase3["subtitle_file"] = str(subtitle_path)
            except Exception:
                shutil.copy2(draft, final)
        else:
            shutil.copy2(draft, final)
            phase3["subtitle_file"] = ""

        phase3["final_video"] = str(final)
        write_json(OUTPUT_DIR / "phase3_output.json", phase3)
        changed.extend([str(final), str(OUTPUT_DIR / "phase3_output.json")])
        return changed
