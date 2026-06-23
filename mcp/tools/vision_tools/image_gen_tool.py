from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


class Automatic1111ImageTool:
    """
    Generate scene images through a local Automatic1111 WebUI instance.

    Expected API:
    POST {base_url}/sdapi/v1/txt2img
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("AUTOMATIC1111_BASE_URL") or "http://127.0.0.1:7860").rstrip("/")
        self.timeout = timeout or int(os.getenv("AUTOMATIC1111_TIMEOUT_SECONDS", "180"))
        self.sampler_name = os.getenv("AUTOMATIC1111_SAMPLER", "DPM++ 2M Karras")
        self.steps = int(os.getenv("AUTOMATIC1111_STEPS", "28"))
        self.cfg_scale = float(os.getenv("AUTOMATIC1111_CFG_SCALE", "7.5"))
        self.width = int(os.getenv("AUTOMATIC1111_WIDTH", "1280"))
        self.height = int(os.getenv("AUTOMATIC1111_HEIGHT", "720"))
        self.negative_prompt = os.getenv(
            "AUTOMATIC1111_NEGATIVE_PROMPT",
            "lowres, blurry, bad anatomy, extra limbs, duplicate, duplicated person, clone, twins, "
            "multiple copies of same character, extra person, crowd, watermark, text, logo, "
            "deformed, cropped face, flat lighting",
        )
        self.override_settings = self._load_override_settings()

    def generate_scene_image(
        self,
        *,
        scene: dict,
        visual_prompt: str,
        characters: list[dict],
        output_path: str,
        negative_prompt: str | None = None,
    ) -> str:
        prompt = self._build_prompt(scene=scene, visual_prompt=visual_prompt, characters=characters)
        resolved_negative = negative_prompt if negative_prompt is not None else self.negative_prompt
        payload = {
            "prompt": prompt,
            "negative_prompt": resolved_negative,
            "sampler_name": self.sampler_name,
            "steps": self.steps,
            "cfg_scale": self.cfg_scale,
            "width": self.width,
            "height": self.height,
            "restore_faces": False,
            "send_images": True,
            "save_images": False,
            "override_settings_restore_afterwards": True,
        }
        if self.override_settings:
            payload["override_settings"] = self.override_settings

        logger.info("Requesting Stable Diffusion scene image from Automatic1111 for %s", scene.get("scene_id", "scene"))
        response = requests.post(
            f"{self.base_url}/sdapi/v1/txt2img",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        images = data.get("images", [])
        if not images:
            raise RuntimeError("Automatic1111 returned no images.")

        raw = images[0]
        image_bytes = base64.b64decode(raw.split(",", 1)[-1])
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(image_bytes)
        return str(target)

    def is_available(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/sdapi/v1/sd-models", timeout=10)
            return response.ok
        except Exception:
            return False

    @staticmethod
    def _load_override_settings() -> dict[str, str]:
        raw = os.getenv("AUTOMATIC1111_OVERRIDE_SETTINGS", "").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid AUTOMATIC1111_OVERRIDE_SETTINGS JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("AUTOMATIC1111_OVERRIDE_SETTINGS must decode to a JSON object.")
        return {str(k): str(v) for k, v in parsed.items()}

    @staticmethod
    def _build_prompt(scene: dict, visual_prompt: str, characters: list[dict]) -> str:
        names_in_scene: list[str] = []
        seen_names: set[str] = set()
        for line in scene.get("dialogue", []):
            name = str(line.get("character", "")).strip()
            if name and name not in seen_names:
                names_in_scene.append(name)
                seen_names.add(name)
        character_map = {c.get("name"): c for c in characters if c.get("name")}
        visual_bits: list[str] = []
        for name in names_in_scene:
            character = character_map.get(name)
            if character:
                desc = str(character.get("visual_description", "")).strip()
                if desc:
                    visual_bits.append(f"{name}: {desc}")

        shot = str(visual_prompt).strip()
        description = str(scene.get("description", "")).strip()
        tone = str(scene.get("tone", "")).strip()
        visible_count = len(visual_bits)
        if visible_count == 1:
            cast_instruction = "Exactly one visible person/character, no second person, no duplicate subject"
        elif visible_count > 1:
            cast_instruction = f"Exactly {visible_count} visible people/characters, no duplicate copies"
        else:
            cast_instruction = ""

        prompt_parts = [
            shot,
            f"Scene action: {description}" if description else "",
            f"Characters on screen: {'; '.join(visual_bits)}" if visual_bits else "",
            cast_instruction,
            f"Emotional tone: {tone}" if tone else "",
            "cinematic lighting, coherent anatomy, detailed environment, story-consistent composition, high quality film still",
        ]
        return ", ".join(part for part in prompt_parts if part)
