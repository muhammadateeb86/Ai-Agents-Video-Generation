from __future__ import annotations

from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from mcp.tools.video_tools.ffmpeg_tool import FFmpegTool


class CompositorTool:
    """
    Local-first scene renderer and video compositor.

    This is not a text-on-gradient placeholder renderer anymore. It builds
    storyboard-like conversation frames using scene setting, character roles,
    props, and dialogue placement so the exported video follows the narrative.
    """

    def __init__(self, ffmpeg_tool: FFmpegTool | None = None) -> None:
        self.ffmpeg = ffmpeg_tool or FFmpegTool()

    def render_scene_image(
        self,
        scene: dict,
        visual_prompt: str,
        camera_movement: str,
        output_path: str,
        characters: list[dict] | None = None,
        size: tuple[int, int] = (1280, 720),
    ) -> str:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        width, height = size
        characters = characters or []
        scene_characters = self._scene_characters(scene, characters)
        setting = self._infer_setting(scene, visual_prompt)
        shot = self._infer_shot(visual_prompt)
        palette = self._palette(setting, str(scene.get("tone", "")))

        image = Image.new("RGBA", size, (*palette["bg_top"], 255))
        self._draw_background(image, palette, setting)
        self._draw_props(image, palette, setting, scene)
        self._draw_characters(image, scene_characters, palette, setting, shot)
        self._draw_dialogue(image, scene, palette)
        self._draw_caption(image, scene, palette, camera_movement)

        image = image.filter(ImageFilter.GaussianBlur(radius=0.2)).convert("RGB")
        image.save(target, format="PNG")
        return str(target)

    def render_face_card(
        self,
        character: dict,
        output_path: str,
        *,
        size: tuple[int, int] = (1280, 720),
    ) -> str:
        """Render a simple face-forward placeholder for lip-sync fallbacks."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        width, height = size
        palette = self._palette("studio", "")
        image = Image.new("RGBA", size, (*palette["bg_top"], 255))
        self._draw_background(image, palette, "studio")

        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Simple silhouette
        head_r = int(min(width, height) * 0.16)
        head_center = (width // 2, int(height * 0.34))
        draw.ellipse(
            (
                head_center[0] - head_r,
                head_center[1] - head_r,
                head_center[0] + head_r,
                head_center[1] + head_r,
            ),
            fill=(240, 232, 224, 235),
            outline=(40, 40, 50, 120),
            width=4,
        )
        draw.rounded_rectangle(
            (
                width * 0.36,
                height * 0.48,
                width * 0.64,
                height * 0.86,
            ),
            radius=60,
            fill=(220, 210, 200, 235),
            outline=(40, 40, 50, 120),
            width=4,
        )

        name = str(character.get("name", "Speaker")).strip() or "Speaker"
        caption_font = self._font(36)
        draw.text(
            (width * 0.5, height * 0.78),
            name,
            font=caption_font,
            fill=(24, 26, 30, 235),
            anchor="mm",
        )

        image.alpha_composite(overlay)
        image = image.filter(ImageFilter.GaussianBlur(radius=0.2)).convert("RGB")
        image.save(target, format="PNG")
        return str(target)

    def create_scene_clip(
        self,
        image_path: str,
        audio_path: str,
        output_path: str,
        duration_ms: int,
        camera_movement: str,
        transition_in: str | None = None,
        transition_out: str | None = None,
        fps: int = 24,
        resolution: tuple[int, int] = (1280, 720),
    ) -> str:
        duration_sec = max(duration_ms / 1000.0, 1.0)
        width, height = resolution
        total_frames = max(int(duration_sec * fps), fps)
        fade_window = min(0.4, duration_sec / 4)

        vf_parts = [
            f"scale={width}:{height}:force_original_aspect_ratio=increase",
            f"crop={width}:{height}",
            self._motion_filter(camera_movement, width, height, total_frames),
            "format=yuv420p",
        ]
        if transition_in in {"fade", "dissolve"}:
            vf_parts.append(f"fade=t=in:st=0:d={fade_window}")
        if transition_out in {"fade", "dissolve"}:
            vf_parts.append(
                f"fade=t=out:st={max(duration_sec - fade_window, 0):.3f}:d={fade_window}"
            )

        af_parts: list[str] = []
        if transition_in in {"fade", "dissolve"}:
            af_parts.append(f"afade=t=in:st=0:d={fade_window}")
        if transition_out in {"fade", "dissolve"}:
            af_parts.append(
                f"afade=t=out:st={max(duration_sec - fade_window, 0):.3f}:d={fade_window}"
            )

        args = [
            "-y",
            "-loop",
            "1",
            "-i",
            image_path,
            "-i",
            audio_path,
            "-t",
            f"{duration_sec:.3f}",
            "-r",
            str(fps),
            "-vf",
            ",".join(vf_parts),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
        ]
        if af_parts:
            args.extend(["-af", ",".join(af_parts)])
        args.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                output_path,
            ]
        )
        self.ffmpeg.run(args)
        return output_path

    def concatenate_clips(self, clip_paths: list[str], output_path: str) -> str:
        if not clip_paths:
            raise ValueError("No clips provided for concatenation.")
        output_target = Path(output_path)
        if len(clip_paths) == 1:
            output_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(clip_paths[0], output_path)
            return output_path

        output_temp = output_target
        if str(output_target) in clip_paths:
            output_temp = output_target.with_name(
                f"{output_target.stem}.tmp{output_target.suffix}"
            )

        input_args: list[str] = []
        for path in clip_paths:
            input_args.extend(["-i", path])

        concat_filter = f"concat=n={len(clip_paths)}:v=1:a=1"
        self.ffmpeg.run(
            [
                "-y",
                *input_args,
                "-filter_complex",
                concat_filter,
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
                str(output_temp),
            ]
        )
        if output_temp != output_target:
            shutil.move(str(output_temp), output_path)
        return output_path

    def burn_subtitles(self, input_video: str, subtitle_path: str, output_path: str) -> str:
        subtitle_path_escaped = Path(subtitle_path).as_posix().replace(":", r"\:")
        self.ffmpeg.run(
            [
                "-y",
                "-i",
                input_video,
                "-vf",
                f"subtitles='{subtitle_path_escaped}'",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                output_path,
            ]
        )
        return output_path

    @staticmethod
    def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        try:
            return ImageFont.truetype("arial.ttf", size)
        except OSError:
            return ImageFont.load_default()

    @staticmethod
    def _palette(setting: str, tone: str) -> dict[str, tuple[int, int, int]]:
        if setting == "lab":
            return {
                "bg_top": (24, 34, 52),
                "bg_bottom": (16, 18, 24),
                "accent": (120, 220, 255),
                "accent_2": (90, 140, 255),
                "floor": (42, 48, 62),
                "light": (230, 245, 255),
            }
        if setting == "gallery":
            return {
                "bg_top": (66, 52, 42),
                "bg_bottom": (26, 22, 18),
                "accent": (255, 216, 144),
                "accent_2": (236, 120, 72),
                "floor": (56, 46, 38),
                "light": (255, 244, 228),
            }
        return {
            "bg_top": (98, 64, 52),
            "bg_bottom": (36, 24, 22),
            "accent": (250, 174, 82),
            "accent_2": (214, 72, 72),
            "floor": (86, 58, 44),
            "light": (255, 236, 222),
        }

    def _draw_background(self, image: Image.Image, palette: dict[str, tuple[int, int, int]], setting: str) -> None:
        width, height = image.size
        px = image.load()
        for y in range(height):
            blend = y / max(height - 1, 1)
            for x in range(width):
                r = int(palette["bg_top"][0] * (1 - blend) + palette["bg_bottom"][0] * blend)
                g = int(palette["bg_top"][1] * (1 - blend) + palette["bg_bottom"][1] * blend)
                b = int(palette["bg_top"][2] * (1 - blend) + palette["bg_bottom"][2] * blend)
                px[x, y] = (r, g, b, 255)

        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((0, height * 0.72, width, height), fill=(*palette["floor"], 255))

        if setting == "lab":
            for x in range(80, width, 170):
                draw.rounded_rectangle(
                    (x, 70, x + 116, 170),
                    radius=16,
                    fill=(220, 240, 255, 20),
                    outline=(200, 232, 255, 40),
                    width=2,
                )
        elif setting == "studio":
            for idx, color in enumerate([(220, 78, 72), (82, 124, 220), (240, 184, 90), (64, 176, 142)]):
                draw.ellipse(
                    (100 + idx * 220, 80 + idx * 12, 350 + idx * 220, 280 + idx * 12),
                    fill=(*color, 28),
                )
        else:
            for x in range(110, width, 260):
                draw.rounded_rectangle(
                    (x, 120, x + 150, 245),
                    radius=12,
                    fill=(255, 248, 236, 10),
                    outline=(255, 244, 228, 52),
                    width=3,
                )

        light = Image.new("RGBA", image.size, (0, 0, 0, 0))
        ldraw = ImageDraw.Draw(light)
        ldraw.ellipse((width * 0.58, 30, width * 1.02, height * 0.84), fill=(*palette["accent"], 42))
        ldraw.ellipse((width * -0.12, height * 0.42, width * 0.42, height * 1.08), fill=(*palette["light"], 28))
        light = light.filter(ImageFilter.GaussianBlur(radius=60))

        vignette = Image.new("RGBA", image.size, (0, 0, 0, 0))
        vdraw = ImageDraw.Draw(vignette)
        vdraw.rectangle((0, 0, width, height), fill=(0, 0, 0, 52))
        vdraw.ellipse((120, 40, width - 120, height - 40), fill=(0, 0, 0, 0))
        vignette = vignette.filter(ImageFilter.GaussianBlur(radius=34))

        image.alpha_composite(overlay)
        image.alpha_composite(light)
        image.alpha_composite(vignette)

    def _draw_props(
        self,
        image: Image.Image,
        palette: dict[str, tuple[int, int, int]],
        setting: str,
        scene: dict,
    ) -> None:
        width, height = image.size
        desc = f"{scene.get('description', '')} {scene.get('visual_prompt', '')}".lower()
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        if setting == "lab":
            draw.rounded_rectangle(
                (width * 0.12, height * 0.56, width * 0.62, height * 0.71),
                radius=20,
                fill=(28, 36, 50, 230),
                outline=(*palette["accent"], 70),
                width=2,
            )
            for x in range(int(width * 0.18), int(width * 0.57), 40):
                for y in range(int(height * 0.59), int(height * 0.68), 28):
                    draw.rectangle((x, y, x + 22, y + 14), fill=(*palette["accent"], 82))
            if "canvas" in desc or "painting" in desc:
                self._draw_easel(draw, (width * 0.7, height * 0.28), (250, 280), sterile=True)

        elif setting == "studio":
            self._draw_easel(draw, (width * 0.7, height * 0.22), (260, 320), sterile=False)
            for idx, color in enumerate([(220, 76, 74), (238, 196, 92), (72, 136, 214), (54, 178, 138)]):
                draw.ellipse(
                    (width * 0.12 + idx * 58, height * 0.74, width * 0.18 + idx * 58, height * 0.80),
                    fill=(*color, 228),
                )

        else:
            self._draw_easel(draw, (width * 0.63, height * 0.2), (320, 350), sterile=False)
            draw.polygon(
                [(width * 0.46, 20), (width * 0.54, 20), (width * 0.64, height * 0.58), (width * 0.36, height * 0.58)],
                fill=(*palette["light"], 24),
            )

        image.alpha_composite(overlay)

    def _draw_characters(
        self,
        image: Image.Image,
        scene_characters: list[dict],
        palette: dict[str, tuple[int, int, int]],
        setting: str,
        shot: str,
    ) -> None:
        width, height = image.size
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        positions = self._character_positions(len(scene_characters), width, height, shot)
        for position, character in zip(positions, scene_characters):
            archetype = self._character_archetype(character)
            if archetype == "robot":
                self._draw_robot(draw, position, palette, close=shot == "close_up")
            elif archetype == "scientist":
                self._draw_human(draw, position, coat=True, dynamic=False)
            else:
                self._draw_human(draw, position, coat=False, dynamic=setting == "studio")

        image.alpha_composite(overlay)

    def _draw_dialogue(self, image: Image.Image, scene: dict, palette: dict[str, tuple[int, int, int]]) -> None:
        width, height = image.size
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        name_font = self._font(18)
        body_font = self._font(22)

        anchors = self._bubble_positions(len(scene.get("dialogue", [])), width, height)
        for idx, line in enumerate(scene.get("dialogue", [])[:3]):
            x, y, bubble_w = anchors[idx]
            speaker = str(line.get("character", "")).strip()
            text = self._wrap_text(str(line.get("line", "")).strip(), 32)
            bubble_h = 84 + 30 * text.count("\n")
            fill = (252, 250, 244, 236) if idx % 2 == 0 else (234, 246, 255, 232)
            draw.rounded_rectangle(
                (x, y, x + bubble_w, y + bubble_h),
                radius=26,
                fill=fill,
                outline=(*palette["accent"], 126),
                width=3,
            )
            tail_x = x + 44 if idx % 2 == 0 else x + bubble_w - 44
            direction = 1 if idx % 2 == 0 else -1
            draw.polygon(
                [
                    (tail_x, y + bubble_h - 4),
                    (tail_x + 26 * direction, y + bubble_h + 22),
                    (tail_x + 10 * direction, y + bubble_h + 2),
                ],
                fill=fill,
                outline=(*palette["accent"], 126),
            )
            draw.text((x + 18, y + 14), speaker, font=name_font, fill=(48, 56, 68))
            draw.text((x + 18, y + 40), text, font=body_font, fill=(22, 26, 34))

        image.alpha_composite(overlay)

    def _draw_caption(
        self,
        image: Image.Image,
        scene: dict,
        palette: dict[str, tuple[int, int, int]],
        camera_movement: str,
    ) -> None:
        width, height = image.size
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        meta_font = self._font(20)
        caption_font = self._font(28)

        draw.rectangle((0, 0, width, 34), fill=(0, 0, 0, 140))
        draw.rectangle((0, height - 54, width, height), fill=(0, 0, 0, 160))
        draw.text(
            (52, 8),
            f"{str(scene.get('scene_id', 'scene')).upper()}  ·  {str(scene.get('tone', '')).upper()}",
            font=meta_font,
            fill=(236, 238, 242),
        )
        draw.text(
            (width - 230, 8),
            camera_movement.replace("_", " "),
            font=meta_font,
            fill=palette["accent"],
        )
        summary = self._wrap_text(str(scene.get("description", "")).strip(), 48).split("\n")[0]
        draw.text((52, height - 44), summary, font=caption_font, fill=(244, 244, 240))

        image.alpha_composite(overlay)

    @staticmethod
    def _infer_setting(scene: dict, visual_prompt: str) -> str:
        text = f"{scene.get('description', '')} {visual_prompt}".lower()
        if "gallery" in text:
            return "gallery"
        if "studio" in text or "paint" in text or "canvas" in text:
            return "studio"
        return "lab"

    @staticmethod
    def _infer_shot(visual_prompt: str) -> str:
        text = visual_prompt.lower()
        if "close-up" in text or "close up" in text:
            return "close_up"
        if "wide" in text:
            return "wide"
        if "high angle" in text:
            return "high_angle"
        return "medium"

    @staticmethod
    def _scene_characters(scene: dict, all_characters: list[dict]) -> list[dict]:
        by_name = {item.get("name"): item for item in all_characters if item.get("name")}
        used: list[dict] = []
        seen: set[str] = set()
        for line in scene.get("dialogue", []):
            name = line.get("character", "")
            if name and name in by_name and name not in seen:
                used.append(by_name[name])
                seen.add(name)
        return used or [{"name": "Narrator", "visual_description": ""}]

    @staticmethod
    def _character_archetype(character: dict) -> str:
        text = f"{character.get('name', '')} {character.get('visual_description', '')}".lower()
        if "robot" in text or "unit" in text or "optical sensor" in text:
            return "robot"
        if "doctor" in text or "dr." in text or "lab coat" in text:
            return "scientist"
        return "artist"

    @staticmethod
    def _character_positions(count: int, width: int, height: int, shot: str) -> list[tuple[int, int, int]]:
        base_y = int(height * 0.57)
        if count <= 1:
            scale = 270 if shot == "close_up" else 230
            return [(width // 2, base_y, scale)]
        if count == 2:
            return [(int(width * 0.28), base_y, 210), (int(width * 0.72), base_y, 210)]
        return [
            (int(width * 0.18), base_y + 18, 170),
            (int(width * 0.5), base_y - 12, 220),
            (int(width * 0.82), base_y + 18, 170),
        ]

    @staticmethod
    def _bubble_positions(count: int, width: int, height: int) -> list[tuple[int, int, int]]:
        if count <= 1:
            return [(int(width * 0.18), int(height * 0.1), int(width * 0.48))]
        if count == 2:
            return [
                (int(width * 0.06), int(height * 0.1), int(width * 0.38)),
                (int(width * 0.56), int(height * 0.18), int(width * 0.36)),
            ]
        return [
            (int(width * 0.04), int(height * 0.1), int(width * 0.28)),
            (int(width * 0.36), int(height * 0.2), int(width * 0.3)),
            (int(width * 0.67), int(height * 0.1), int(width * 0.26)),
        ]

    def _draw_robot(
        self,
        draw: ImageDraw.ImageDraw,
        position: tuple[int, int, int],
        palette: dict[str, tuple[int, int, int]],
        close: bool,
    ) -> None:
        cx, cy, scale = position
        metallic = (184, 194, 210, 255)
        dark = (50, 56, 68, 255)
        glow = (*palette["accent"], 255)

        draw.rounded_rectangle(
            (cx - scale * 0.62, cy + scale * 0.22, cx + scale * 0.28, cy + scale * 0.44),
            radius=18,
            fill=dark,
        )
        joints = [
            (cx - scale * 0.24, cy + scale * 0.1),
            (cx - scale * 0.04, cy - scale * 0.08),
            (cx + scale * 0.16, cy - scale * 0.18),
        ]
        prev = (cx - scale * 0.44, cy + scale * 0.3)
        for joint in joints:
            draw.line((prev[0], prev[1], joint[0], joint[1]), fill=metallic, width=max(8, scale // 13))
            draw.ellipse((joint[0] - 12, joint[1] - 12, joint[0] + 12, joint[1] + 12), fill=dark, outline=metallic, width=3)
            prev = joint
        sensor_r = scale * (0.2 if close else 0.13)
        draw.ellipse(
            (cx - sensor_r * 0.15, cy - scale * 0.46 - sensor_r, cx - sensor_r * 0.15 + sensor_r * 2, cy - scale * 0.46 + sensor_r),
            fill=(26, 34, 46, 255),
            outline=metallic,
            width=4,
        )
        draw.ellipse(
            (
                cx + sensor_r * 0.42 - sensor_r * 0.45,
                cy - scale * 0.46 - sensor_r * 0.45,
                cx + sensor_r * 0.42 + sensor_r * 0.45,
                cy - scale * 0.46 + sensor_r * 0.45,
            ),
            fill=glow,
        )
        draw.polygon(
            [
                (cx + scale * 0.18, cy - scale * 0.18),
                (cx + scale * 0.36, cy - scale * 0.27),
                (cx + scale * 0.42, cy - scale * 0.12),
                (cx + scale * 0.24, cy - scale * 0.02),
            ],
            fill=metallic,
            outline=dark,
        )

    def _draw_human(
        self,
        draw: ImageDraw.ImageDraw,
        position: tuple[int, int, int],
        coat: bool,
        dynamic: bool,
    ) -> None:
        cx, cy, scale = position
        skin = (224, 184, 150, 255)
        hair = (58, 42, 34, 255)
        clothing = (236, 238, 242, 255) if coat else (208, 96, 80, 255)
        accent = (70, 120, 210, 255) if coat else (236, 186, 86, 255)
        head_r = scale * 0.12

        draw.ellipse((cx - head_r, cy - scale * 0.46, cx + head_r, cy - scale * 0.22), fill=skin)
        draw.pieslice((cx - head_r, cy - scale * 0.50, cx + head_r, cy - scale * 0.18), start=180, end=360, fill=hair)
        draw.polygon(
            [
                (cx - scale * 0.14, cy - scale * 0.18),
                (cx + scale * 0.14, cy - scale * 0.18),
                (cx + scale * 0.2, cy + scale * 0.22),
                (cx - scale * 0.2, cy + scale * 0.22),
            ],
            fill=clothing,
        )
        draw.line((cx, cy - scale * 0.06, cx, cy + scale * 0.17), fill=accent, width=4)

        left_arm_end = (cx - scale * (0.24 if dynamic else 0.16), cy + scale * (0.06 if dynamic else 0.14))
        right_arm_end = (cx + scale * (0.24 if dynamic else 0.16), cy - scale * (0.12 if dynamic else 0.02))
        draw.line((cx - scale * 0.1, cy - scale * 0.04, left_arm_end[0], left_arm_end[1]), fill=skin, width=7)
        draw.line((cx + scale * 0.1, cy - scale * 0.04, right_arm_end[0], right_arm_end[1]), fill=skin, width=7)
        draw.line((cx - scale * 0.05, cy + scale * 0.2, cx - scale * 0.1, cy + scale * 0.42), fill=(48, 48, 56, 255), width=7)
        draw.line((cx + scale * 0.05, cy + scale * 0.2, cx + scale * 0.1, cy + scale * 0.42), fill=(48, 48, 56, 255), width=7)

    def _draw_easel(
        self,
        draw: ImageDraw.ImageDraw,
        top_left: tuple[float, float],
        size: tuple[int, int],
        sterile: bool,
    ) -> None:
        x, y = top_left
        w, h = size
        wood = (226, 204, 178, 255)
        canvas = (248, 244, 236, 255)
        draw.line((x + w * 0.15, y + h, x + w * 0.45, y), fill=wood, width=7)
        draw.line((x + w * 0.85, y + h, x + w * 0.55, y), fill=wood, width=7)
        draw.line((x + w * 0.24, y + h * 0.55, x + w * 0.76, y + h * 0.55), fill=wood, width=6)
        draw.rounded_rectangle((x + w * 0.18, y + h * 0.08, x + w * 0.82, y + h * 0.62), radius=12, fill=canvas)
        if sterile:
            draw.rectangle((x + w * 0.28, y + h * 0.18, x + w * 0.72, y + h * 0.5), fill=(216, 220, 226, 255))
        else:
            colors = [(220, 78, 74, 220), (238, 188, 92, 210), (72, 136, 216, 200), (54, 178, 138, 200)]
            for idx, color in enumerate(colors):
                draw.line(
                    (
                        x + w * (0.24 + idx * 0.08),
                        y + h * (0.22 + idx * 0.03),
                        x + w * (0.75 - idx * 0.04),
                        y + h * (0.36 + idx * 0.08),
                    ),
                    fill=color,
                    width=18,
                )

    @staticmethod
    def _wrap_text(text: str, line_length: int) -> str:
        words = text.split()
        lines: list[str] = []
        current: list[str] = []
        current_len = 0
        for word in words:
            addition = len(word) + (1 if current else 0)
            if current and current_len + addition > line_length:
                lines.append(" ".join(current))
                current = [word]
                current_len = len(word)
            else:
                current.append(word)
                current_len += addition
        if current:
            lines.append(" ".join(current))
        return "\n".join(lines[:4])

    @staticmethod
    def _motion_filter(camera_movement: str, width: int, height: int, frames: int) -> str:
        if camera_movement == "zoom_in":
            return (
                f"zoompan=z='min(zoom+0.0015,1.18)':"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s={width}x{height}:fps=24"
            )
        if camera_movement == "pan_left":
            return (
                f"zoompan=z='1.08':x='max(iw-iw/zoom-(on/{frames})*180,0)':"
                f"y='ih/2-(ih/zoom/2)':d={frames}:s={width}x{height}:fps=24"
            )
        if camera_movement == "pan_right":
            return (
                f"zoompan=z='1.08':x='min((on/{frames})*180,iw-iw/zoom)':"
                f"y='ih/2-(ih/zoom/2)':d={frames}:s={width}x{height}:fps=24"
            )
        return (
            f"zoompan=z='1.02':x='iw/2-(iw/zoom/2)':"
            f"y='ih/2-(ih/zoom/2)':d={frames}:s={width}x{height}:fps=24"
        )
