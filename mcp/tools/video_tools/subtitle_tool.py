from __future__ import annotations

from pathlib import Path


def _format_timestamp(ms: int) -> str:
    total_ms = max(ms, 0)
    hours = total_ms // 3_600_000
    total_ms %= 3_600_000
    minutes = total_ms // 60_000
    total_ms %= 60_000
    seconds = total_ms // 1000
    millis = total_ms % 1000
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


class SubtitleTool:
    """
    Build simple SRT subtitles from scenes + timing manifest.
    Line timings are distributed proportionally within each scene because
    Phase 2 currently exports scene-level, not line-level, timings.
    """

    def build_srt(
        self,
        scenes: list[dict],
        timing_manifest: list[dict],
        out_path: str,
    ) -> str:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        manifest_by_scene = {
            item.get("scene_id"): item for item in timing_manifest if item.get("scene_id")
        }
        entries: list[str] = []
        index = 1

        for scene in scenes:
            scene_id = scene.get("scene_id")
            dialogue = scene.get("dialogue", [])
            if not dialogue:
                continue

            timing = manifest_by_scene.get(scene_id, {})
            start_ms = int(timing.get("start_ms", 0))
            end_ms = int(
                timing.get(
                    "end_ms",
                    start_ms + int(scene.get("duration_seconds", 1) * 1000),
                )
            )
            scene_duration = max(end_ms - start_ms, 1000)
            slice_ms = max(scene_duration // len(dialogue), 800)

            for line_idx, line in enumerate(dialogue):
                seg_start = start_ms + line_idx * slice_ms
                seg_end = (
                    end_ms
                    if line_idx == len(dialogue) - 1
                    else min(end_ms, seg_start + slice_ms)
                )
                character = str(line.get("character", "")).strip()
                spoken = str(line.get("line", "")).strip()
                if not spoken:
                    continue

                text = f"{character}: {spoken}" if character else spoken
                entries.append(str(index))
                entries.append(
                    f"{_format_timestamp(seg_start)} --> {_format_timestamp(seg_end)}"
                )
                entries.append(text)
                entries.append("")
                index += 1

        target.write_text("\n".join(entries).strip() + "\n", encoding="utf-8")
        return str(target)
