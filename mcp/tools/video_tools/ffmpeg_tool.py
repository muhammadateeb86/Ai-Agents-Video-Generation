from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)


def _hydrate_windows_path() -> None:
    """Merge registry PATH values into this process on Windows runners."""
    if os.name != "nt":
        return

    try:
        import winreg

        current = os.environ.get("PATH", "")
        parts = [item for item in current.split(os.pathsep) if item]
        seen = {item.lower() for item in parts}
        merged = list(parts)

        registry_values: list[str] = []
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            try:
                registry_values.append(winreg.QueryValueEx(key, "Path")[0])
            except FileNotFoundError:
                pass

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ) as key:
            try:
                registry_values.append(winreg.QueryValueEx(key, "Path")[0])
            except FileNotFoundError:
                pass

        for raw in registry_values:
            expanded = os.path.expandvars(raw)
            for item in expanded.split(os.pathsep):
                cleaned = item.strip()
                if not cleaned or cleaned.lower() in seen:
                    continue
                merged.append(cleaned)
                seen.add(cleaned.lower())

        os.environ["PATH"] = os.pathsep.join(merged)
    except Exception as exc:  # pragma: no cover - best effort only
        logger.debug("Could not hydrate PATH from registry: %s", exc)


class FFmpegTool:
    """Thin wrapper around ffmpeg/ffprobe with project-friendly helpers."""

    def __init__(self) -> None:
        _hydrate_windows_path()
        self.ffmpeg_path = shutil.which("ffmpeg") or ""
        self.ffprobe_path = shutil.which("ffprobe") or ""

    def is_available(self) -> bool:
        return bool(self.ffmpeg_path)

    def require(self) -> None:
        if not self.ffmpeg_path:
            raise RuntimeError(
                "ffmpeg is not available on PATH. Install ffmpeg and ensure the "
                "current shell can run 'ffmpeg -version'."
            )

    def run(
        self,
        args: Sequence[str],
        *,
        check: bool = True,
        capture_output: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        self.require()
        cmd = [self.ffmpeg_path, *args]
        logger.debug("Running ffmpeg command: %s", cmd)
        return subprocess.run(
            cmd,
            check=check,
            capture_output=capture_output,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def probe_duration_ms(self, path: str | Path) -> int:
        if not self.ffprobe_path:
            raise RuntimeError("ffprobe is not available on PATH.")
        cmd = [
            self.ffprobe_path,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        completed = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        duration = float(completed.stdout.strip() or "0")
        return int(duration * 1000)

    @staticmethod
    def write_concat_manifest(paths: Iterable[str | Path], out_path: str | Path) -> str:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"file '{Path(path).as_posix()}'" for path in paths]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(target)
