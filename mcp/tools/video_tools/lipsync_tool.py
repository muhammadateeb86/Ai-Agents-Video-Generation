from __future__ import annotations

import logging
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class Wav2LipTool:
    """
    Simple Wav2Lip wrapper.

    Expects env vars:
    - WAV2LIP_SCRIPT: path to inference.py
    - WAV2LIP_CHECKPOINT: path to wav2lip.pth
    - WAV2LIP_PYTHON: optional python executable (default: python)
    """

    def __init__(self) -> None:
        self.script_path = os.getenv("WAV2LIP_SCRIPT", "").strip()
        self.checkpoint_path = os.getenv("WAV2LIP_CHECKPOINT", "").strip()
        self.python_path = os.getenv("WAV2LIP_PYTHON", "").strip()
        self.face_pad = os.getenv("WAV2LIP_FACE_PAD", "0 10 0 0").strip()
        self.resize_factor = os.getenv("WAV2LIP_RESIZE_FACTOR", "1").strip()
        self.use_face_box = os.getenv("WAV2LIP_USE_FACE_BOX", "auto").strip().lower()
        self.face_box = os.getenv("WAV2LIP_FACE_BOX", "80 650 360 920").strip()
        self.cache_enabled = os.getenv("WAV2LIP_CACHE", "0").strip().lower() in {"1", "true", "yes"}
        if not self.python_path:
            self.python_path = self._detect_python_path()

    def _detect_python_path(self) -> str:
        if self.script_path:
            root = Path(self.script_path).parent
            win_candidate = root / ".venv" / "Scripts" / "python.exe"
            if win_candidate.exists():
                return str(win_candidate)
            nix_candidate = root / ".venv" / "bin" / "python"
            if nix_candidate.exists():
                return str(nix_candidate)
        return "python"

    def is_available(self) -> bool:
        return bool(self.script_path and self.checkpoint_path)

    def require(self) -> None:
        if not self.is_available():
            raise RuntimeError(
                "Wav2Lip is not configured. Set WAV2LIP_SCRIPT and WAV2LIP_CHECKPOINT."
            )
        if not Path(self.script_path).exists():
            raise RuntimeError(f"Wav2Lip script not found: {self.script_path}")
        if not Path(self.checkpoint_path).exists():
            raise RuntimeError(f"Wav2Lip checkpoint not found: {self.checkpoint_path}")

    def synthesize(self, face_path: str, audio_path: str, output_path: str) -> str:
        """Run Wav2Lip on a face image/video and audio file."""
        self.require()
        face_path = str(Path(face_path).resolve())
        audio_path = str(Path(audio_path).resolve())
        output_path = str(Path(output_path).resolve())
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        output = Path(output_path)
        inputs = [Path(face_path), Path(audio_path)]
        if self.cache_enabled and output.exists() and all(path.exists() for path in inputs):
            output_mtime = output.stat().st_mtime
            if all(output_mtime >= path.stat().st_mtime for path in inputs):
                logger.info("Using cached Wav2Lip clip: %s", output_path)
                return output_path

        safe_audio_path = self._prepare_audio_input(audio_path)

        face_pad_tokens = self.face_pad.split() if self.face_pad else []
        base_cmd = [
            self.python_path,
            self.script_path,
            "--checkpoint_path",
            self.checkpoint_path,
            "--face",
            face_path,
            "--audio",
            safe_audio_path,
            "--outfile",
            output_path,
            "--pads",
            *face_pad_tokens,
            "--resize_factor",
            self.resize_factor,
        ]

        if self.use_face_box in {"1", "true", "yes", "force"} and self.face_box:
            return self._run_wav2lip([*base_cmd, "--box", *self.face_box.split()], output_path)

        try:
            return self._run_wav2lip(base_cmd, output_path)
        except RuntimeError as exc:
            if self.use_face_box in {"0", "false", "no", "off"}:
                raise
            if "Face not detected" not in str(exc):
                raise
            if not self.face_box:
                raise
            logger.warning("Wav2Lip face detection failed; retrying with fallback face box.")
            return self._run_wav2lip([*base_cmd, "--box", *self.face_box.split()], output_path)

    def _run_wav2lip(self, cmd: list[str], output_path: str) -> str:
        logger.info("Running Wav2Lip: %s", " ".join(cmd))
        try:
            completed = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(Path(self.script_path).parent),
            )
        except subprocess.CalledProcessError as exc:
            stdout = exc.stdout.strip() if exc.stdout else ""
            stderr = exc.stderr.strip() if exc.stderr else ""
            detail = "".join(
                part
                for part in [
                    f"stdout: {stdout}\n" if stdout else "",
                    f"stderr: {stderr}\n" if stderr else "",
                ]
            ).strip()
            raise RuntimeError(detail or "Wav2Lip failed with exit status 2.") from exc

        if completed.stdout:
            logger.debug("Wav2Lip stdout: %s", completed.stdout)
        if completed.stderr:
            logger.debug("Wav2Lip stderr: %s", completed.stderr)
        return output_path

    def _prepare_audio_input(self, audio_path: str) -> str:
        root = Path(self.script_path).parent
        temp_dir = root / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(audio_path).suffix or ".wav"
        safe_path = temp_dir / f"input_audio_{uuid.uuid4().hex}{suffix}"
        shutil.copy2(audio_path, safe_path)
        return str(safe_path)
