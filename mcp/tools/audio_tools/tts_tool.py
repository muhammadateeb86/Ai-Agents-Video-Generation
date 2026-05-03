"""
TTS Tool — Phase 2: Audio Generation
Primary: ElevenLabs API
Fallback: Coqui TTS (local)
"""

import os
import time
import logging
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ElevenLabs free voice IDs (hardcoded as required)
# ---------------------------------------------------------------------------
ELEVENLABS_VOICES = {
    "Rachel":  "21m00Tcm4TlvDq8ikWAM",
    "Domi":    "AZnzlk1XvdvUeBnXmlld",
    "Bella":   "EXAVITQu4vr4xnSDxMaL",
    "Antoni":  "ErXwobaYiN019PkySvjV",
}

ELEVENLABS_API_BASE = "https://api.elevenlabs.io/v1/text-to-speech"


def _check_ffmpeg() -> bool:
    """Return True if ffmpeg is available on PATH."""
    import shutil
    found = shutil.which("ffmpeg") is not None
    if not found:
        print(
            "\n[ERROR] ffmpeg not found. pydub requires ffmpeg to encode/decode mp3 files.\n"
            "  macOS :  brew install ffmpeg\n"
            "  Ubuntu:  sudo apt install ffmpeg\n"
        )
    return found


class TTSTool:
    """
    Synthesises dialogue lines to .mp3 files.

    Usage
    -----
    tool = TTSTool()
    path = tool.synthesize("Astronaut", "I can't believe this.", "s1", 0, voice_cfg)
    """

    def __init__(self):
        _check_ffmpeg()
        self.api_key = os.getenv("ELEVENLABS_API_KEY", "")
        self._voice_assignments: dict[str, str] = {}   # character → ElevenLabs voice name
        self._voice_pool = list(ELEVENLABS_VOICES.keys())
        self._pool_idx = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def synthesize(
        self,
        character: str,
        line: str,
        scene_id: str,
        line_idx: int,
        voice_config: dict,
    ) -> str:
        """
        Synthesise a single dialogue line.

        Returns
        -------
        str
            Path to the saved .mp3 clip.
        """
        if not line or not line.strip():
            logger.warning("Empty line for %s in %s — skipping.", character, scene_id)
            return ""

        out_path = f"data/temp/{scene_id}_{character}_{line_idx}.mp3"
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        stability = voice_config.get("stability", 0.5)
        similarity_boost = voice_config.get("similarity_boost", 0.75)

        success = False
        if self.api_key:
            success = self._elevenlabs_synthesize(
                character, line, out_path, stability, similarity_boost
            )

        if not success:
            logger.warning("ElevenLabs failed or key missing — falling back to Coqui TTS.")
            self._coqui_synthesize(line, out_path)

        return out_path

    def synthesize_scene(
        self,
        scene_id: str,
        dialogue: list[dict],
        voice_configs: list[dict],
    ) -> str:
        """
        Synthesise all dialogue lines for a scene, concatenate with 300 ms silence,
        and save the combined audio to data/temp/{scene_id}_dialogue.mp3.

        Returns
        -------
        str
            Path to the combined dialogue .mp3 file.
        """
        from pydub import AudioSegment  # import here so missing dep gives clear error

        clips = []
        config_map = {vc["character"]: vc for vc in voice_configs}
        silence_300ms = AudioSegment.silent(duration=300)

        for idx, entry in enumerate(dialogue):
            character = entry.get("character", "Unknown")
            line = entry.get("line", "")
            if not line.strip():
                continue

            vc = config_map.get(character, {})
            clip_path = self.synthesize(character, line, scene_id, idx, vc)
            if clip_path and Path(clip_path).exists():
                clips.append(AudioSegment.from_mp3(clip_path))

        if not clips:
            # Produce 1 second of silence so downstream never gets an empty file
            combined = AudioSegment.silent(duration=1000)
        else:
            combined = clips[0]
            for clip in clips[1:]:
                combined = combined + silence_300ms + clip

        # Normalise: mono, 44100 Hz
        combined = combined.set_channels(1).set_frame_rate(44100)

        out_path = f"data/temp/{scene_id}_dialogue.mp3"
        combined.export(out_path, format="mp3")
        logger.info("Saved dialogue audio: %s  (%.1fs)", out_path, len(combined) / 1000)
        return out_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _assign_voice(self, character: str) -> str:
        """Round-robin assign an ElevenLabs voice name to a character."""
        if character not in self._voice_assignments:
            voice_name = self._voice_pool[self._pool_idx % len(self._voice_pool)]
            self._voice_assignments[character] = voice_name
            self._pool_idx += 1
        return self._voice_assignments[character]

    def _elevenlabs_synthesize(
        self,
        character: str,
        text: str,
        out_path: str,
        stability: float,
        similarity_boost: float,
    ) -> bool:
        """
        Call the ElevenLabs TTS API and save the mp3.

        Returns True on success, False on any error.
        """
        voice_name = self._assign_voice(character)
        voice_id = ELEVENLABS_VOICES[voice_name]
        url = f"{ELEVENLABS_API_BASE}/{voice_id}"

        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": stability,
                "similarity_boost": similarity_boost,
            },
        }

        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=60)
            if resp.status_code == 200:
                with open(out_path, "wb") as f:
                    f.write(resp.content)
                logger.info("ElevenLabs OK → %s", out_path)
                return True
            else:
                logger.warning(
                    "ElevenLabs returned %s: %s", resp.status_code, resp.text[:200]
                )
                return False
        except Exception as exc:
            logger.warning("ElevenLabs request failed: %s", exc)
            return False

    def _coqui_synthesize(self, text: str, out_path: str) -> None:
        """
        Fallback TTS using Coqui TTS.
        If Coqui is not installed, generate silent audio instead.
        """
        try:
            from TTS.api import TTS as CoquiTTS  # type: ignore

            model = CoquiTTS("tts_models/en/ljspeech/tacotron2-DDC")
            # Coqui saves .wav by default; convert to mp3 via pydub
            wav_path = out_path.replace(".mp3", "_coqui.wav")
            model.tts_to_file(text=text, file_path=wav_path)

            from pydub import AudioSegment

            audio = AudioSegment.from_wav(wav_path).set_channels(1).set_frame_rate(44100)
            audio.export(out_path, format="mp3")
            Path(wav_path).unlink(missing_ok=True)
            logger.info("Coqui TTS OK → %s", out_path)

        except ImportError:
            logger.warning(
                "Coqui TTS not installed. Generating silent placeholder at %s", out_path
            )
            self._silent_fallback(text, out_path)
        except Exception as exc:
            logger.warning("Coqui TTS failed (%s). Generating silent placeholder.", exc)
            self._silent_fallback(text, out_path)

    @staticmethod
    def _silent_fallback(text: str, out_path: str) -> None:
        """Generate silent audio proportional to text length as last-resort fallback."""
        from pydub import AudioSegment

        duration_ms = max(1000, len(text) * 60)  # ~60ms per character
        silence = AudioSegment.silent(duration=duration_ms)
        silence = silence.set_channels(1).set_frame_rate(44100)
        silence.export(out_path, format="mp3")
