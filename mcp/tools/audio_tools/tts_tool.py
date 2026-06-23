"""
TTS Tool - Phase 2: Audio Generation

Primary: ElevenLabs API
Fallback: local Coqui TTS with deterministic per-character voice profiles.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

ELEVENLABS_VOICES = {
    "Domi": "N2lVS1w4EtoT3dr4eOWO",
    "Bella": "XrExE9yKIg1WjnnlVkGX",
}

ELEVENLABS_API_BASE = "https://api.elevenlabs.io/v1/text-to-speech"
ELEVENLABS_OUTPUT_FORMAT = "mp3_44100_128"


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
    Synthesizes dialogue lines to MP3 files with consistent per-character voices.

    When ElevenLabs is unavailable, Coqui TTS is used as a local fallback and a
    deterministic voice profile is applied per character so speakers do not all
    sound identical.
    """

    def __init__(self) -> None:
        _check_ffmpeg()
        self.api_key = os.getenv("ELEVENLABS_API_KEY", "")
        self._voice_assignments: dict[str, str] = {}
        self._fallback_profiles: dict[str, dict] = {}
        self._coqui_model = None
        self._gender_voice_map = self._load_gender_voice_map()
        self._voice_pool = list(ELEVENLABS_VOICES.keys())
        self._pool_idx = 0

    def synthesize(
        self,
        character: str,
        line: str,
        scene_id: str,
        line_idx: int,
        voice_config: dict,
    ) -> str:
        """Synthesize a single dialogue line and return the MP3 path."""
        if not line or not line.strip():
            logger.warning("Empty line for %s in %s; skipping.", character, scene_id)
            return ""

        safe_character = character.replace("/", "-").replace("\\", "-")
        out_path = f"data/temp/{scene_id}_{safe_character}_{line_idx}.mp3"
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        stability = voice_config.get("stability", 0.5)
        similarity_boost = voice_config.get("similarity_boost", 0.75)

        success = False
        if self.api_key:
            success = self._elevenlabs_synthesize(
                character, line, out_path, stability, similarity_boost, voice_config
            )

        if not success:
            logger.warning(
                "ElevenLabs failed or key missing; using local fallback voice for %s.",
                character,
            )
            self._coqui_synthesize(character, line, out_path, voice_config)

        return out_path

    def synthesize_scene(
        self,
        scene_id: str,
        dialogue: list[dict],
        voice_configs: list[dict],
    ) -> str:
        """Synthesize and concatenate all dialogue lines for a scene."""
        from pydub import AudioSegment

        clips = []
        config_map = {vc["character"]: vc for vc in voice_configs if vc.get("character")}
        silence_300ms = AudioSegment.silent(duration=300)

        for idx, entry in enumerate(dialogue):
            character = entry.get("character", "Unknown")
            line = entry.get("line", "")
            if not line.strip():
                continue

            vc = dict(config_map.get(character, {}))
            clip_path = self.synthesize(character, line, scene_id, idx, vc)
            if clip_path and Path(clip_path).exists():
                clips.append(AudioSegment.from_mp3(clip_path))

        if not clips:
            combined = AudioSegment.silent(duration=1000)
        else:
            combined = clips[0]
            for clip in clips[1:]:
                combined = combined + silence_300ms + clip

        combined = combined.set_channels(1).set_frame_rate(44100)
        out_path = f"data/temp/{scene_id}_dialogue.mp3"
        combined.export(out_path, format="mp3")
        logger.info("Saved dialogue audio: %s (%.1fs)", out_path, len(combined) / 1000)
        return out_path

    @staticmethod
    def _load_gender_voice_map() -> dict[str, str]:
        raw = os.getenv("ELEVENLABS_VOICE_MAP", "").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Invalid ELEVENLABS_VOICE_MAP JSON: %s", exc)
            return {}
        if not isinstance(parsed, dict):
            return {}
        return {
            str(key).lower(): str(value)
            for key, value in parsed.items()
            if key and value
        }

    def _assign_voice(self, character: str, gender: str = "unknown") -> str:
        """Round-robin assign an ElevenLabs voice name to a character."""
        if character not in self._voice_assignments:
            gender_key = (gender or "unknown").lower()
            mapped_voice = self._gender_voice_map.get(gender_key)
            voice_name = mapped_voice or self._voice_pool[self._pool_idx % len(self._voice_pool)]
            self._voice_assignments[character] = voice_name
            if not mapped_voice:
                self._pool_idx += 1
        return self._voice_assignments[character]

    def _elevenlabs_synthesize(
        self,
        character: str,
        text: str,
        out_path: str,
        stability: float,
        similarity_boost: float,
        voice_config: dict | None = None,
    ) -> bool:
        """Call ElevenLabs and save the MP3."""
        voice_config = voice_config or {}
        voice_name = self._assign_voice(character, str(voice_config.get("gender", "unknown")))
        voice_id = ELEVENLABS_VOICES.get(voice_name, voice_name)
        url = f"{ELEVENLABS_API_BASE}/{voice_id}?output_format={ELEVENLABS_OUTPUT_FORMAT}"

        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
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
            response = requests.post(url, json=payload, headers=headers, timeout=60)
            if response.status_code == 200:
                Path(out_path).write_bytes(response.content)
                logger.info("ElevenLabs OK for %s -> %s", character, out_path)
                return True
            logger.warning("ElevenLabs returned %s: %s", response.status_code, response.text)
            return False
        except Exception as exc:
            logger.warning("ElevenLabs request failed: %s", exc)
            return False

    def _coqui_synthesize(
        self,
        character: str,
        text: str,
        out_path: str,
        voice_config: dict | None = None,
    ) -> None:
        """Fallback TTS using Coqui plus per-character post-processing."""
        try:
            from TTS.api import TTS as CoquiTTS  # type: ignore
            from pydub import AudioSegment

            if self._coqui_model is None:
                self._coqui_model = CoquiTTS("tts_models/en/ljspeech/tacotron2-DDC")

            wav_path = out_path.replace(".mp3", "_coqui.wav")
            self._coqui_model.tts_to_file(text=text, file_path=wav_path)

            audio = AudioSegment.from_wav(wav_path).set_channels(1).set_frame_rate(44100)
            audio = self._apply_voice_profile(audio, character, voice_config or {})
            audio.export(out_path, format="mp3")
            Path(wav_path).unlink(missing_ok=True)
            logger.info("Coqui fallback OK for %s -> %s", character, out_path)
        except ImportError:
            logger.warning("Coqui TTS not installed. Generating synthetic fallback for %s.", character)
            self._synthetic_voice_fallback(character, text, out_path, voice_config or {})
        except Exception as exc:
            logger.warning("Coqui TTS failed (%s). Generating synthetic fallback.", exc)
            self._synthetic_voice_fallback(character, text, out_path, voice_config or {})

    @staticmethod
    def _silent_fallback(text: str, out_path: str) -> None:
        """Backward-compatible fallback used by older tests."""
        TTSTool._synthetic_voice_fallback("Unknown", text, out_path, {})

    @staticmethod
    def _stable_index(value: str, modulo: int) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % modulo

    def _voice_profile(self, character: str, voice_config: dict) -> dict:
        """Return a deterministic local voice profile for a character."""
        name = (character or "Unknown").strip()
        if name in self._fallback_profiles:
            return self._fallback_profiles[name]

        gender = str(voice_config.get("gender", "unknown")).lower()
        text = f"{name} {voice_config.get('voice_personality', '')} {voice_config.get('role', '')}".lower()
        presets = [
            {"pitch": -3, "speed": 0.94, "gain": 1.0, "filter": "low"},
            {"pitch": 2, "speed": 1.04, "gain": 0.4, "filter": "high"},
            {"pitch": -1, "speed": 1.10, "gain": 1.7, "filter": "clear"},
            {"pitch": 4, "speed": 1.08, "gain": -0.2, "filter": "bright"},
            {"pitch": -5, "speed": 0.88, "gain": 0.8, "filter": "warm"},
        ]
        profile = dict(presets[self._stable_index(name, len(presets))])

        if gender == "male":
            profile.update({"pitch": -3, "speed": 0.96, "filter": "warm"})
        elif gender == "female":
            profile.update({"pitch": 3, "speed": 1.02, "filter": "high"})

        if any(word in text for word in ("child", "young", "student")):
            if gender == "male" or "boy" in text:
                profile.update({"pitch": 1, "speed": 1.08, "filter": "clear"})
            else:
                profile.update({"pitch": 4, "speed": 1.08, "filter": "bright"})
        elif any(word in text for word in ("girl", "female", "woman", "mother", "calm", "soothing")):
            profile.update({"pitch": 3, "speed": 0.98, "filter": "high"})
        elif any(word in text for word in ("father", "male", "man", "teacher", "authoritative")):
            profile.update({"pitch": -3, "speed": 0.96, "filter": "warm"})
        elif any(word in text for word in ("boy",)):
            profile.update({"pitch": 2, "speed": 1.08, "filter": "bright"})
        elif any(word in text for word in ("robot", "analytical", "precise")):
            profile.update({"pitch": -4, "speed": 0.9, "filter": "low"})

        if any(word in text for word in ("angry", "frustrated", "assertive", "energetic")):
            profile["speed"] = max(profile["speed"], 1.08)
            profile["gain"] = profile.get("gain", 0) + 1.5
        if any(word in text for word in ("tired", "sad", "melancholic")):
            profile["speed"] = min(profile["speed"], 0.94)
            profile["gain"] = profile.get("gain", 0) - 1.0

        self._fallback_profiles[name] = profile
        return profile

    def _apply_voice_profile(self, audio: "AudioSegment", character: str, voice_config: dict) -> "AudioSegment":
        profile = self._voice_profile(character, voice_config)
        processed = self._pitch_shift(audio, float(profile.get("pitch", 0)))
        processed = self._change_speed(processed, float(profile.get("speed", 1.0)))
        processed = processed.apply_gain(float(profile.get("gain", 0.0)))

        filter_name = profile.get("filter")
        if filter_name == "low":
            processed = processed.low_pass_filter(2600)
        elif filter_name == "high":
            processed = processed.high_pass_filter(140).low_pass_filter(4200)
        elif filter_name == "bright":
            processed = processed.high_pass_filter(180)
        elif filter_name == "warm":
            processed = processed.low_pass_filter(3600)
        elif filter_name == "clear":
            processed = processed.high_pass_filter(110).low_pass_filter(5000)

        return processed.set_channels(1).set_frame_rate(44100)

    @staticmethod
    def _pitch_shift(audio: "AudioSegment", semitones: float) -> "AudioSegment":
        if not semitones:
            return audio
        factor = 2 ** (semitones / 12.0)
        shifted = audio._spawn(audio.raw_data, overrides={"frame_rate": int(audio.frame_rate * factor)})
        return shifted.set_frame_rate(44100)

    @staticmethod
    def _change_speed(audio: "AudioSegment", speed: float) -> "AudioSegment":
        if abs(speed - 1.0) < 0.01:
            return audio
        changed = audio._spawn(audio.raw_data, overrides={"frame_rate": int(audio.frame_rate * speed)})
        return changed.set_frame_rate(44100)

    @staticmethod
    def _synthetic_voice_fallback(
        character: str,
        text: str,
        out_path: str,
        voice_config: dict | None = None,
    ) -> None:
        """Generate an audible voice-like placeholder with character-specific pitch."""
        from pydub import AudioSegment
        from pydub.generators import Sine

        duration_ms = max(1000, len(text) * 60)
        base = 180 + TTSTool._stable_index(character or "Unknown", 180)
        words = max(1, len(text.split()))
        syllable_ms = max(110, min(260, duration_ms // (words * 2)))

        audio = AudioSegment.silent(duration=0)
        for idx in range(max(4, words * 2)):
            freq = base + ((idx % 5) - 2) * 18
            tone = Sine(freq).to_audio_segment(duration=syllable_ms).apply_gain(-18)
            tone = tone.fade_in(12).fade_out(35)
            pause = AudioSegment.silent(duration=max(35, syllable_ms // 3))
            audio += tone + pause

        if len(audio) < duration_ms:
            audio += AudioSegment.silent(duration=duration_ms - len(audio))
        audio = audio[:duration_ms].set_channels(1).set_frame_rate(44100)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        audio.export(out_path, format="mp3")
