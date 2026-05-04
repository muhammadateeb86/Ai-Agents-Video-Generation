"""
BGM Tool - Phase 2: Audio Generation

Selects or synthesizes background music per scene mood. When no real BGM file
is available, it generates a scene-aware orchestral-style fallback that reacts
to tone, dialogue density, punctuation energy, and optional style hints.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_MOOD = "ethereal"
BGM_VOLUME_DB = -18

MOOD_TO_FILE: dict[str, str] = {
    "ethereal": "data/bgm/ethereal.mp3",
    "tense": "data/bgm/tense.mp3",
    "upbeat": "data/bgm/upbeat.mp3",
    "melancholic": "data/bgm/melancholic.mp3",
    "dramatic": "data/bgm/dramatic.mp3",
}

_MOOD_PROFILE: dict[str, dict[str, int]] = {
    "ethereal": {"root": 392, "pad": 588, "pulse": 784, "beat_ms": 1600, "accent_ms": 3200},
    "tense": {"root": 196, "pad": 247, "pulse": 294, "beat_ms": 720, "accent_ms": 1800},
    "upbeat": {"root": 330, "pad": 495, "pulse": 660, "beat_ms": 520, "accent_ms": 1200},
    "melancholic": {"root": 262, "pad": 392, "pulse": 523, "beat_ms": 1050, "accent_ms": 2400},
    "dramatic": {"root": 174, "pad": 261, "pulse": 348, "beat_ms": 800, "accent_ms": 1600},
}


class BGMTool:
    def get_bgm(
        self,
        mood: str,
        duration_ms: int,
        scene_id: str,
        scene: dict | None = None,
    ) -> str:
        from pydub import AudioSegment

        out_path = f"data/temp/{scene_id}_bgm.mp3"
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        mood_lower = (mood or DEFAULT_MOOD).lower()
        file_path = MOOD_TO_FILE.get(mood_lower)
        audio: AudioSegment | None = None

        if file_path and Path(file_path).exists():
            try:
                audio = AudioSegment.from_file(file_path)
                logger.info("Loaded BGM from file: %s", file_path)
            except Exception as exc:
                logger.warning("Could not load BGM file %s: %s - generating fallback.", file_path, exc)
                audio = None

        if audio is None:
            scene_data = scene or {}
            style = str(scene_data.get("bgm_style", "")).lower()
            if style == "blockbuster_orchestral":
                logger.info("Generating blockbuster orchestral BGM for mood '%s'.", mood_lower)
                audio = self._generate_blockbuster_orchestral(mood_lower, duration_ms, scene_data)
            else:
                logger.info("Generating layered cinematic BGM for mood '%s'.", mood_lower)
                audio = self._generate_cinematic_bed(mood_lower, duration_ms, scene_data)

        audio = self._fit_to_duration(audio, duration_ms)
        audio = audio + BGM_VOLUME_DB
        audio = audio.set_channels(1).set_frame_rate(44100)
        audio.export(out_path, format="mp3")
        logger.info("Saved BGM: %s  (%.1fs, mood=%s)", out_path, len(audio) / 1000, mood_lower)
        return out_path

    def _generate_cinematic_bed(self, mood: str, duration_ms: int, scene: dict) -> "AudioSegment":
        from pydub import AudioSegment
        from pydub.generators import Sine, Square, WhiteNoise

        profile = _MOOD_PROFILE.get(mood, _MOOD_PROFILE[DEFAULT_MOOD])
        energy = self._scene_energy(scene, mood)

        drone = Sine(profile["root"]).to_audio_segment(duration=duration_ms).apply_gain(-21 + int(energy * 2))
        drone = drone.fade_in(900).fade_out(900).low_pass_filter(520)

        pad = Sine(profile["pad"]).to_audio_segment(duration=duration_ms).apply_gain(-27 + int(energy * 3))
        pad = pad.fade_in(1200).fade_out(1000).low_pass_filter(1100)

        shimmer = Sine(profile["pulse"]).to_audio_segment(duration=duration_ms).apply_gain(-38 + int(energy * 3))
        shimmer = shimmer.fade_in(1400).fade_out(1200).high_pass_filter(450)

        base = AudioSegment.silent(duration=duration_ms).overlay(drone).overlay(pad).overlay(shimmer)

        pulse_interval = max(320, int(profile["beat_ms"] - energy * 180))
        accent_interval = max(900, int(profile["accent_ms"] - energy * 240))

        pulse = Sine(profile["pulse"]).to_audio_segment(duration=150).apply_gain(-25 + int(energy * 5))
        pulse = pulse.fade_in(15).fade_out(120).high_pass_filter(220)

        low_hit = Square(max(60, profile["root"] // 2)).to_audio_segment(duration=200).apply_gain(-24 + int(energy * 4))
        low_hit = low_hit.low_pass_filter(180).fade_in(10).fade_out(170)

        air = WhiteNoise().to_audio_segment(duration=240).apply_gain(-41 + int(energy * 3))
        air = air.high_pass_filter(2600).fade_in(20).fade_out(180)

        for start in range(0, duration_ms, pulse_interval):
            if mood == "melancholic" and (start // pulse_interval) % 2 == 1:
                continue
            base = base.overlay(pulse, position=start)

        tone = str(scene.get("tone", "")).lower()
        for start in range(0, duration_ms, accent_interval):
            base = base.overlay(low_hit, position=start)
            if mood in {"dramatic", "ethereal", "tense"} or tone in {"mysterious", "tense", "triumphant"}:
                base = base.overlay(air, position=max(0, start - 30))

        if tone == "triumphant":
            hero = Sine(int(profile["pad"] * 1.5)).to_audio_segment(duration=duration_ms).apply_gain(-31 + int(energy * 4))
            hero = hero.fade_in(1800).fade_out(900).high_pass_filter(300)
            base = base.overlay(hero)

        if tone == "mysterious":
            whisper = WhiteNoise().to_audio_segment(duration=duration_ms).apply_gain(-41)
            whisper = whisper.high_pass_filter(3200).fade_in(700).fade_out(900)
            base = base.overlay(whisper)

        return base.fade_in(500).fade_out(700)

    def _generate_blockbuster_orchestral(self, mood: str, duration_ms: int, scene: dict) -> "AudioSegment":
        from pydub import AudioSegment
        from pydub.generators import Sawtooth, Sine, Square, Triangle, WhiteNoise

        profile = _MOOD_PROFILE.get(mood, _MOOD_PROFILE[DEFAULT_MOOD])
        energy = self._scene_energy(scene, mood)
        tone = str(scene.get("tone", "")).lower()
        intensity = str(scene.get("bgm_intensity", "high")).lower()

        intensity_bonus = {
            "low": -0.1,
            "medium": 0.0,
            "high": 0.08,
            "extreme": 0.16,
        }.get(intensity, 0.08)
        energy = max(0.12, min(1.0, energy + intensity_bonus))

        progression = self._progression(profile["root"], tone)
        segment_ms = max(1800, duration_ms // max(len(progression), 1))
        base = AudioSegment.silent(duration=duration_ms)

        for idx, chord in enumerate(progression):
            start = idx * segment_ms
            if start >= duration_ms:
                break
            chord_len = min(segment_ms + 400, duration_ms - start)
            chord_audio = self._orchestral_chord(chord, chord_len, energy, tone)
            base = base.overlay(chord_audio, position=start)

        beat_ms = max(360, int(profile["beat_ms"] - energy * 130))
        hit_ms = max(1100, int(profile["accent_ms"] - energy * 220))

        low_drum = Square(max(48, profile["root"] // 3)).to_audio_segment(duration=210).apply_gain(-17 + int(energy * 4))
        low_drum = low_drum.low_pass_filter(140).fade_in(10).fade_out(180)

        taiko = Sawtooth(max(70, profile["root"] // 2)).to_audio_segment(duration=160).apply_gain(-22 + int(energy * 3))
        taiko = taiko.low_pass_filter(220).fade_in(5).fade_out(130)

        tick = Triangle(profile["pulse"]).to_audio_segment(duration=110).apply_gain(-28 + int(energy * 5))
        tick = tick.high_pass_filter(450).fade_in(10).fade_out(90)

        brass_hit = Sawtooth(int(profile["pad"] * 1.5)).to_audio_segment(duration=240).apply_gain(-24 + int(energy * 5))
        brass_hit = brass_hit.high_pass_filter(250).fade_in(20).fade_out(180)

        cymbal = WhiteNoise().to_audio_segment(duration=380).apply_gain(-36 + int(energy * 3))
        cymbal = cymbal.high_pass_filter(2600).fade_in(10).fade_out(300)

        for start in range(0, duration_ms, beat_ms):
            base = base.overlay(low_drum, position=start)
            if (start // beat_ms) % 2 == 1 or energy > 0.72:
                base = base.overlay(taiko, position=min(duration_ms - 1, start + beat_ms // 2))
            base = base.overlay(tick, position=start)

        for start in range(0, duration_ms, hit_ms):
            base = base.overlay(brass_hit, position=start)
            base = base.overlay(cymbal, position=max(0, start - 20))

        if tone in {"triumphant", "wonder"}:
            hero = Triangle(int(profile["pad"] * 2)).to_audio_segment(duration=duration_ms).apply_gain(-30 + int(energy * 4))
            hero = hero.high_pass_filter(380).fade_in(duration_ms // 3).fade_out(900)
            base = base.overlay(hero)

        if tone == "mysterious":
            choir = Sine(int(profile["pulse"] * 0.75)).to_audio_segment(duration=duration_ms).apply_gain(-34)
            choir = choir.high_pass_filter(500).low_pass_filter(1400).fade_in(1000).fade_out(1000)
            base = base.overlay(choir)

        return base.fade_in(500).fade_out(900)

    def _orchestral_chord(
        self,
        freqs: tuple[int, int, int],
        duration_ms: int,
        energy: float,
        tone: str,
    ) -> "AudioSegment":
        from pydub.generators import Sawtooth, Sine, Triangle

        root, third, fifth = freqs

        strings = (
            Sawtooth(root).to_audio_segment(duration=duration_ms).apply_gain(-28 + int(energy * 4))
            .low_pass_filter(1300)
            .fade_in(160)
            .fade_out(240)
        )
        strings = strings.overlay(
            Sawtooth(third).to_audio_segment(duration=duration_ms).apply_gain(-31 + int(energy * 4)).low_pass_filter(1200)
        )
        strings = strings.overlay(
            Sawtooth(fifth).to_audio_segment(duration=duration_ms).apply_gain(-33 + int(energy * 4)).low_pass_filter(1200)
        )

        brass = Triangle(root * 2).to_audio_segment(duration=duration_ms).apply_gain(-32 + int(energy * 5))
        brass = brass.high_pass_filter(220).fade_in(120).fade_out(200)
        brass = brass.overlay(
            Triangle(fifth * 2).to_audio_segment(duration=duration_ms).apply_gain(-35 + int(energy * 4)).high_pass_filter(260)
        )

        sub = Sine(max(55, root // 2)).to_audio_segment(duration=duration_ms).apply_gain(-29 + int(energy * 3))
        sub = sub.low_pass_filter(120).fade_in(80).fade_out(180)

        if tone == "tense":
            brass = brass.overlay(
                Triangle(int(third * 1.06)).to_audio_segment(duration=duration_ms).apply_gain(-38).high_pass_filter(400)
            )

        return sub.overlay(strings).overlay(brass)

    @staticmethod
    def _progression(root: int, tone: str) -> list[tuple[int, int, int]]:
        if tone == "triumphant":
            return [
                (root, int(root * 1.25), int(root * 1.5)),
                (int(root * 1.12), int(root * 1.4), int(root * 1.68)),
                (int(root * 1.25), int(root * 1.5), int(root * 1.87)),
                (root, int(root * 1.33), int(root * 1.68)),
            ]
        if tone == "mysterious":
            return [
                (root, int(root * 1.2), int(root * 1.5)),
                (int(root * 0.94), int(root * 1.26), int(root * 1.58)),
                (int(root * 1.06), int(root * 1.4), int(root * 1.78)),
                (root, int(root * 1.2), int(root * 1.58)),
            ]
        if tone == "tense":
            return [
                (root, int(root * 1.19), int(root * 1.42)),
                (int(root * 0.89), int(root * 1.19), int(root * 1.5)),
                (int(root * 1.12), int(root * 1.33), int(root * 1.58)),
                (root, int(root * 1.19), int(root * 1.42)),
            ]
        return [
            (root, int(root * 1.25), int(root * 1.5)),
            (int(root * 1.12), int(root * 1.33), int(root * 1.68)),
            (int(root * 0.94), int(root * 1.25), int(root * 1.5)),
            (root, int(root * 1.25), int(root * 1.68)),
        ]

    @staticmethod
    def _scene_energy(scene: dict, mood: str) -> float:
        dialogue = scene.get("dialogue", []) if isinstance(scene, dict) else []
        line_count = max(1, len(dialogue))
        char_count = sum(len(str(item.get("line", ""))) for item in dialogue)

        punctuation_score = 0
        for item in dialogue:
            line = str(item.get("line", ""))
            punctuation_score += line.count("!") * 2
            punctuation_score += line.count("?")
            punctuation_score += line.count("...")

        tone = str(scene.get("tone", "")).lower()
        tone_bonus = {
            "tense": 0.26,
            "triumphant": 0.22,
            "wonder": 0.12,
            "mysterious": 0.14,
            "sad": -0.08,
        }.get(tone, 0.0)
        mood_bonus = {
            "dramatic": 0.24,
            "upbeat": 0.2,
            "tense": 0.22,
            "ethereal": 0.08,
            "melancholic": -0.04,
        }.get(mood, 0.0)

        density = min(char_count / 180, 1.0) * 0.28
        turns = min(line_count / 4, 1.0) * 0.2
        punctuation = min(punctuation_score / 8, 1.0) * 0.22
        energy = 0.32 + density + turns + punctuation + tone_bonus + mood_bonus
        return max(0.12, min(energy, 1.0))

    @staticmethod
    def _fit_to_duration(audio: "AudioSegment", target_ms: int) -> "AudioSegment":
        from pydub import AudioSegment

        if len(audio) == 0:
            return AudioSegment.silent(duration=target_ms)

        while len(audio) < target_ms:
            audio = audio + audio
        return audio[:target_ms]
