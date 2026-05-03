"""
BGM Tool — Phase 2: Audio Generation
Selects or generates background music per scene mood.
Uses pydub to loop/trim audio and reduce volume.
"""

import logging
import math
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mood → sine-wave frequency mapping (Hz)
# Used when no pre-existing BGM file exists for a mood.
# ---------------------------------------------------------------------------
MOOD_FREQUENCY: dict[str, int] = {
    "ethereal":    432,
    "tense":       220,
    "upbeat":      528,
    "melancholic": 396,
    "dramatic":    174,
}

# Default to ethereal for unknown moods
DEFAULT_MOOD = "ethereal"

# ---------------------------------------------------------------------------
# Mood → local file path mapping.
# Populate this dict with real royalty-free mp3 paths placed in data/bgm/.
# If a file doesn't exist the tool synthesises a sine-wave tone instead.
# ---------------------------------------------------------------------------
MOOD_TO_FILE: dict[str, str] = {
    "ethereal":    "data/bgm/ethereal.mp3",
    "tense":       "data/bgm/tense.mp3",
    "upbeat":      "data/bgm/upbeat.mp3",
    "melancholic": "data/bgm/melancholic.mp3",
    "dramatic":    "data/bgm/dramatic.mp3",
}

# BGM volume reduction in dB (negative = quieter)
BGM_VOLUME_DB = -18


class BGMTool:
    """
    Provides background music audio segments trimmed/looped to a target duration.

    Usage
    -----
    tool = BGMTool()
    path = tool.get_bgm("ethereal", 8000, "s1")
    """

    def get_bgm(self, mood: str, duration_ms: int, scene_id: str) -> str:
        """
        Return path to a background music .mp3 file of exactly *duration_ms* milliseconds.

        Parameters
        ----------
        mood        : Scene mood string (e.g. "ethereal").
        duration_ms : Target length in milliseconds.
        scene_id    : Used for the output filename.

        Returns
        -------
        str  Path to data/temp/{scene_id}_bgm.mp3
        """
        from pydub import AudioSegment

        out_path = f"data/temp/{scene_id}_bgm.mp3"
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        mood_lower = mood.lower() if mood else DEFAULT_MOOD

        # Try loading a pre-existing file first
        file_path = MOOD_TO_FILE.get(mood_lower)
        audio: AudioSegment | None = None

        if file_path and Path(file_path).exists():
            try:
                audio = AudioSegment.from_file(file_path)
                logger.info("Loaded BGM from file: %s", file_path)
            except Exception as exc:
                logger.warning("Could not load BGM file %s: %s — generating tone.", file_path, exc)
                audio = None

        if audio is None:
            # Generate a sine-wave tone for the mood
            freq = MOOD_FREQUENCY.get(mood_lower, MOOD_FREQUENCY[DEFAULT_MOOD])
            logger.info("Generating %dHz sine tone for mood '%s'.", freq, mood_lower)
            audio = self._generate_sine(freq, max(duration_ms, 2000))

        # Loop or trim to exactly duration_ms
        audio = self._fit_to_duration(audio, duration_ms)

        # Reduce volume so dialogue stays audible
        audio = audio + BGM_VOLUME_DB

        # Normalise: mono, 44100 Hz
        audio = audio.set_channels(1).set_frame_rate(44100)

        audio.export(out_path, format="mp3")
        logger.info("Saved BGM: %s  (%.1fs, mood=%s)", out_path, len(audio) / 1000, mood_lower)
        return out_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_sine(frequency: int, duration_ms: int) -> "AudioSegment":
        """
        Generate a pure sine-wave AudioSegment at the given frequency.
        Amplitude is kept low for a soft background feel.
        """
        import array
        from pydub import AudioSegment

        sample_rate = 44100
        num_samples = int(sample_rate * duration_ms / 1000)
        amplitude = 4000  # out of 32767 — intentionally soft

        samples = array.array(
            "h",
            [
                int(amplitude * math.sin(2 * math.pi * frequency * i / sample_rate))
                for i in range(num_samples)
            ],
        )

        audio = AudioSegment(
            data=samples.tobytes(),
            sample_width=2,      # 16-bit
            frame_rate=sample_rate,
            channels=1,
        )
        return audio

    @staticmethod
    def _fit_to_duration(audio: "AudioSegment", target_ms: int) -> "AudioSegment":
        """Loop audio until >= target_ms, then trim to exact length."""
        from pydub import AudioSegment

        if len(audio) == 0:
            return AudioSegment.silent(duration=target_ms)

        # Loop
        while len(audio) < target_ms:
            audio = audio + audio

        # Trim
        return audio[:target_ms]
