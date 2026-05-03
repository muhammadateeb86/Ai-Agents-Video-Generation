"""
Audio Merger — Phase 2: Audio Generation
Overlays dialogue on BGM and concatenates all scene audio.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Silence between scenes when concatenating (ms)
INTER_SCENE_SILENCE_MS = 200


class AudioMerger:
    """
    Merges dialogue + BGM into a per-scene audio file, and concatenates
    all scene audio files into a single full_audio.mp3.

    Usage
    -----
    merger = AudioMerger()
    merged = merger.merge("data/temp/s1_dialogue.mp3", "data/temp/s1_bgm.mp3",
                          "data/temp/s1_merged.mp3")
    full   = merger.concatenate_all(["data/temp/s1_merged.mp3", ...],
                                    "data/outputs/full_audio.mp3")
    """

    def merge(self, dialogue_path: str, bgm_path: str, output_path: str) -> str:
        """
        Overlay dialogue on top of BGM, pad the shorter track with silence,
        and export the result as mp3.

        Parameters
        ----------
        dialogue_path : Path to the dialogue .mp3 file.
        bgm_path      : Path to the BGM .mp3 file.
        output_path   : Destination path for the merged .mp3.

        Returns
        -------
        str  output_path
        """
        from pydub import AudioSegment

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        dialogue = self._load_or_silence(dialogue_path, label="dialogue")
        bgm = self._load_or_silence(bgm_path, label="bgm")

        # Match lengths — pad the shorter one with silence
        target_len = max(len(dialogue), len(bgm))
        dialogue = self._pad_to(dialogue, target_len)
        bgm = self._pad_to(bgm, target_len)

        # Overlay dialogue on BGM (dialogue takes priority; BGM was already -18 dB)
        merged = bgm.overlay(dialogue)

        # Normalise: mono, 44100 Hz, export as mp3
        merged = merged.set_channels(1).set_frame_rate(44100)
        merged.export(output_path, format="mp3")

        logger.info(
            "Merged → %s  (dialogue=%.1fs bgm=%.1fs merged=%.1fs)",
            output_path,
            len(dialogue) / 1000,
            len(bgm) / 1000,
            len(merged) / 1000,
        )
        return output_path

    def concatenate_all(self, scene_audio_paths: list[str], output_path: str) -> str:
        """
        Join all scene merged audio files into one continuous track,
        inserting INTER_SCENE_SILENCE_MS ms of silence between scenes.

        Parameters
        ----------
        scene_audio_paths : Ordered list of .mp3 file paths (one per scene).
        output_path       : Destination for the full audio track.

        Returns
        -------
        str  output_path
        """
        from pydub import AudioSegment

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        silence = AudioSegment.silent(duration=INTER_SCENE_SILENCE_MS)
        full = AudioSegment.empty()

        for idx, path in enumerate(scene_audio_paths):
            clip = self._load_or_silence(path, label=f"scene_{idx}")
            if idx == 0:
                full = clip
            else:
                full = full + silence + clip

        if len(full) == 0:
            full = AudioSegment.silent(duration=1000)

        full = full.set_channels(1).set_frame_rate(44100)
        full.export(output_path, format="mp3")

        logger.info(
            "Full audio track → %s  (%.1fs, %d scenes)",
            output_path,
            len(full) / 1000,
            len(scene_audio_paths),
        )
        return output_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_or_silence(path: str, label: str = "") -> "AudioSegment":
        """Load an AudioSegment from path; return 1 s silence if file is missing."""
        from pydub import AudioSegment

        p = Path(path)
        if not p.exists():
            logger.warning("%s file not found at '%s' — substituting silence.", label, path)
            return AudioSegment.silent(duration=1000)
        try:
            return AudioSegment.from_mp3(str(p))
        except Exception as exc:
            logger.warning("Could not load %s '%s': %s — substituting silence.", label, path, exc)
            return AudioSegment.silent(duration=1000)

    @staticmethod
    def _pad_to(audio: "AudioSegment", target_ms: int) -> "AudioSegment":
        """Pad audio with silence on the right to reach target_ms."""
        from pydub import AudioSegment

        if len(audio) >= target_ms:
            return audio
        pad = AudioSegment.silent(duration=target_ms - len(audio))
        return audio + pad
