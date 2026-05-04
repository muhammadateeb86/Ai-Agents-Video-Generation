# Phase 2 — Audio Generation & Integration

> **Member 2** | Agentic AI Project 2026 | FAST-NUCES Islamabad

---

## What This Phase Does

Takes the JSON handoff from Phase 1 and produces:

- Per-scene dialogue audio (ElevenLabs TTS with Coqui fallback)
- Per-scene background music (mood-matched, auto-generated if no file exists)
- Per-scene merged audio (dialogue overlaid on BGM)
- A full concatenated audio track (`data/outputs/full_audio.mp3`)
- A timing manifest JSON (`data/outputs/phase2_output.json`) consumed by Phase 3

---

## Project Structure

```
AgenticAI_Project/
├── agents/
│   └── audio_agent/
│       ├── agent.py              ← LangGraph StateGraph (main pipeline)
│       └── tests/
│           └── test_audio_agent.py
├── mcp/
│   └── tools/
│       └── audio_tools/
│           ├── tts_tool.py       ← ElevenLabs + Coqui TTS
│           ├── bgm_tool.py       ← Background music (file or sine-wave)
│           └── audio_merger.py   ← Merge dialogue + BGM, concatenate scenes
├── data/
│   ├── outputs/                  ← phase2_output.json, full_audio.mp3
│   ├── temp/                     ← per-scene audio clips
│   └── bgm/                      ← place royalty-free BGM files here (optional)
├── .env.example
└── requirements.txt
```

---

## Setup

### 1. System dependency — ffmpeg

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg
```

### 2. Python dependencies

```bash
pip install -r requirements.txt
```

Note: `TTS==0.22.0` is only installed on Python 3.11 and below. On Python 3.12+ the pipeline still works with ElevenLabs, and if that is unavailable it falls back to generating silent placeholder audio.

### 3. Environment variables

```bash
cp .env.example .env
# Edit .env and add your ELEVENLABS_API_KEY
```

Get a free ElevenLabs key at https://elevenlabs.io — the free tier allows 10,000 characters/month (enough for the full 4-scene demo).

---

## Running the Pipeline

```bash
# From the project root
python -m agents.audio_agent.agent --input data/outputs/phase2_audio_handoff.json
```

Or from Python:

```python
from agents.audio_agent.agent import run

result = run("data/outputs/phase2_audio_handoff.json")
print(result["full_audio_track"])        # data/outputs/full_audio.mp3
print(result["timing_manifest"][0])      # first scene timing
```

---

## Running Tests

```bash
python -m pytest agents/audio_agent/tests/test_audio_agent.py -v
```

All ElevenLabs HTTP calls are mocked — no API key needed for tests.

---

## Output Schema (for Member 3)

`data/outputs/phase2_output.json`:

```json
{
  "project_id": "<uuid>",
  "timing_manifest": [
    {
      "scene_id": "s1",
      "dialogue_audio_file": "data/temp/s1_dialogue.mp3",
      "bgm_audio_file": "data/temp/s1_bgm.mp3",
      "merged_audio_file": "data/temp/s1_merged.mp3",
      "start_ms": 0,
      "end_ms": 8000,
      "duration_ms": 8000
    }
  ],
  "full_audio_track": "data/outputs/full_audio.mp3",
  "summary": {
    "total_scenes": 4,
    "total_duration_ms": 32000,
    "run_status": "success",
    "errors": []
  }
}
```

**Key notes for Member 3:**
- `start_ms` / `end_ms` are **cumulative** across scenes (not reset per scene).
- All audio files are **mono, 44100 Hz, mp3** — compatible with MoviePy.
- `merged_audio_file` is the ready-to-use A/V sync source per scene.
- `full_audio_track` is the complete concatenated audio for the whole video.

---

## BGM — Adding Real Music Files

Place royalty-free mp3 files in `data/bgm/` named:

```
data/bgm/ethereal.mp3
data/bgm/tense.mp3
data/bgm/upbeat.mp3
data/bgm/melancholic.mp3
data/bgm/dramatic.mp3
```

If a file is missing, the BGM tool auto-generates a soft sine-wave tone for that mood.

Recommended free sources: [Free Music Archive](https://freemusicarchive.org), [ccMixter](https://ccmixter.org).

---

## TTS Voice Assignment

Characters are assigned ElevenLabs voices in round-robin order:

| Voice   | Voice ID                     |
|---------|------------------------------|
| Rachel  | 21m00Tcm4TlvDq8ikWAM         |
| Domi    | AZnzlk1XvdvUeBnXmlld         |
| Bella   | EXAVITQu4vr4xnSDxMaL         |
| Antoni  | ErXwobaYiN019PkySvjV         |

If ElevenLabs fails (missing key, quota exceeded, network error), the tool automatically falls back to **Coqui TTS** (local), or generates silent placeholder audio if Coqui is not installed.
