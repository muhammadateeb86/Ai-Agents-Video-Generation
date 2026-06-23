from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agents.audio_agent.agent import run as run_audio
from agents.edit_agent.agent import run as run_edit
from agents.orchestrator.workflow import run as run_story
from agents.video_agent.agent import run as run_video
from state_manager.state_manager import StateManager
from state_manager.storage import PROJECT_ROOT, read_json


APP_ROOT = PROJECT_ROOT
FRONTEND_DIR = APP_ROOT / "frontend" / "src"
OUTPUT_DIR = APP_ROOT / "data" / "outputs"


class PipelineRequest(BaseModel):
    prompt: str = ""
    phase: Literal["all", "story", "audio", "video"] = "all"
    include_subtitles: bool = True
    enable_lipsync: bool = True


class EditRequest(BaseModel):
    query: str


class RevertRequest(BaseModel):
    version: int | None = None


_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def _new_job(label: str) -> str:
    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "label": label,
            "status": "queued",
            "phase": "",
            "progress": 0,
            "message": "Queued",
            "errors": [],
            "result": None,
            "updated_at": time.time(),
        }
    return job_id


def _update_job(job_id: str, **updates: Any) -> None:
    with _jobs_lock:
        job = _jobs.setdefault(job_id, {"job_id": job_id})
        job.update(updates)
        job["updated_at"] = time.time()


def _get_job(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        if job_id not in _jobs:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(_jobs[job_id])


def _run_pipeline_job(job_id: str, request: PipelineRequest) -> None:
    try:
        _update_job(job_id, status="running", phase=request.phase, progress=5, message="Starting pipeline")

        if request.phase in {"all", "story"}:
            if not request.prompt.strip():
                raise RuntimeError("Prompt is required for story or full pipeline runs.")
            _update_job(job_id, phase="story", progress=15, message="Generating story, scenes, and characters")
            story_result = run_story(request.prompt.strip())
            _update_job(job_id, progress=32, message=f"Story ready: {len(story_result.get('scenes', []))} scenes")

        if request.phase in {"all", "audio"}:
            _update_job(job_id, phase="audio", progress=48, message="Generating dialogue, music, and timing manifest")
            run_audio("data/outputs/story_output.json")
            _update_job(job_id, progress=66, message="Audio manifest ready")

        if request.phase in {"all", "video"}:
            _update_job(job_id, phase="video", progress=78, message="Rendering images, clips, subtitles, and final MP4")
            run_video(
                story_input="data/outputs/story_output.json",
                audio_input="data/outputs/phase2_output.json",
                include_subtitles=request.include_subtitles,
                enable_lipsync=request.enable_lipsync,
            )
            _update_job(job_id, progress=94, message="Video composition complete")

        result = _status_payload()
        _update_job(job_id, status="success", progress=100, phase="complete", message="Pipeline complete", result=result)
    except Exception as exc:
        _update_job(job_id, status="failed", message=str(exc), errors=[str(exc)])


def _status_payload() -> dict[str, Any]:
    story = read_json(OUTPUT_DIR / "story_output.json", {})
    audio = read_json(OUTPUT_DIR / "phase2_output.json", {})
    video = read_json(OUTPUT_DIR / "phase3_output.json", {})
    final_video = OUTPUT_DIR / "final_output.mp4"
    return {
        "story": story,
        "audio": audio,
        "video": video,
        "history": StateManager().history(),
        "assets": {
            "final_video_exists": final_video.exists(),
            "final_video_url": "/outputs/final_output.mp4" if final_video.exists() else "",
            "download_url": "/api/download/final-video" if final_video.exists() else "",
        },
    }


app = FastAPI(title="Agentic AI Video Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if OUTPUT_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/")
def index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_path)


@app.get("/app.css")
def styles() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "app.css")


@app.get("/app.js")
def script() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "app.js")


@app.get("/api/status")
def status() -> dict[str, Any]:
    return _status_payload()


@app.post("/api/pipeline")
def pipeline(request: PipelineRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    job_id = _new_job(f"pipeline:{request.phase}")
    background_tasks.add_task(_run_pipeline_job, job_id, request)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    return _get_job(job_id)


@app.get("/api/events/{job_id}")
def job_events(job_id: str) -> StreamingResponse:
    def stream():
        while True:
            job = _get_job(job_id)
            yield f"data: {json.dumps(job)}\n\n"
            if job.get("status") in {"success", "failed"}:
                break
            time.sleep(0.8)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/edit")
def edit(request: EditRequest) -> dict[str, Any]:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Edit query is required")
    result = run_edit(request.query.strip())
    return {"edit": result, "status": _status_payload()}


@app.post("/api/revert")
def revert(request: RevertRequest) -> dict[str, Any]:
    restored = StateManager().revert(request.version)
    return {"revert": restored, "status": _status_payload()}


@app.get("/api/history")
def history() -> dict[str, Any]:
    return {"history": StateManager().history()}


@app.get("/api/download/final-video")
def download_final_video() -> FileResponse:
    final_video = OUTPUT_DIR / "final_output.mp4"
    if not final_video.exists():
        raise HTTPException(status_code=404, detail="final_output.mp4 not found")
    return FileResponse(final_video, media_type="video/mp4", filename="final_output.mp4")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=True)
