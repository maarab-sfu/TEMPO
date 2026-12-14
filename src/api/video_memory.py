"""Ask anything about a video: people, scenes or objects, answered from its memory.

The memory (people tracks, descriptions, scene notes, summaries) is built once per video,
right after upload, or on request for videos uploaded earlier.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import re
import threading
import time
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter()
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "video_memory"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.(?:jpg|json)$")

_builds: dict = {}
_jobs: dict = {}
_lock = threading.Lock()


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    person_id: int | None = Field(default=None, ge=1)  # "not this one": tell the story of this person instead
    last_person_id: int | None = Field(default=None, ge=1)  # who "he" or "she" refers to


def _now():
    return datetime.now(timezone.utc).isoformat()


def _video(video_id):
    from src.api.object_query import video_source

    try:
        return video_source(video_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@lru_cache(maxsize=1)
def get_actions():
    from src.video_memory.build import _default_actions

    return _default_actions()


def models():
    """Share the API's models: SAM 3.1 with object history, CLIP and Qwen with the RAG pipeline."""
    from src.api.main import get_pipeline
    from src.api.object_history import get_segmenter
    from src.video_memory.build import Models

    def vlm():
        from src.reasoning.vlm import VisionLanguageModel

        pipeline = get_pipeline()
        if pipeline.vlm is None:
            pipeline.vlm = VisionLanguageModel()
        return pipeline.vlm

    return Models(segmenter=get_segmenter, vlm=vlm, clip=lambda: get_pipeline().encoder, actions=get_actions)


def memory_state(video_id, video_path):
    from src.video_memory.build import count_people, load_memory, memory_folder

    with _lock:
        build = dict(_builds.get(video_id) or {})
    if build.get("status") in {"queued", "building", "failed"}:
        return build
    memory = load_memory(memory_folder(video_path, CACHE))
    if memory is None:
        return {"status": "missing", "message": "Not indexed for people and scenes yet."}
    return {"status": "ready", "people": count_people(memory["people"]), "scenes": len(memory["scenes"]),
            "duration": memory["duration"], "summary": memory.get("summary"),
            "minutes": memory.get("minutes", []), "timings": memory.get("timings")}


def build(video_id, video_path):
    """Build the memory (blocking). Safe to call twice: the second call waits for the first."""
    from src.api.main import _query_lock
    from src.video_memory.build import build_memory

    with _lock:
        current = _builds.get(video_id)
        if current and current["status"] in {"queued", "building"}:
            return
        _builds[video_id] = {"status": "queued", "stage": "queued", "progress": 0.0,
                             "message": "Waiting for the GPU", "started_at": _now()}

    def progress(stage, fraction, message):
        with _lock:
            _builds[video_id].update(status="building", stage=stage, progress=round(float(fraction), 3),
                                     message=message)

    try:
        with _query_lock:
            build_memory(video_path, CACHE, models=models(), progress=progress)
        with _lock:
            _builds.pop(video_id, None)
    except Exception as exc:  # reported through the status endpoint
        with _lock:
            _builds[video_id].update(status="failed", error=f"Video memory failed: {exc}")


def start_build(video_id, video_path):
    state = memory_state(video_id, video_path)
    if state["status"] in {"missing", "failed"}:
        with _lock:
            _builds.pop(video_id, None)
        threading.Thread(target=build, args=(video_id, video_path), daemon=True).start()
        state = {"status": "queued", "message": "Waiting for the GPU"}
    return state


@router.get("/api/videos/{video_id}/memory")
def get_memory(video_id: str):
    return memory_state(video_id, _video(video_id))


@router.post("/api/videos/{video_id}/memory", status_code=202)
def post_memory(video_id: str):
    return start_build(video_id, _video(video_id))


def _set(job_id, **fields):
    with _lock:
        _jobs[job_id].update(fields)


def _answer_object(job_id, video_path, phrase, question):
    from src.api.main import _query_lock
    from src.api.object_history import CACHE as HISTORY_CACHE, get_segmenter
    from src.object_history.pipeline import HistoryRequest, run_history

    def progress(stage, fraction, message):
        _set(job_id, stage=stage, progress=round(float(fraction), 3), message=message)

    request = HistoryRequest(video=video_path, object_phrase=phrase, question=question, cache_dir=HISTORY_CACHE,
                             describe_people=False)
    with _query_lock:
        return run_history(request, progress=progress, segmenter=get_segmenter())


def _run(job_id, video_id, video_path, body):
    from src.api.main import _query_lock
    from src.video_memory import ask as asking
    from src.video_memory.build import memory_folder

    try:
        state = start_build(video_id, video_path)
        while state["status"] != "ready":
            if state["status"] == "failed":
                raise RuntimeError(state.get("error") or "The video memory could not be built.")
            percent = f" ({100 * state.get('progress', 0):.0f}%)" if state.get("progress") else ""
            _set(job_id, status="indexing", message=f"Indexing people and scenes first: "
                                                   f"{state.get('message', '')}{percent}")
            time.sleep(2)
            state = memory_state(video_id, video_path)
        _set(job_id, status="waiting", message="Waiting for the GPU")
        folder = memory_folder(video_path, CACHE)

        def object_runner(phrase, question):
            _set(job_id, status="running", message=f"Following the {phrase} through the video")
            return _answer_object(job_id, video_path, phrase, question)

        with _query_lock:
            _set(job_id, status="running", message="Thinking")
            if body.person_id is not None:
                result = asking.ask_about_person(folder, body.question, body.person_id, models())
            else:
                kind, _ = asking.route(body.question)
                if kind == "object":
                    result = None
                else:
                    result = asking.ask(folder, body.question, models(), last_person=body.last_person_id)
        if result is None:  # object questions take the lock themselves
            result = asking.ask(folder, body.question, models(), object_runner=object_runner)
        _set(job_id, status="done", message="Done", result=result, run_dir=result.get("run_dir"),
             finished_at=_now())
    except (ValueError, FileNotFoundError, OSError) as exc:
        _set(job_id, status="failed", error=str(exc))
    except Exception as exc:
        _set(job_id, status="failed", error=f"Answering failed: {exc}")


@router.post("/api/videos/{video_id}/ask", status_code=202)
def ask_video(video_id: str, body: AskBody):
    video_path = _video(video_id)
    job_id = uuid.uuid4().hex[:12]
    job = {"job_id": job_id, "video_id": video_id, "status": "queued", "message": "Queued", "error": None,
           "result": None, "created_at": _now()}
    with _lock:
        _jobs[job_id] = job
    threading.Thread(target=_run, args=(job_id, video_id, video_path, body), daemon=True).start()
    return {k: v for k, v in job.items() if k != "result"}


def _job(job_id):
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


@router.get("/api/ask/jobs/{job_id}")
def ask_status(job_id: str):
    job = _job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    job.pop("run_dir", None)
    if job.get("result"):
        job["result"] = {k: v for k, v in job["result"].items() if k != "run_dir"}
    return job


@router.get("/api/ask/jobs/{job_id}/files/{name}")
def ask_file(job_id: str, name: str):
    job = _job(job_id)
    if job is None or not job.get("run_dir"):
        raise HTTPException(status_code=404, detail="Job not found or not finished")
    if not SAFE_NAME.match(name):
        raise HTTPException(status_code=400, detail="Invalid file name")
    path = Path(job["run_dir"]) / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="image/jpeg" if name.endswith(".jpg") else "application/json")
