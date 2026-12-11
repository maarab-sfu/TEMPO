"""Long-video object history: who left an object, how long it stayed, who took it."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import threading
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter()
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "object_history"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.(?:jpg|json)$")

_segmenter = None
_segmenter_lock = threading.Lock()
_jobs: dict = {}
_jobs_lock = threading.Lock()


class Selection(BaseModel):
    t: float = Field(ge=0)
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)


class HistoryBody(BaseModel):
    object_phrase: str = Field(min_length=1, max_length=120)
    question: str = Field(default="", max_length=500)
    instance: int | None = Field(default=None, ge=1)
    selection: Selection | None = None
    describe_people: bool = False
    sample_seconds: float = Field(default=1.0, ge=0.25, le=5.0)


def get_segmenter():
    global _segmenter
    with _segmenter_lock:
        if _segmenter is None:
            from src.object_history.segmenter import Sam31Segmenter

            _segmenter = Sam31Segmenter()
        return _segmenter


def _set(job_id, **fields):
    with _jobs_lock:
        _jobs[job_id].update(fields)


def _describer():
    """Reuse the main pipeline's VLM so Qwen is loaded at most once."""
    from src.api.main import get_pipeline
    from src.object_history.pipeline import describe_with_vlm
    from src.reasoning.vlm import VisionLanguageModel

    pipeline = get_pipeline()
    if pipeline.vlm is None:
        pipeline.vlm = VisionLanguageModel()
    return describe_with_vlm(pipeline.vlm)


def _run(job_id, video_path, body):
    from src.api.main import _query_lock
    from src.object_history.pipeline import HistoryRequest, run_history

    selection = None
    if body.selection is not None:
        s = body.selection
        if s.x2 <= s.x1 or s.y2 <= s.y1:
            _set(job_id, status="failed", error="The selected box is empty.")
            return
        selection = (s.t, s.x1, s.y1, s.x2, s.y2)
    request = HistoryRequest(
        video=video_path, object_phrase=body.object_phrase, question=body.question, instance=body.instance,
        selection=selection, cache_dir=CACHE, sample_seconds=body.sample_seconds,
        describe_people=body.describe_people,
    )

    def progress(stage, fraction, message):
        _set(job_id, stage=stage, progress=round(float(fraction), 3), message=message)

    _set(job_id, status="waiting", message="Waiting for the GPU")
    try:
        with _query_lock:
            _set(job_id, status="running", message="Loading the segmentation model")
            describer = _describer() if body.describe_people else None
            result = run_history(request, progress=progress, segmenter=get_segmenter(), describer=describer)
        _set(job_id, status="done", stage="done", progress=1.0, message="Done", result=result,
             run_dir=result["run_dir"], finished_at=datetime.now(timezone.utc).isoformat())
    except (ValueError, FileNotFoundError, OSError) as exc:
        _set(job_id, status="failed", error=str(exc))
    except Exception as exc:  # surface model/runtime failures to the client
        _set(job_id, status="failed", error=f"Object history failed: {exc}")


@router.post("/api/videos/{video_id}/object-history", status_code=202)
def start_object_history(video_id: str, body: HistoryBody):
    from src.api.object_query import video_source

    try:
        video_path = video_source(video_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    job_id = uuid.uuid4().hex[:12]
    job = {"job_id": job_id, "video_id": video_id, "status": "queued", "stage": "queued", "progress": 0.0,
           "message": "Queued", "error": None, "result": None,
           "created_at": datetime.now(timezone.utc).isoformat()}
    with _jobs_lock:
        _jobs[job_id] = job
    threading.Thread(target=_run, args=(job_id, video_path, body), daemon=True).start()
    return {k: v for k, v in job.items() if k != "result"}


def _job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


@router.get("/api/object-history/jobs/{job_id}")
def object_history_status(job_id: str):
    job = _job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    job.pop("run_dir", None)
    return job


@router.get("/api/object-history/jobs/{job_id}/files/{name}")
def object_history_file(job_id: str, name: str):
    job = _job(job_id)
    if job is None or not job.get("run_dir"):
        raise HTTPException(status_code=404, detail="Job not found or not finished")
    if not SAFE_NAME.match(name):
        raise HTTPException(status_code=400, detail="Invalid file name")
    path = Path(job["run_dir"]) / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    media = "image/jpeg" if name.endswith(".jpg") else "application/json"
    return FileResponse(path, media_type=media)
