from pathlib import Path
import json
import shutil
import sys
import threading
import uuid

if sys.platform == "win32":
    import io
    if hasattr(sys.stdout, "buffer") and getattr(sys.stdout, "encoding", "").lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    if hasattr(sys.stderr, "buffer") and getattr(sys.stderr, "encoding", "").lower() != "utf-8":
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from .core.config import (
    DOWNLOADS,
    OLLAMA_TEXT_MODEL,
    OLLAMA_URL,
    OLLAMA_VISION_MODEL,
    OUTPUTS,
    VISION_ENABLED,
    WHISPER_MODEL,
)
from .core.pipeline import Pipeline
from .core.settings import resolve_settings
from .core.utils import tool_exists


app = FastAPI(title="AIClipAgent", version="1.1.0")
BASE = Path(__file__).parent

OUTPUTS.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS)), name="outputs")

jobs = {}
jobs_lock = threading.Lock()


class JobIn(BaseModel):
    url: str
    settings: dict | None = None
    query: str | None = None


def _set_status(job_id, **updates):
    with jobs_lock:
        jobs.setdefault(job_id, {"job_id": job_id})
        jobs[job_id].update(updates)


def _run_job(job_id, worker):
    try:
        _set_status(job_id, status="running", message="Starting...")
        result = worker(
            lambda message: _set_status(
                job_id,
                status="running",
                message=message,
            )
        )
        payload = dict(result or {})
        payload.pop("job_id", None)
        _set_status(job_id, status="done", message="DONE", **payload)
    except Exception as exc:
        _set_status(job_id, status="error", message=str(exc))


def _run_url(job_id, url, settings=None, query=None):
    pipeline = Pipeline(job_id)
    _run_job(job_id, lambda progress: pipeline.run(url, progress, settings=settings, query=query))


def _run_file(job_id, source, settings=None, query=None):
    pipeline = Pipeline(job_id)
    _run_job(job_id, lambda progress: pipeline.run_local(source, progress, settings=settings, query=query))


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    ollama = False
    try:
        import requests
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        ollama = response.ok
    except Exception:
        pass

    return {
        "ok": True,
        "ffmpeg": tool_exists("ffmpeg"),
        "ffprobe": tool_exists("ffprobe"),
        "ollama": ollama,
        "text_model": OLLAMA_TEXT_MODEL,
        "vision_model": OLLAMA_VISION_MODEL,
        "whisper_model": WHISPER_MODEL,
        "vision_enabled": VISION_ENABLED,
    }


@app.get("/api/settings")
def get_settings():
    from .core.settings import resolve_settings
    return resolve_settings()


@app.post("/api/settings")
def update_settings(data: dict):
    from .core.config import DEFAULT_SETTINGS
    from .core.settings import resolve_settings
    validated = resolve_settings({k: v for k, v in data.items() if v is not None})
    DEFAULT_SETTINGS.update(validated)
    return validated


@app.post("/api/jobs")
def create_job(data: JobIn, bg: BackgroundTasks):
    url = data.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "Enter a valid http/https video URL.")

    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "message": "Queued",
        }

    bg.add_task(_run_url, job_id, url, data.settings, data.query)
    return jobs[job_id]


@app.post("/api/jobs/upload")
async def upload_job(
    bg: BackgroundTasks,
    file: UploadFile = File(...),
    query: str = Form(None),
    settings: str | None = Form(None),
):
    allowed = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
    filename = file.filename or "upload.mp4"
    extension = Path(filename).suffix.lower()

    if extension not in allowed:
        raise HTTPException(400, "Unsupported video format.")

    # Parse and validate settings BEFORE creating downloads/<job_id>/ or writing
    # the uploaded file to disk, so a 400 leaves no artifacts behind.
    parsed_settings = None
    if isinstance(settings, str) and settings.strip():
        try:
            parsed = json.loads(settings)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"Invalid settings JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(400, "settings must be a JSON object.")
        try:
            parsed_settings = resolve_settings(parsed)
        except ValidationError as exc:
            raise HTTPException(400, f"Invalid settings: {exc}") from exc

    job_id = uuid.uuid4().hex[:12]
    source = DOWNLOADS / job_id / f"source{extension}"
    source.parent.mkdir(parents=True, exist_ok=True)

    with source.open("wb") as target:
        shutil.copyfileobj(file.file, target)

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "message": "Uploaded. Queued for processing.",
        }

    bg.add_task(_run_file, job_id, source, parsed_settings, query)
    return jobs[job_id]


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    with jobs_lock:
        item = jobs.get(job_id)
        if item is None:
            raise HTTPException(404, "Job not found")
        return dict(item)
