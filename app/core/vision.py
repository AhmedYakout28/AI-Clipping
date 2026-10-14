import base64
from pathlib import Path

import requests

from .config import (
    OLLAMA_URL,
    OLLAMA_VISION_MODEL,
    VISION_ENABLED,
    VISION_FRAMES_PER_CLIP,
)
from .utils import extract_json, run


def extract_frames(video, start, end, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = float(start)
    end = max(start + 0.1, float(end))
    duration = end - start
    count = max(1, VISION_FRAMES_PER_CLIP)

    paths = []
    for index in range(count):
        timestamp = start + duration * ((index + 0.5) / count)
        frame = out_dir / f"frame_{index:02d}.jpg"

        run([
            "ffmpeg", "-y",
            "-ss", f"{timestamp:.3f}",
            "-i", str(video),
            "-frames:v", "1",
            "-vf", "scale=640:-2",
            "-q:v", "5",
            str(frame),
        ], timeout=60)

        if frame.exists():
            paths.append(frame)

    return paths


def _default_result(note=""):
    return {
        "visual_score": 0.0,
        "movement_score": 0.0,
        "reaction_score": 0.0,
        "energy_score": 0.0,
        "visual_hook_score": 0.0,
        "visual_hook": "",
        "layout": "center",
        "notes": note,
    }


def analyze_candidate(video, start, end, out_dir):
    if not VISION_ENABLED:
        return _default_result("Vision disabled")

    frames = extract_frames(video, start, end, out_dir)
    if not frames:
        return _default_result("No frames extracted")

    images = [
        base64.b64encode(path.read_bytes()).decode("ascii")
        for path in frames
    ]

    prompt = """
Analyze the sampled frames from ONE candidate short-form video clip.
Do not invent facts that are not visible.
Score only what can be judged visually.

Return ONLY JSON with exactly these fields:
{
  "visual_score": 0-10,
  "movement_score": 0-10,
  "reaction_score": 0-10,
  "energy_score": 0-10,
  "visual_hook_score": 0-10,
  "visual_hook": "short phrase only if a useful visual hook is obvious",
  "layout": "center|left|right",
  "notes": "brief editing note"
}
"""

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_VISION_MODEL,
                "messages": [{
                    "role": "user",
                    "content": prompt,
                    "images": images,
                }],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1},
            },
            timeout=180,
        )
        response.raise_for_status()

        raw = response.json().get("message", {}).get("content", "")
        result = extract_json(raw)
        if not isinstance(result, dict):
            return _default_result("Vision returned non-object JSON")

        cleaned = _default_result(result.get("notes", ""))
        for key in (
            "visual_score",
            "movement_score",
            "reaction_score",
            "energy_score",
            "visual_hook_score",
        ):
            try:
                cleaned[key] = max(0.0, min(10.0, float(result.get(key, 0))))
            except Exception:
                pass

        cleaned["visual_hook"] = str(result.get("visual_hook", "")).strip()
        cleaned["layout"] = result.get("layout", "center") if result.get("layout") in {"center", "left", "right"} else "center"
        return cleaned

    except Exception as exc:
        return _default_result(f"Vision unavailable: {exc}")


def analyze_frames(frames, out_dir):
    """Analyze pre-extracted frames (e.g., from remote_vision)."""
    if not VISION_ENABLED:
        return _default_result("Vision disabled")

    if not frames:
        return _default_result("No frames provided")

    images = [
        base64.b64encode(Path(path).read_bytes()).decode("ascii")
        for path in frames
    ]

    prompt = """
Analyze the sampled frames from ONE candidate short-form video clip.
Do not invent facts that are not visible.
Score only what can be judged visually.

Return ONLY JSON with exactly these fields:
{
  "visual_score": 0-10,
  "movement_score": 0-10,
  "reaction_score": 0-10,
  "energy_score": 0-10,
  "visual_hook_score": 0-10,
  "visual_hook": "short phrase only if a useful visual hook is obvious",
  "layout": "center|left|right",
  "notes": "brief editing note"
}
"""

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_VISION_MODEL,
                "messages": [{
                    "role": "user",
                    "content": prompt,
                    "images": images,
                }],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1},
            },
            timeout=180,
        )
        response.raise_for_status()

        raw = response.json().get("message", {}).get("content", "")
        result = extract_json(raw)
        if not isinstance(result, dict):
            return _default_result("Vision returned non-object JSON")

        cleaned = _default_result(result.get("notes", ""))
        for key in (
            "visual_score",
            "movement_score",
            "reaction_score",
            "energy_score",
            "visual_hook_score",
        ):
            try:
                cleaned[key] = max(0.0, min(10.0, float(result.get(key, 0))))
            except Exception:
                pass

        cleaned["visual_hook"] = str(result.get("visual_hook", "")).strip()
        cleaned["layout"] = result.get("layout", "center") if result.get("layout") in {"center", "left", "right"} else "center"
        return cleaned

    except Exception as exc:
        return _default_result(f"Vision unavailable: {exc}")


def analyze_visuals(video, clip, out_dir):
    return analyze_candidate(
        video,
        float(clip["start"]),
        float(clip["end"]),
        out_dir,
    )
