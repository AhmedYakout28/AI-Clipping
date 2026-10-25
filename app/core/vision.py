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
        "visual_score": 6.5,
        "movement_score": 6.0,
        "reaction_score": 6.0,
        "energy_score": 6.0,
        "visual_hook_score": 6.0,
        "visual_hook": "",
        "layout": "center",
        "speaker_x": 0.5,
        "speaker_count": 1,
        "content_type": "talking_head",
        "content_type_confidence": 0.60,
        "notes": note,
    }


def analyze_candidate(video, start, end, out_dir):
    if not VISION_ENABLED:
        return _default_result("Vision disabled")

    frames = extract_frames(video, start, end, out_dir)
    return analyze_frames(frames, out_dir)


def analyze_frames(frames, out_dir):
    """Analyze sampled frames with Qwen-VL for visual scores and speaker coordinates."""
    if not VISION_ENABLED:
        return _default_result("Vision disabled")

    if not frames:
        return _default_result("No frames provided")

    images = [
        base64.b64encode(Path(path).read_bytes()).decode("ascii")
        for path in frames[:2]  # Cap at 2 frames to stay well within 4096 context window
    ]

    prompt = """Analyze these candidate frames from a short-form video clip (OpusClip AI Director mode).
Evaluate visual virality, speaker engagement, content classification, and facial/body framing.

EVALUATION CRITERIA:
1. visual_score (1-10): Overall visual appeal, sharpness, camera angle, and professional lighting.
2. movement_score (1-10): Physical gestures, kinetic energy, or dynamic camera motion.
3. reaction_score (1-10): Facial expression intensity (shock, excitement, laughter, intense focus).
4. energy_score (1-10): Charisma and visual presence of the speaker.
5. speaker_x (0.0-1.0): Exact horizontal center of the main speaking person's head/face (0.1=far left, 0.5=dead center, 0.9=far right).
6. visual_hook: A catchy 3-5 word phrase describing the visual highlight if applicable.
7. layout: "center", "left", or "right" based on speaker position.
8. content_type: "talking_head", "podcast", "gaming_or_screen", or "broll_scenic".
9. speaker_count (int): Number of visible talking individuals (1, 2, 3+).
10. content_type_confidence (0.1-1.0): Confidence score.

Return ONLY a JSON object:
{
  "visual_score": 8.5,
  "movement_score": 7.5,
  "reaction_score": 8.0,
  "energy_score": 8.0,
  "speaker_x": 0.50,
  "visual_hook": "Shocking Reaction",
  "layout": "center",
  "content_type": "talking_head",
  "speaker_count": 1,
  "content_type_confidence": 0.90
}"""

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
                "think": False,
                "options": {"temperature": 0.2, "num_predict": 250},
            },
            timeout=75,
        )
        response.raise_for_status()

        raw = response.json().get("message", {}).get("content", "")
        try:
            result = extract_json(raw)
        except Exception:
            result = {}

        if not isinstance(result, dict) or not result:
            return _default_result("Vision baseline applied")

        cleaned = _default_result("Vision analyzed successfully")
        for key in (
            "visual_score",
            "movement_score",
            "reaction_score",
            "energy_score",
            "visual_hook_score",
        ):
            try:
                val = float(result.get(key, 7.0))
                cleaned[key] = max(1.0, min(10.0, val))
            except Exception:
                cleaned[key] = 7.0

        try:
            sx = float(result.get("speaker_x", 0.5))
            cleaned["speaker_x"] = max(0.1, min(0.9, sx))
        except Exception:
            cleaned["speaker_x"] = 0.5

        cleaned["visual_hook"] = str(result.get("visual_hook", "")).strip()
        cleaned["layout"] = result.get("layout", "center") if result.get("layout") in {"center", "left", "right"} else "center"
        cleaned["content_type"] = (
            result.get("content_type", "talking_head")
            if result.get("content_type") in {"talking_head", "podcast", "gaming_or_screen", "broll_scenic"}
            else "talking_head"
        )
        try:
            sc = int(result.get("speaker_count", 1))
            cleaned["speaker_count"] = max(0, min(10, sc))
        except Exception:
            cleaned["speaker_count"] = 1
        try:
            cc = float(result.get("content_type_confidence", 0.75))
            cleaned["content_type_confidence"] = max(0.1, min(1.0, cc))
        except Exception:
            cleaned["content_type_confidence"] = 0.75
        return cleaned

    except Exception as exc:
        print(f"[VISION NOTICE] Vision inference notice ({exc}), applying visual baseline.")
        return _default_result(f"Vision baseline: {exc}")



def analyze_visuals(video, clip, out_dir):
    return analyze_candidate(
        video,
        float(clip["start"]),
        float(clip["end"]),
        out_dir,
    )
