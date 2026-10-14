"""Low-download remote vision helpers for AIClipAgent.

Resolves a source stream once and asks ffmpeg for a handful of JPEG frames for
candidate analysis. It deliberately does not download or H.264-encode the
whole candidate segment.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yt_dlp



def _pick_video(info: dict[str, Any]) -> dict[str, Any]:
    formats = [f for f in info.get("formats", []) if f.get("vcodec") not in (None, "none") and f.get("url")]
    if not formats:
        raise RuntimeError("No direct video stream was returned by yt-dlp")
    # Prefer H264/AVC MP4 when available, then resolution, then fps.
    def score(f: dict[str, Any]):
        codec = (f.get("vcodec") or "").lower()
        ext = (f.get("ext") or "").lower()
        avc = 1 if codec.startswith("avc1") else 0
        mp4 = 1 if ext == "mp4" else 0
        height = int(f.get("height") or 0)
        fps = float(f.get("fps") or 0)
        return (avc, mp4, min(height, 2160), fps)
    return max(formats, key=score)


def resolve_video_stream(source_url: str) -> dict[str, Any]:
    """Always fetch a *fresh* direct CDN URL from yt-dlp.

    YouTube CDN stream URLs expire within a few minutes.  Caching them
    causes HTTP 403 errors during rendering.  We do NOT cache stream URLs.
    """
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "extract_flat": False,
        # Prefer progressive H264/AVC so FFmpeg can byte-range seek cleanly
        "format": "bv*[vcodec^=avc1][height<=1080]+ba/bv*[height<=1080]+ba/b[height<=1080]/b",
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source_url, download=False)
    fmt = _pick_video(info)
    result = {
        "source_url": source_url,
        "url": fmt["url"],
        "width": fmt.get("width"),
        "height": fmt.get("height"),
        "fps": fmt.get("fps"),
        "ext": fmt.get("ext"),
        "http_headers": fmt.get("http_headers") or info.get("http_headers") or {},
        "title": info.get("title"),
        "duration": info.get("duration"),
        "format_id": fmt.get("format_id"),
    }
    return result


def _ffmpeg_headers(headers: dict[str, str]) -> str | None:
    if not headers:
        return None
    return "".join(f"{k}: {v}\r\n" for k, v in headers.items())


def extract_remote_frames(stream: dict[str, Any], start: float, end: float,
                          count: int = 12, max_side: int = 960) -> list[str]:
    """Extract JPEGs directly from the remote stream with smart temporal sampling.

    Uses stratified sampling: more frames at start/end (hook/payoff), distributed in middle.
    ffmpeg performs HTTP range reads/seek where the source permits it. No full
    candidate MP4 is written to disk.
    """
    start = max(0.0, float(start))
    end = max(start + 0.25, float(end))
    duration = max(0.5, end - start)
    
    # 6 to 10 frames is ideal for fast vision inference
    count = max(4, min(int(count), 10))

    tmp = Path(tempfile.mkdtemp(prefix="aiclip_remote_"))
    out = str(tmp / "frame_%02d.jpg")
    vf = f"scale='min({max_side},iw)':'-2'"
    headers = _ffmpeg_headers(stream.get("http_headers") or {})

    # Calculate relative sampling times within the segment (0.0 to duration)
    rel_times = [
        min(0.5, duration * 0.1),
        max(0.1, duration - min(0.5, duration * 0.1))
    ]
    rem = count - len(rel_times)
    for i in range(rem):
        rel_times.append(duration * ((i + 1) / (rem + 1)))
    rel_times.sort()

    seek_start = max(0.0, start - 1.0)
    # The timestamps after input seek (since -ss resets presentation time t to 0)
    t_after_seek = [t + (start - seek_start) for t in rel_times]
    select_expr = "+".join([f"gte(t,{t:.3f})*lte(t,{t+0.15:.3f})" for t in t_after_seek])

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{seek_start:.3f}", "-t", f"{duration + 2.0:.3f}",
    ]
    if headers:
        cmd.extend(["-headers", headers])
    cmd.extend([
        "-i", stream["url"],
        "-vf", f"select='{select_expr}',{vf}",
        "-vsync", "vfr", "-q:v", "3", out,
        "-frames:v", str(count),
    ])

    subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    frames = sorted(str(p) for p in tmp.glob("frame_*.jpg"))

    # If select filter didn't produce enough frames, run the fps fallback immediately
    if len(frames) < 2:
        fps = count / max(1.0, duration)
        cmd2 = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        ]
        if headers:
            cmd2.extend(["-headers", headers])
        cmd2.extend([
            "-i", stream["url"],
            "-vf", f"fps={fps:.4f},{vf}",
            "-frames:v", str(count), "-q:v", "3", out,
        ])
        subprocess.run(cmd2, capture_output=True, text=True, timeout=60)
        frames = sorted(str(p) for p in tmp.glob("frame_*.jpg"))

    return frames[:count]


def cleanup_frames(paths: list[str]) -> None:
    parents = set()
    for p in paths:
        try:
            path = Path(p)
            parents.add(path.parent)
            path.unlink(missing_ok=True)
        except OSError:
            pass
    for parent in parents:
        try:
            parent.rmdir()
        except OSError:
            pass
