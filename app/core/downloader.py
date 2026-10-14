from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/153.0.0.0 Safari/537.36"
)


def _common_options():
    return {
        "http_headers": {
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
            "Referer": "https://www.youtube.com/",
        },
        "retries": 5,
        "fragment_retries": 5,
        "file_access_retries": 3,
        "socket_timeout": 60,
        "force_ipv4": True,
        "noplaylist": True,
        "restrictfilenames": True,
    }


def inspect_source(url, out_dir):
    """Read metadata only. No source video is downloaded here."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    options = {
        **_common_options(),
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise RuntimeError("yt-dlp could not read the source URL.")

    return {
        "url": url,
        "id": info.get("id"),
        "title": info.get("title") or info.get("id") or "source",
        "duration": float(info.get("duration") or 0),
    }


def _find_audio(out_dir):
    extensions = {".m4a", ".webm", ".opus", ".mp3", ".aac", ".wav"}
    files = [
        path for path in Path(out_dir).iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return max(files, key=lambda path: path.stat().st_mtime) if files else None


def download_audio(url, out_dir):
    """Download audio only; never download the full source video."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = _find_audio(out_dir)
    if existing:
        return existing

    options = {
        **_common_options(),
        "format": "ba[ext=m4a]/ba/bestaudio/best",
        "outtmpl": str(out_dir / "source_audio.%(ext)s"),
        "quiet": False,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        prepared = Path(ydl.prepare_filename(info))

    for candidate in (
        prepared,
        prepared.with_suffix(".m4a"),
        prepared.with_suffix(".webm"),
        prepared.with_suffix(".opus"),
        prepared.with_suffix(".mp3"),
    ):
        if candidate.exists():
            return candidate

    existing = _find_audio(out_dir)
    if existing:
        return existing

    raise FileNotFoundError("Audio download finished but no audio file was found.")


def _find_segment(base):
    preferred = [
        base.with_suffix(".mp4"),
        base.with_suffix(".mkv"),
        base.with_suffix(".webm"),
        base.with_suffix(".mov"),
    ]
    for path in preferred:
        if path.exists() and path.stat().st_size > 10000:
            return path

    matches = sorted(
        base.parent.glob(f"{base.name}.*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in matches:
        if path.is_file() and path.stat().st_size > 10000:
            return path
    return None


def download_segment(url, start, end, out_dir, index):
    """Download only the requested video time range."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = max(0.0, float(start))
    end = max(start + 0.5, float(end))
    base = out_dir / f"segment_{index:02d}"

    existing = _find_segment(base)
    if existing:
        return existing

    options = {
        **_common_options(),
        "format": "bv*[height<=720]+ba/b[height<=720]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(base) + ".%(ext)s",
        "download_ranges": download_range_func(None, [(start, end)]),
        "force_keyframes_at_cuts": True,
        "quiet": False,
        "no_warnings": False,
        "postprocessors": [],
        "external_downloader_args": {
            "ffmpeg": ["-http_seekable", "1"],
        },
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([url])

    result = _find_segment(base)
    if result:
        return result

    raise FileNotFoundError(
        f"No segment was produced for {start:.2f}s -> {end:.2f}s."
    )


def download_full_source(url, out_dir, progress_hook=None):
    """Download the complete source video at highest available quality."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = out_dir / "source_full"
    existing = _find_segment(base)
    if existing:
        return existing

    def hook(d):
        if progress_hook and d.get('status') == 'downloading':
            percent = d.get('_percent_str', '').strip()
            speed = d.get('_speed_str', '').strip()
            eta = d.get('_eta_str', '').strip()
            progress_hook(f"Downloading full source: {percent} at {speed}, ETA {eta}")

    options = {
        **_common_options(),
        "format": "bv*[height<=2160]+ba/b[height<=2160]/bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(base) + ".%(ext)s",
        "quiet": False,
        "no_warnings": False,
        "postprocessors": [],
        "progress_hooks": [hook] if progress_hook else [],
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([url])

    result = _find_segment(base)
    if result:
        return result

    raise FileNotFoundError("Full source download finished but no video file was found.")
