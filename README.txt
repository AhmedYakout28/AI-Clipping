AIClipAgent - LOW DOWNLOAD VISION REPAIR

Purpose
-------
Stop the Vision stage from doing this for every candidate:
  yt-dlp -> 45s MP4 -> H.264 encode -> Vision

Instead:
  yt-dlp resolve once (metadata only)
  -> reuse one direct video stream URL
  -> FFmpeg extracts 3-5 JPEG frames per candidate
  -> Vision analyzes those frames

This does NOT download the full source video.
It does NOT create a 45-second H.264 file for every candidate.

The included remote_vision.py is intentionally isolated so it can be integrated
with the project's existing Vision/Qwen code without destroying the current
working pipeline.
