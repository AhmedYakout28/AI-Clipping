"""One-command, local-only render smoke test with visual and probe evidence.

It creates synthetic sources only; it never downloads user media.  Use a real
user-provided video for the separate A10 acceptance package.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.render import render_clip
from contact_sheet import create_contact_sheet


ASPECTS = {
    '16x9': (1920, 1080),
    '4x3': (1440, 1080),
    '9x16': (1080, 1920),
    '21x9': (2100, 900),
}


def _probe(path: Path) -> dict:
    result = subprocess.run([
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=codec_type,width,height',
        '-of', 'json', str(path),
    ], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def _source(path: Path, width: int, height: int) -> None:
    subprocess.run([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'lavfi', '-i', f'testsrc2=size={width}x{height}:rate=30',
        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000', '-t', '4',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(path),
    ], check=True)


def run(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    clips, records = [], []
    segments = [{
        'start': 0, 'end': 4, 'text': 'A clear caption اختبار عربي',
        'words': [
            {'start': 0, 'end': .55, 'word': 'A'}, {'start': .55, 'end': 1.1, 'word': 'clear'},
            {'start': 1.1, 'end': 1.7, 'word': 'caption'}, {'start': 1.7, 'end': 2.5, 'word': 'اختبار'},
            {'start': 2.5, 'end': 3.3, 'word': 'عربي'},
        ],
    }]
    for name, (width, height) in ASPECTS.items():
        source = output_dir / f'source_{name}.mp4'
        rendered = output_dir / f'clip_{name}.mp4'
        _source(source, width, height)
        render_started = time.monotonic()
        render_clip(
            source=source, segments=segments, clip={'start': 0, 'end': 4}, out_path=rendered,
            hook='A short yellow hook', settings={'caption_position': 'under_video'},
        )
        clips.append(rendered)
        records.append({
            'aspect': name, 'source_size': [width, height], 'file': rendered.name,
            'ffprobe': _probe(rendered),
            'timings': {'render_seconds': round(time.monotonic() - render_started, 3)},
            'render_status': 'success', 'warnings': [],
        })
    sheet = create_contact_sheet(clips, output_dir / 'contact_sheet.jpg')
    manifest = {
        'kind': 'synthetic_render_smoke', 'clips': records, 'contact_sheet': sheet.name,
        'timings': {'total_seconds': round(time.monotonic() - started, 3)}, 'warnings': [],
    }
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    target = args.out or ROOT / 'eval' / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    manifest = run(target)
    print(target / 'manifest.json')
    print(json.dumps(manifest['timings']))


if __name__ == '__main__':
    main()
