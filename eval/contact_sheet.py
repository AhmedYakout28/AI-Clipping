"""Create a visual review sheet from rendered clips without extra dependencies."""
from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path


def _duration(path: Path) -> float:
    result = subprocess.run([
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1', str(path),
    ], capture_output=True, text=True, check=True)
    return max(0.0, float(result.stdout.strip()))


def create_contact_sheet(clips: list[Path], output: Path, columns: int = 3) -> Path:
    clips = [path for path in clips if path.is_file()]
    if not clips:
        raise ValueError('No rendered clips supplied.')
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = max(1, min(columns, len(clips)))
    inputs, filters, labels = [], [], []
    for index, clip in enumerate(clips):
        inputs.extend(['-ss', f'{_duration(clip) / 2:.3f}', '-i', str(clip)])
        filters.append(f'[{index}:v]scale=320:568:force_original_aspect_ratio=decrease,pad=320:568:(ow-iw)/2:(oh-ih)/2:black[v{index}]')
        labels.append(f'[v{index}]')
    rows = math.ceil(len(clips) / columns)
    layout = '|'.join(f'{(index % columns) * 320}_{(index // columns) * 568}' for index in range(len(clips)))
    filters.append(f"{''.join(labels)}xstack=inputs={len(clips)}:layout={layout}:fill=black[sheet]")
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', *inputs,
               '-filter_complex', ';'.join(filters), '-map', '[sheet]', '-frames:v', '1', str(output)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='A clip directory or one MP4 file')
    parser.add_argument('--output', type=Path, default=Path('contact_sheet.jpg'))
    parser.add_argument('--columns', type=int, default=3)
    args = parser.parse_args()
    clips = [args.input] if args.input.is_file() else sorted(args.input.glob('*.mp4'))
    print(create_contact_sheet(clips, args.output, args.columns))


if __name__ == '__main__':
    main()
