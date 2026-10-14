import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import subprocess
import tempfile

from app.core.render import render_clip
from app.core.selector import _fallback
from app.core.utils import extract_json
from app.core.edit_plan import build_edit_plan


def test_json_parser():
    result = extract_json('```json\n{"clips": [{"start": 1, "end": 30}]}\n```')
    assert result["clips"][0]["start"] == 1


def test_fallback():
    segments = []
    for index in range(20):
        text = (
            "The truth is this is the important part because "
            if index == 3
            else "This is ordinary transcript content "
        ) + "with enough words to make a candidate segment."
        segments.append({
            "start": index * 5.0,
            "end": index * 5.0 + 4.8,
            "text": text,
        })

    result = _fallback(segments)
    assert result
    assert all(item["end"] > item["start"] for item in result)


def test_build_edit_plan():
    # Test relative segments matching absolute candidate (the bug we fixed)
    candidate = {"start": 100.0, "end": 115.0, "hook": "The biggest secret revealed", "reason": "High interest"}
    local_segments = [
        {
            "start": 0.0,
            "end": 5.0,
            "text": "The biggest secret revealed right now.",
            "words": [
                {"start": 0.0, "end": 0.8, "word": "The"},
                {"start": 0.8, "end": 1.6, "word": "biggest"},
                {"start": 1.6, "end": 2.4, "word": "secret"},
                {"start": 2.4, "end": 3.5, "word": "revealed"},
            ]
        },
        {
            "start": 5.0,
            "end": 15.0,
            "text": "This changed everything we knew before.",
            "words": [
                {"start": 5.0, "end": 7.0, "word": "This"},
                {"start": 7.0, "end": 9.0, "word": "changed"},
            ]
        }
    ]
    plan = build_edit_plan(local_segments, candidate)
    assert plan
    assert plan.get("hook")
    assert plan["hook"].get("text")
    # Verify emphasis words were detected
    assert isinstance(plan.get("emphasis"), list)


def test_render():
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        source = temp / "source.mp4"
        output = temp / "clip.mp4"

        subprocess.run([
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-t", "4",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            str(source),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        segments = [{
            "start": 0,
            "end": 4,
            "text": "This is a test caption with important words.",
            "words": [
                {"start": 0, "end": 0.7, "word": "This"},
                {"start": 0.7, "end": 1.2, "word": "is"},
                {"start": 1.2, "end": 1.7, "word": "a"},
                {"start": 1.7, "end": 2.4, "word": "test"},
                {"start": 2.4, "end": 3.0, "word": "caption"},
                {"start": 3.0, "end": 3.7, "word": "with"},
                {"start": 3.7, "end": 4.0, "word": "important"},
            ],
        }]

        # Test render with kwargs compatibility (including input_path alias)
        render_clip(
            source=source,
            segments=segments,
            clip={"start": 0, "end": 4},
            out_path=output,
            hook="TEST HOOK",
            visual_hook="Visual test",
            visual={"reaction_score": 8},
            input_path=source,  # Ensure input_path doesn't raise unexpected keyword argument
        )

        assert output.exists()
        assert output.stat().st_size > 10000

        probe = subprocess.run([
            "ffprobe", "-v", "error",
            "-show_entries", "stream=width,height",
            "-of", "csv=p=0",
            str(output),
        ], capture_output=True, text=True, check=True)

        assert "1080,1920" in probe.stdout
        assert not output.with_suffix(".ass").exists()


if __name__ == "__main__":
    test_json_parser()
    test_fallback()
    test_build_edit_plan()
    test_render()
    print("ALL CORE TESTS PASSED")
