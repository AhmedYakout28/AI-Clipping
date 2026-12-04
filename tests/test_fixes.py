import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tempfile
from app.core.render import _make_ass, _build_filter_complex
from app.core.hook import _clean, _fallback
from app.core.pipeline import _text_score, _visual_score, _combined_score
from app.core.downloader import _common_options


def test_hook_cleaning():
    assert _clean("short hook") == ""
    assert _clean("3 to 6 words headline") == ""
    assert _clean("placeholder") == ""
    assert _clean("What happened next changed everything: The Secret Formula Revealed") == "The Secret Formula Revealed"
    assert len(_clean("one two three four five six seven eight nine").split()) <= 6

    fb = _fallback("this is a test transcript of something exciting", {})
    assert fb != ""
    assert "short hook" not in fb.lower()


def test_ass_positioning():
    with tempfile.TemporaryDirectory() as td:
        ass_path = Path(td) / "test.ass"
        segments = [{
            "start": 0.0,
            "end": 3.0,
            "text": "The secret to virality is simple",
            "words": [
                {"start": 0.0, "end": 0.5, "word": "The"},
                {"start": 0.5, "end": 1.0, "word": "secret"},
                {"start": 1.0, "end": 1.5, "word": "to"},
                {"start": 1.5, "end": 2.0, "word": "virality"},
                {"start": 2.0, "end": 2.5, "word": "is"},
                {"start": 2.5, "end": 3.0, "word": "simple"},
            ]
        }]
        settings = {"width": 1080, "height": 1920}
        _make_ass(segments, 0.0, 3.0, ass_path, settings, hook_text="THE SECRET EXPOSED")

        content = ass_path.read_text(encoding="utf-8-sig")

        # 16:9 source on 1080x1920: fg 656..1264, therefore hook/caption positions are derived.
        assert "\\pos(540,522)" in content
        assert "\\c&H0000D4FF&" in content  # #FFD400 in ASS BGR order
        assert "\\fs68" in content
        assert "\\b1" in content
        assert "THE SECRET EXPOSED" in content
        assert "😱" not in content

        # Caption is directly under the calculated foreground video rectangle.
        assert "\\pos(540,1293)" in content
        assert "\\fs52" in content
        assert "\\c&H00FFD700&" in content  # ASS cyan for active word
        assert "\\c&H00FFFFFF&" in content  # ASS white for inactive words
        assert "\\N" in content              # Auto-wrap for >=4 words ensures video boundary fit


def test_foreground_speaker_auto_zoom():
    settings = {"width": 1080, "height": 1920, "zoom": True, "speaker_x": 0.72}
    edit_plan = {
        "zoom_events": [{"time": 1.0, "duration": 2.0, "amount": 1.15, "focus_x": 0.72}],
        "transition": {"enabled": False},
    }
    filter_complex = _build_filter_complex(1080, 1920, "test.ass", edit_plan, settings, 5.0)

    # Must contain crop with speaker focus coordinate (0.720)
    assert "crop=w='iw/1.150':h='ih/1.150':x='(iw-ow)*0.720'" in filter_complex
    # Must NOT contain zoompan on [base]
    assert "zoompan=" not in filter_complex
    # Foreground must be scaled and padded symmetrically
    assert "pad=1080:1920:(ow-iw)/2:(oh-ih)/2" in filter_complex


def test_dynamic_scoring():
    cand = {
        "start": 10.0,
        "end": 40.0,
        "hook_score": 8.0,
        "payoff_score": 7.5,
        "completeness_score": 7.0,
        "emotion_score": 8.5,
        "curiosity_score": 9.0,
    }
    visual = {
        "visual_score": 8.0,
        "movement_score": 7.0,
        "reaction_score": 8.5,
        "energy_score": 7.5,
        "visual_hook_score": 8.0,
        "speaker_x": 0.65,
    }
    t_score = _text_score(cand)
    v_score = _visual_score(visual)
    c_score = _combined_score(cand, visual)

    assert 7.0 <= t_score <= 9.0
    assert 7.0 <= v_score <= 9.0
    assert 7.0 <= c_score <= 9.0
    assert c_score != 4.6
    assert c_score != 0.0


def test_downloader_android_client():
    opts = _common_options()
    assert "extractor_args" in opts
    assert "youtube" in opts["extractor_args"]
    assert "android" in opts["extractor_args"]["youtube"]["player_client"]


def test_extract_json_resilience():
    from app.core.utils import extract_json

    # Test 1: Think blocks stripped
    r1 = extract_json("<think>analyzing 2 frames...</think>{\"visual_score\": 8.5, \"speaker_x\": 0.6}")
    assert r1["visual_score"] == 8.5
    assert r1["speaker_x"] == 0.6

    # Test 2: Trailing comma in JSON handled cleanly
    r2 = extract_json('{"visual_score": 7.0, "speaker_x": 0.5,}')
    assert r2["visual_score"] == 7.0

    # Test 3: Markdown fence with surrounding commentary
    r3 = extract_json("Here is the analysis:\n```json\n{\"visual_score\": 9.2}\n```\nDone.")
    assert r3["visual_score"] == 9.2


def test_score_based_shortlisting():
    from app.core.pipeline import _deduplicate
    from app.core import config

    # 10 mock candidates with different scores
    candidates = [
        {"start": i * 30.0, "end": i * 30.0 + 25.0, "text_score": 4.0 + (i * 0.5)}
        for i in range(10)
    ]
    candidates.sort(key=lambda x: x["text_score"], reverse=True)
    pre_deduped = _deduplicate(candidates)

    high_quality = [c for c in pre_deduped if c.get("text_score", 0) >= config.SCORE_THRESHOLD]
    if len(high_quality) < config.MIN_CLIPS:
        high_quality = pre_deduped[:config.MIN_CLIPS]

    shortlist = high_quality[:config.VISION_CANDIDATES]

    # Verify shortlist is score-based and never blindly 15
    assert len(shortlist) < 15
    assert len(shortlist) >= config.MIN_CLIPS
    assert all(c["text_score"] >= config.SCORE_THRESHOLD for c in shortlist)


def test_caption_layouts_and_hook_contract():
    """Caption and hook positions must follow source geometry for all supported inputs."""
    with tempfile.TemporaryDirectory() as td:
        ass_path = Path(td) / "phase7.ass"
        # 5-word sentence to test wrapping and lead time
        segments = [{
            "start": 1.0,
            "end": 4.0,
            "text": "Never make this huge mistake",
            "words": [
                {"start": 1.0, "end": 1.5, "word": "Never"},
                {"start": 1.5, "end": 2.0, "word": "make"},
                {"start": 2.0, "end": 2.5, "word": "this"},
                {"start": 2.5, "end": 3.0, "word": "huge"},
                {"start": 3.0, "end": 3.8, "word": "mistake"},
            ]
        }]
        settings = {"width": 1080, "height": 1920}
        _make_ass(segments, 0.0, 4.0, ass_path, settings, hook_text="INSANE REVELATION")

        content = ass_path.read_text(encoding="utf-8-sig")

        # 1. Hook is yellow (#FFD400), bold, concise, and does not get emoji by default.
        assert "\\c&H0000D4FF&" in content
        assert "\\fs68" in content
        assert "\\pos(540,522)" in content
        assert "INSANE REVELATION" in content
        assert "😱" not in content

        # 2. Caption positioning is directly below the source rectangle.
        assert "\\pos(540,1293)" in content
        assert "\\fs52" in content

        # 3. Wrapping: 5 words wrapped into 2 lines with \\N
        assert "\\N" in content
        assert "make this\\N" in content or "make\\N" in content
        assert "huge mistake" in content

        # 4. Zero-lag lead time (0.15s): word at 1.0s should start at 0.85s (0:00:00.85)
        assert "0:00:00.85" in content


def test_ass_geometry_for_multiple_source_aspects():
    segments = [{"start": 0, "end": 1, "text": "Hello", "words": [{"start": 0, "end": 1, "word": "Hello"}]}]
    cases = [
        ((1920, 1080), "\\pos(540,1293)"),  # 16:9
        ((1440, 1080), "\\pos(540,1394)"),  # 4:3
        ((1080, 1920), "\\pos(540,1800)"),  # native vertical; clamped to safe zone
        ((2100, 900), "\\pos(540,1220)"),   # 21:9
    ]
    with tempfile.TemporaryDirectory() as td:
        for index, (source_size, expected_position) in enumerate(cases):
            ass_path = Path(td) / f"aspect_{index}.ass"
            _make_ass(segments, 0, 1, ass_path, {"width": 1080, "height": 1920}, "Short yellow hook", source_size=source_size)
            assert expected_position in ass_path.read_text(encoding="utf-8-sig")


def test_timeline_round_trip():
    from app.core.timeline import Timeline, TimelineSpan
    timeline = Timeline([TimelineSpan(10, 15, 0), TimelineSpan(20, 25, 5)])
    assert timeline.original_to_edited(12.5) == 2.5
    assert timeline.original_to_edited(17) is None
    assert timeline.edited_to_original(7.5) == 22.5


def test_vision_failure_resilience():
    cand = {"text_score": 8.4, "start": 0.0, "end": 30.0}
    # When visual is None or failed/timed out, _combined_score must equal text_score directly
    assert _combined_score(cand, None) == 8.4
    assert _combined_score(cand, {"notes": "timed out after 45s", "visual_score": 6.1}) == 8.4
    assert _combined_score(cand, {"notes": "baseline fallback", "visual_score": 6.1}) == 8.4


def test_render_backfill_simulation():
    from app.core.pipeline import _overlap
    primary = [
        {"start": 0.0, "end": 30.0, "combined_score": 8.8},
        {"start": 60.0, "end": 90.0, "combined_score": 8.5},
        {"start": 120.0, "end": 150.0, "combined_score": 8.2},
    ]
    backup = [
        {"start": 65.0, "end": 95.0, "combined_score": 8.0},   # overlaps with failed primary[1]
        {"start": 180.0, "end": 210.0, "combined_score": 7.9}, # clean backup
    ]
    target_count = len(primary)
    rendered = []
    failed_clips = []
    render_queue = list(primary)
    backup_queue = list(backup)

    # Simulate primary[0] succeeds, primary[1] fails, primary[2] succeeds
    while render_queue and len(rendered) < target_count:
        cand = render_queue.pop(0)
        if cand["start"] == 60.0:
            failed_clips.append(cand)
            # Simulate failure and backfill
            while backup_queue:
                b = backup_queue.pop(0)
                if (
                    not any(_overlap(b, r) >= 0.55 for r in rendered)
                    and not any(_overlap(b, q) >= 0.55 for q in render_queue)
                    and not any(_overlap(b, f) >= 0.55 for f in failed_clips)
                ):
                    render_queue.append(b)
                    break
        else:
            rendered.append(cand)

    assert len(rendered) == target_count
    assert rendered[-1]["start"] == 180.0


def test_render_target_count_limits():
    from app.core import config
    from app.core.pipeline import _deduplicate

    # 15 candidates discovered from video
    candidates = [
        {"start": i * 30.0, "end": i * 30.0 + 25.0, "combined_score": 6.5 + (i * 0.2)}
        for i in range(15)
    ]
    vision_deduped = _deduplicate(candidates[:config.VISION_CANDIDATES])

    # Dynamic target formula
    high_tier = [c for c in vision_deduped if c.get("combined_score", 0) >= 7.8]
    target_clip_count = max(config.MIN_CLIPS, min(len(high_tier), config.MAX_CLIPS))
    target_clip_count = min(target_clip_count, len(vision_deduped))

    # Assert strict guarantees:
    # 1. Target count MUST be >= 3 (MIN_CLIPS)
    assert target_clip_count >= 3
    # 2. Target count MUST be <= 5 (MAX_CLIPS)
    assert target_clip_count <= 5
    # 3. Target count MUST NEVER blindly equal 15
    assert target_clip_count != 15


def test_query_based_discovery():
    from app.core.selector import select_candidates
    segments = [
        {"start": 0.0, "end": 20.0, "text": "Ordinary conversation about apples and groceries."},
        {"start": 20.0, "end": 50.0, "text": "This groundbreaking artificial intelligence model changes science forever."},
        {"start": 50.0, "end": 80.0, "text": "We went to the beach and looked at the sand and water."},
    ]
    # Searching for 'artificial intelligence' must rank segment 2 as top candidate
    results = select_candidates(segments, query="artificial intelligence")
    assert results
    assert "artificial intelligence" in results[0]["hook"].lower() or results[0]["start"] >= 15.0


def test_edit_plan_instant_generation():
    from app.core.edit_plan import build_edit_plan
    segments = [{"start": 0.0, "end": 10.0, "text": "Testing hook reuse without network lag."}]
    candidate = {"start": 0.0, "end": 10.0, "hook": "Clean Preserved Hook"}
    # Must immediately reuse candidate hook and not throw or wait on network
    plan = build_edit_plan(segments, candidate)
    assert plan["hook"]["text"] == "Clean Preserved Hook"


def test_video_content_classifier():
    from app.core.classifier import classify_content

    # 1. Talking Head (single speaker)
    res_th = classify_content(
        candidate={"text": "Today I want to share my personal advice on software engineering."},
        visual={"speaker_count": 1, "speaker_x": 0.5},
        title="My Day in the Life as a Developer",
    )
    assert res_th["content_type"] == "talking_head"
    assert res_th["recommended_layout"] == "center"
    assert res_th["content_type_confidence"] >= 0.7

    # 2. Podcast (2 speakers / interview)
    res_pod = classify_content(
        candidate={"text": "So what do you think about AI? Well, I think it changes everything."},
        visual={"speaker_count": 2, "content_type": "podcast"},
        title="The Tech Show Episode 42 - Special Guest Interview",
    )
    assert res_pod["content_type"] == "podcast"
    assert res_pod["recommended_layout"] == "split_screen"
    assert res_pod["speaker_count"] == 2

    # 3. Gaming or Screen recording
    res_game = classify_content(
        candidate={"text": "Watch this insane boss fight in Minecraft speedrun, let's go!"},
        visual={"speaker_count": 1},
        title="Minecraft Speedrun World Record Attempt #4",
    )
    assert res_game["content_type"] == "gaming_or_screen"
    assert res_game["recommended_layout"] == "blur_letterbox"

    # 4. B-roll / Scenic
    res_scenic = classify_content(
        candidate={"text": "Gentle waves crashing on the calm morning beach."},
        visual={"content_type": "broll_scenic", "speaker_count": 0},
        title="4K Relaxing Nature Scenery",
    )
    assert res_scenic["content_type"] == "broll_scenic"
    assert res_scenic["recommended_layout"] == "blur_letterbox"


def test_smart_punch_in_zoom():
    settings = {"width": 1080, "height": 1920, "zoom": True, "speaker_x": 0.65}
    # Dynamic punch-in zoom during seconds 2.0 to 4.5
    edit_plan = {
        "zoom_events": [{"time": 2.0, "duration": 2.5, "amount": 1.15, "focus_x": 0.65}],
        "transition": {"enabled": False},
    }
    filter_complex = _build_filter_complex(1080, 1920, "test.ass", edit_plan, settings, 10.0)
    assert "[fg_base]" in filter_complex
    assert "[fg_zoom]" in filter_complex
    assert "between(t,2.00,4.50)" in filter_complex
    assert "overlay=0:0:enable=" in filter_complex


def test_silence_cut_timeline():
    from app.core.timeline import build_silence_cut_timeline, Timeline
    segments = [
        {
            "start": 1.0, "end": 2.0, "text": "Hello world",
            "words": [
                {"start": 1.0, "end": 1.5, "word": "Hello"},
                {"start": 1.5, "end": 2.0, "word": "world"},
            ]
        },
        # 3.5 seconds pause
        {
            "start": 5.5, "end": 7.0, "text": "We are back",
            "words": [
                {"start": 5.5, "end": 6.0, "word": "We"},
                {"start": 6.0, "end": 6.5, "word": "are"},
                {"start": 6.5, "end": 7.0, "word": "back"},
            ]
        }
    ]
    tl = build_silence_cut_timeline(segments, clip_start=0.0, clip_end=8.0, min_silence=0.5)
    assert not tl.is_identity
    assert len(tl.spans) == 2
    assert tl.edited_duration < 5.0
    # Remapped words
    remapped = tl.remap_segments(segments)
    assert len(remapped) == 2
    assert remapped[0]["start"] >= 0.0
    assert remapped[1]["start"] < remapped[0]["end"] + 1.0  # gap shortened!
    # Select expression generated
    expr = tl.select_expression()
    assert "between(t," in expr


def test_caption_templates_and_hook_alternatives():
    from app.core.settings import resolve_settings
    from app.core.hook import generate_alternative_hooks

    # 1. Caption Templates
    res_gold = resolve_settings({"caption_template": "karaoke_gold"})
    assert res_gold["highlight_color"] == "#FFD400"

    res_green = resolve_settings({"caption_template": "neon_green"})
    assert res_green["highlight_color"] == "#00FF66"

    res_red = resolve_settings({"caption_template": "fire_red"})
    assert res_red["highlight_color"] == "#FF3344"

    res_minimal = resolve_settings({"caption_template": "clean_minimal"})
    assert res_minimal["highlight_color"] == "#FFFFFF"

    # 2. Hook Alternatives
    alts = generate_alternative_hooks("This is a crazy video about secrets", {"hook": "The Secret Formula"})
    assert len(alts) == 3
    assert "The Secret Formula" in alts
    assert all(2 <= len(h.split()) <= 6 for h in alts)


def test_audio_normalization_settings():
    from app.core.settings import resolve_settings
    res = resolve_settings({"normalize_audio": True, "target_loudness": -14.0})
    assert res["normalize_audio"] is True
    assert res["target_loudness"] == -14.0

    res_off = resolve_settings({"normalize_audio": False})
    assert res_off["normalize_audio"] is False


def test_upload_job_valid_settings():
    """Valid settings JSON is parsed, resolved, and forwarded to _run_file; source file written to disk."""
    import asyncio
    import io
    import tempfile
    from pathlib import Path
    from fastapi import UploadFile, BackgroundTasks

    import app.main as main_module

    main_module._run_file = lambda job_id, source, parsed_settings, query: None

    with tempfile.TemporaryDirectory() as td:
        main_module.DOWNLOADS = Path(td)

        upload_file = UploadFile(filename="sample.mp4", file=io.BytesIO(b"fake video bytes"))
        bg = BackgroundTasks()

        result = asyncio.run(
            main_module.upload_job(
                bg=bg, file=upload_file, query=None,
                settings='{"caption_template": "karaoke_gold"}',
            )
        )

        assert result["status"] == "queued"
        assert result["message"] == "Uploaded. Queued for processing."

        # _run_file was scheduled with resolved settings
        task = bg.tasks[0]
        assert task.args[2] is not None
        assert task.args[2]["caption_template"] == "karaoke_gold"
        assert task.args[2]["highlight_color"] == "#FFD400"

        # source file was written to disk
        assert Path(task.args[1]).exists()


def test_upload_job_omitted_settings():
    """Omitted settings succeeds and passes None (default settings) to _run_file."""
    import asyncio
    import io
    import tempfile
    from pathlib import Path
    from fastapi import UploadFile, BackgroundTasks

    import app.main as main_module

    main_module._run_file = lambda job_id, source, parsed_settings, query: None

    with tempfile.TemporaryDirectory() as td:
        main_module.DOWNLOADS = Path(td)

        upload_file = UploadFile(filename="sample.mov", file=io.BytesIO(b"fake video bytes"))
        bg = BackgroundTasks()

        result = asyncio.run(main_module.upload_job(bg=bg, file=upload_file, query="make it punchy", settings=None))

        assert result["status"] == "queued"

        task = bg.tasks[0]
        assert task.args[2] is None  # default settings
        assert task.args[3] == "make it punchy"
        assert Path(task.args[1]).exists()


def test_upload_job_blank_whitespace_settings():
    """Blank whitespace settings is treated as omitted (None)."""
    import asyncio
    import io
    import tempfile
    from pathlib import Path
    from fastapi import UploadFile, BackgroundTasks

    import app.main as main_module

    main_module._run_file = lambda job_id, source, parsed_settings, query: None

    with tempfile.TemporaryDirectory() as td:
        main_module.DOWNLOADS = Path(td)

        upload_file = UploadFile(filename="sample.mp4", file=io.BytesIO(b"fake video bytes"))
        bg = BackgroundTasks()

        result = asyncio.run(main_module.upload_job(bg=bg, file=upload_file, settings="   "))

        assert result["status"] == "queued"

        task = bg.tasks[0]
        assert task.args[2] is None


def test_upload_job_malformed_json():
    """Malformed settings JSON raises HTTPException(400) and writes nothing to downloads/."""
    import asyncio
    import io
    import tempfile
    from pathlib import Path
    from fastapi import UploadFile, BackgroundTasks
    from fastapi.exceptions import HTTPException

    import app.main as main_module

    main_module._run_file = lambda job_id, source, parsed_settings, query: None

    with tempfile.TemporaryDirectory() as td:
        main_module.DOWNLOADS = Path(td)

        upload_file = UploadFile(filename="sample.mp4", file=io.BytesIO(b"fake video bytes"))
        bg = BackgroundTasks()

        try:
            asyncio.run(main_module.upload_job(bg=bg, file=upload_file, settings="{not-json"))
            assert False, "Expected HTTPException(400)"
        except HTTPException as exc:
            assert exc.status_code == 400

        # _run_file must not have been scheduled
        assert len(bg.tasks) == 0
        # nothing written to downloads/
        assert list(Path(td).iterdir()) == []


def test_upload_job_non_object_json():
    """Non-object settings JSON (a list) raises HTTPException(400) and writes nothing to downloads/."""
    import asyncio
    import io
    import tempfile
    from pathlib import Path
    from fastapi import UploadFile, BackgroundTasks
    from fastapi.exceptions import HTTPException

    import app.main as main_module

    main_module._run_file = lambda job_id, source, parsed_settings, query: None

    with tempfile.TemporaryDirectory() as td:
        main_module.DOWNLOADS = Path(td)

        upload_file = UploadFile(filename="sample.mp4", file=io.BytesIO(b"fake video bytes"))
        bg = BackgroundTasks()

        try:
            asyncio.run(main_module.upload_job(bg=bg, file=upload_file, settings='["list"]'))
            assert False, "Expected HTTPException(400)"
        except HTTPException as exc:
            assert exc.status_code == 400

        assert len(bg.tasks) == 0
        assert list(Path(td).iterdir()) == []


if __name__ == "__main__":
    test_hook_cleaning()
    test_ass_positioning()
    test_foreground_speaker_auto_zoom()
    test_dynamic_scoring()
    test_downloader_android_client()
    test_extract_json_resilience()
    test_score_based_shortlisting()
    test_caption_layouts_and_hook_contract()
    test_ass_geometry_for_multiple_source_aspects()
    test_timeline_round_trip()
    test_vision_failure_resilience()
    test_render_backfill_simulation()
    test_render_target_count_limits()
    test_query_based_discovery()
    test_edit_plan_instant_generation()
    test_video_content_classifier()
    test_smart_punch_in_zoom()
    test_silence_cut_timeline()
    test_caption_templates_and_hook_alternatives()
    test_audio_normalization_settings()
    test_upload_job_valid_settings()
    test_upload_job_omitted_settings()
    test_upload_job_blank_whitespace_settings()
    test_upload_job_malformed_json()
    test_upload_job_non_object_json()
    print("ALL SPECIFIC FIXES TESTS PASSED SUCCESSFULLY!")
