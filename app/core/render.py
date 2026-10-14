from pathlib import Path
import subprocess, tempfile, re
from . import config
from .edit_plan import build_edit_plan


def _ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f'{h}:{m:02d}:{s:05.2f}'


def _hex_to_ass(c: str) -> str:
    """Convert #RRGGBB web hex to ASS &H00BBGGRR format."""
    c = (c or '#FFFFFF').lstrip('#')
    if len(c) != 6:
        c = 'FFFFFF'
    return '&H00' + c[4:6] + c[2:4] + c[0:2]


def _esc_ass(s: str) -> str:
    return (
        str(s)
        .replace('\\', '\\\\')
        .replace('{', '(')
        .replace('}', ')')
        .replace('\n', ' ')
    )


def _ass_filter_path(path: Path) -> str:
    p = path.resolve().as_posix().replace("'", "\\'")
    p = p.replace(':', r'\:')
    return p


# ---------------------------------------------------------------------------
# Sentence grouping helper
# ---------------------------------------------------------------------------

def _group_words_into_sentences(words, max_words=8, max_gap=1.2):
    """
    Group word-level timestamps into sentence/phrase groups.
    Each group becomes one on-screen caption block.
    Rules:
      - Max ~8 words per group (keep it readable on mobile)
      - Break on pause > max_gap seconds
      - Break on strong punctuation (. ! ? …)
    Returns list of lists-of-word-dicts.
    """
    if not words:
        return []

    groups, current = [], []
    for w in words:
        if not current:
            current.append(w)
            continue

        prev_end = float(current[-1].get('end', 0))
        this_start = float(w.get('start', prev_end))
        gap = this_start - prev_end

        prev_text = str(current[-1].get('word', '')).strip()
        ends_sentence = bool(re.search(r'[.!?…]+$', prev_text))

        if len(current) >= max_words or gap > max_gap or ends_sentence:
            groups.append(current)
            current = [w]
        else:
            current.append(w)

    if current:
        groups.append(current)

    return groups


# ---------------------------------------------------------------------------
# ASS subtitle builder (Opus-Clips style)
# ---------------------------------------------------------------------------

def _make_ass(segments, clip_start, clip_end, path: Path, settings, hook_text: str, edit_plan=None):
    """
    Generate an ASS subtitle file.

    Caption approach (Opus Clips style):
      - Words are grouped into short sentence/phrase blocks.
      - Each word in the group has its OWN dialogue line that spans the
        group's full on-screen time, showing the FULL sentence text.
      - The active (currently-spoken) word is rendered in highlight_color;
        all other words in the sentence stay in caption_color (white).
      - This means the whole sentence is always visible; only the spoken
        word changes color — exactly like Opus Clips / CapCut karaoke style.
      - NO emojis. Ever.
    """
    W = int(settings.get('width', config.OUTPUT_WIDTH))
    H = int(settings.get('height', config.OUTPUT_HEIGHT))
    fs = int(settings.get('font_size', 70))
    font = str(settings.get('font', 'Impact'))
    cap_color = _hex_to_ass(settings.get('caption_color', '#FFFFFF'))
    hi_color = _hex_to_ass(settings.get('highlight_color', '#00D7FF'))
    outline_color = _hex_to_ass(settings.get('outline_color', '#000000'))
    hook_color = _hex_to_ass(settings.get('hook_color', '#FFD400'))  # Bold Viral Yellow

    # Dynamic placement based on the foreground video's position in 9:16 canvas
    src_w = float(settings.get('src_w') or 16)
    src_h = float(settings.get('src_h') or 9)
    fg_h = int(W * src_h / src_w) if src_w else int(W * 9 / 16)
    fg_top = max(0, (H - fg_h) // 2)
    fg_bottom = fg_top + fg_h

    # Caption sits inside the lower third of the actual foreground video frame
    cap_margin_v = max(120, (H - fg_bottom) + int(fg_h * 0.12))

    # Hook: Bold, viral yellow, slightly larger font, sits in blurred area right ABOVE the video
    hook_fs = int(fs * 0.95)
    hook_margin_v = max(60, fg_top - int(hook_fs * 1.6))

    lines = [
        '[Script Info]',
        'ScriptType: v4.00+',
        f'PlayResX: {W}',
        f'PlayResY: {H}',
        'WrapStyle: 0',
        '',
        '[V4+ Styles]',
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, '
        'Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
        # Caption: bottom-center (an2), bold, thick outline, positioned on foreground video
        f'Style: Caption,{font},{fs},{cap_color},{hi_color},{outline_color},&H90000000,'
        f'1,0,1,4,2,2,40,40,{cap_margin_v},1',
        # Hook: top-center (an8), Bold Viral Yellow, thick outline, positioned right above video
        f'Style: Hook,{font},{hook_fs},{hook_color},{hook_color},&H00000000,&H90000000,'
        f'1,0,1,4,2,8,40,40,{hook_margin_v},1',
        '',
        '[Events]',
        'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
    ]

    dur = max(0.05, clip_end - clip_start)

    # ── HOOK ────────────────────────────────────────────────────────────────
    # Displayed for the full clip duration at top above video (layer 10)
    if hook_text:
        safe_hook = _esc_ass(hook_text)
        lines.append(
            f'Dialogue: 10,0:00:00.00,{_ass_time(dur)},Hook,,0,0,0,,'
            f'{{\\an8\\bord4\\shad2}}{safe_hook}'
        )


    # ── CAPTIONS (sentence-level with active-word color) ─────────────────
    # Collect all word-level data from segments
    all_words = []
    for seg in segments:
        seg_start = float(seg.get('start', 0))
        seg_end = float(seg.get('end', 0))
        words = seg.get('words') or []
        if words:
            for w in words:
                wa = float(w.get('start', seg_start))
                wb = float(w.get('end', seg_end))
                # Clamp to clip window
                if wb <= clip_start or wa >= clip_end:
                    continue
                all_words.append({
                    'word': str(w.get('word', '')).strip(),
                    'start': max(wa, clip_start),
                    'end': min(wb, clip_end),
                })
        else:
            # Segment without word timestamps: treat whole segment as one word
            text = str(seg.get('text', '')).strip()
            if text and seg_end > clip_start and seg_start < clip_end:
                all_words.append({
                    'word': text,
                    'start': max(seg_start, clip_start),
                    'end': min(seg_end, clip_end),
                })

    # Filter empty
    all_words = [w for w in all_words if w['word']]

    # Group into sentence blocks
    groups = _group_words_into_sentences(all_words, max_words=7, max_gap=1.0)

    for group in groups:
        if not group:
            continue

        # Group display window: first word starts → last word ends
        grp_start = float(group[0]['start'])
        grp_end = float(group[-1]['end'])
        if grp_end <= grp_start:
            grp_end = grp_start + 0.1

        # Build the full sentence text (for display)
        sentence_words = [w['word'] for w in group]

        # For each spoken-word slot, emit ONE dialogue line:
        #   full sentence, but the active word is in hi_color, rest in cap_color.
        # We split each word slot by its own start/end so the color changes frame-accurately.
        for i, active_w in enumerate(group):
            wa_rel = active_w['start'] - clip_start
            wb_rel = active_w['end'] - clip_start
            if wb_rel <= wa_rel:
                continue

            # Build sentence with inline color overrides
            # before active word: cap_color
            # active word: hi_color + scale up slightly
            # after active word: cap_color
            parts = []
            for j, wobj in enumerate(group):
                word_text = _esc_ass(wobj['word'])
                if j == i:
                    # Active word: highlight color + 8% scale boost
                    parts.append(
                        f'{{\\c{hi_color}\\fscx108\\fscy108}}{word_text}'
                        f'{{\\c{cap_color}\\fscx100\\fscy100}}'
                    )
                else:
                    parts.append(word_text)

            sentence_line = ' '.join(parts)

            lines.append(
                f'Dialogue: 5,{_ass_time(wa_rel)},{_ass_time(wb_rel)},Caption,,0,0,0,,'
                f'{{\\an2}}{sentence_line}'
            )

        # Fill the gap between last spoken word and next group start with dim sentence
        # (optional: keeps text visible between words)
        grp_end_rel = grp_end - clip_start
        last_word_end_rel = float(group[-1]['end']) - clip_start
        if grp_end_rel > last_word_end_rel + 0.05:
            full_sentence = _esc_ass(' '.join(sentence_words))
            lines.append(
                f'Dialogue: 4,{_ass_time(last_word_end_rel)},{_ass_time(grp_end_rel)},Caption,,0,0,0,,'
                f'{{\\an2\\c{cap_color}}}{full_sentence}'
            )

    path.write_text('\n'.join(lines), encoding='utf-8-sig')


# ---------------------------------------------------------------------------
# FFmpeg filter complex builder
# ---------------------------------------------------------------------------

def _build_filter_complex(W, H, ass_path, edit_plan, settings, duration):
    """
    Build the FFmpeg -filter_complex string.

    Layout (9:16 vertical):
      [0:v] → [bg] : scale to fill W×H + crop + heavy blur  (background)
      [0:v] → [fg] : scale to fit inside W×H + pad to W×H  (foreground, letterboxed)
      [bg][fg] overlay=0:0 → [base]   (fg on top of bg)
      [base] → optional zoom → optional fade → ass subtitles → [v]

    The fg pad already produces a W×H image, so overlay=0:0 is correct.
    """
    blur = float(settings.get('blur_strength', 20))

    # Background: scale to COVER the canvas (aspect-ratio increase), then center-crop, then blur
    bg_filter = (
        f'scale={W}:{H}:force_original_aspect_ratio=increase,'
        f'crop={W}:{H},'
        f'boxblur={blur:.0f}:3,'
        f'eq=brightness=-0.15:saturation=0.7'          # dim + desaturate so fg pops
    )

    # Foreground: scale to FIT inside canvas (aspect-ratio decrease), pad transparent areas
    fg_filter = (
        f'scale={W}:{H}:force_original_aspect_ratio=decrease,'
        f'pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black@0'
    )

    parts = []
    parts.append(f'[0:v]{bg_filter}[bg]')
    parts.append(f'[0:v]{fg_filter}[fg]')
    # fg is on top of bg — overlay position 0:0 is correct because fg pad fills entire W×H
    parts.append(f'[bg][fg]overlay=0:0[base]')

    last = '[base]'

    # ── ZOOM (zoompan on the composited base) ───────────────────────────
    zoom_events = (edit_plan or {}).get('zoom_events') or []
    if settings.get('zoom', True) and zoom_events:
        ze = zoom_events[0] if isinstance(zoom_events[0], dict) else {}
        zamount = min(1.25, max(1.0, float(ze.get('amount', 1.08))))
        if zamount > 1.005:
            # focus_x/focus_y: speaker's face (0..1 relative coords, default center)
            fx = float(ze.get('focus_x', 0.5))
            fy = float(ze.get('focus_y', 0.45))  # slightly above center (faces)
            fx = max(0.0, min(1.0, fx))
            fy = max(0.0, min(1.0, fy))
            # zoompan expression: keep zoom level constant over all frames
            # x/y is top-left corner of the crop window
            x_expr = f"'min(max(iw*{fx:.3f}-iw/zoom/2,0),iw-iw/zoom)'"
            y_expr = f"'min(max(ih*{fy:.3f}-ih/zoom/2,0),ih-ih/zoom)'"
            parts.append(
                f"{last}zoompan=z='{zamount:.3f}':d=1"
                f":x={x_expr}:y={y_expr}:s={W}x{H}[z0]"
            )
            last = '[z0]'

    # ── FADE IN / OUT ────────────────────────────────────────────────────
    transition = (edit_plan or {}).get('transition', {})
    if transition.get('enabled') and settings.get('transition', True):
        trans_dur = min(float(transition.get('duration', 0.3)), duration / 4)
        if trans_dur > 0.05:
            out_start = max(0.0, duration - trans_dur)
            parts.append(
                f"{last}fade=t=in:st=0:d={trans_dur:.2f},"
                f"fade=t=out:st={out_start:.2f}:d={trans_dur:.2f}[f0]"
            )
            last = '[f0]'

    # ── ASS SUBTITLES — always last, always on top ───────────────────────
    ass_esc = _ass_filter_path(Path(ass_path))
    parts.append(f"{last}ass=filename='{ass_esc}'[v]")

    return ';'.join(parts)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_clip(
    source,
    segments,
    clip,
    out_path,
    hook='',
    visual_hook='',
    layout='center',
    visual=None,
    candidate=None,
    edit_plan=None,
    settings=None,
    **kwargs,
):
    # Support legacy 'input_path' alias
    if not source and 'input_path' in kwargs:
        source = kwargs['input_path']

    settings = dict(config.DEFAULT_SETTINGS, **(settings or {}))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    abs_start = float(clip.get('start', 0))
    abs_end = float(clip.get('end', 0))
    duration = max(0.2, abs_end - abs_start)

    # Subtitles are always relative (0 → duration)
    rel_start = 0.0
    rel_end = duration

    candidate = candidate or clip
    if edit_plan is None:
        edit_plan = build_edit_plan(segments, candidate, visual, settings)
    hook_text = (
        (edit_plan.get('hook') or {}).get('text')
        or hook
        or visual_hook
        or ''
    ).strip()

    # Pull stream headers out of settings before use (not an ffmpeg kwarg)
    stream_headers = None
    if isinstance(settings.get('stream_headers'), dict):
        stream_headers = settings.pop('stream_headers')

    with tempfile.TemporaryDirectory(prefix='aiclip_') as td:
        ass = Path(td) / 'captions.ass'

        # Normalise segment timestamps to relative (start=0)
        local_segs = []
        for s in segments:
            x = dict(s)
            x['start'] = float(s.get('start', 0))
            x['end'] = float(s.get('end', 0))
            # Also normalise nested word timestamps
            if x.get('words'):
                x['words'] = [
                    {**w, 'start': float(w.get('start', x['start'])), 'end': float(w.get('end', x['end']))}
                    for w in x['words']
                ]
            local_segs.append(x)

        _make_ass(local_segs, rel_start, rel_end, ass, settings, hook_text, edit_plan)

        W = int(settings.get('width', 1080))
        H = int(settings.get('height', 1920))

        filter_complex = _build_filter_complex(W, H, ass, edit_plan, settings, duration)

        # Encoding quality
        quality = str(settings.get('quality', 'high')).lower()
        presets = {'ultra': 'slow', 'high': 'medium', 'balanced': 'medium', 'fast': 'veryfast'}
        crfs    = {'ultra': '16',   'high': '18',    'balanced': '20',    'fast': '23'}
        preset = str(settings.get('preset') or presets.get(quality, 'medium'))
        crf    = str(settings.get('crf')    or crfs.get(quality, '18'))
        audio_bitrate = str(settings.get('audio_bitrate', '192k'))

        # Detect stream vs local file
        is_stream = isinstance(source, str) and source.startswith(('http://', 'https://'))

        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-y']

        # Pre-input seeking (only for local files; for streams we seek after -i)
        if not is_stream:
            cmd.extend(['-ss', str(abs_start)])

        # HTTP headers for CDN streams (YouTube etc.)
        if is_stream and stream_headers:
            headers_str = ''.join(f'{k}: {v}\r\n' for k, v in stream_headers.items())
            cmd.extend(['-headers', headers_str])

        cmd.extend(['-i', str(source)])

        # Post-input seeking for streams (slower but more compatible)
        if is_stream:
            cmd.extend(['-ss', str(abs_start)])

        cmd.extend(['-t', str(duration)])

        cmd.extend([
            '-filter_complex', filter_complex,
            '-map', '[v]',
            '-map', '0:a?',
        ])

        # Audio ducking if music enabled
        music = (edit_plan or {}).get('music', {})
        if music.get('enabled'):
            duck = float(music.get('duck_level', 0.3))
            cmd.extend(['-af', f'volume={duck}'])

        cmd.extend([
            '-c:v', 'libx264',
            '-preset', preset,
            '-crf', crf,
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac',
            '-b:a', audio_bitrate,
            '-movflags', '+faststart',
            str(out_path),
        ])

        p = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
        if p.returncode not in (0,):
            raise RuntimeError('ffmpeg render failed:\n' + p.stderr[-6000:])

    # Post-render validation: verify output exists, has size > 10KB, and has audio
    if not out_path.exists() or out_path.stat().st_size < 10000:
        raise RuntimeError(f"Render produced empty or corrupted file: {out_path}")

    try:
        probe = subprocess.run([
            'ffprobe', '-v', 'error',
            '-show_entries', 'stream=codec_type,duration',
            '-of', 'json', str(out_path)
        ], capture_output=True, text=True, timeout=15)
        if probe.returncode == 0:
            import json as _json
            pdata = _json.loads(probe.stdout)
            streams = pdata.get('streams', [])
            has_audio = any(s.get('codec_type') == 'audio' for s in streams)
            if not has_audio:
                print(f"[RENDER WARNING] Rendered clip {out_path.name} does not contain an audio stream.")
    except Exception as exc:
        print(f"[RENDER CHECK NOTE] ffprobe check: {exc}")

    return str(out_path)