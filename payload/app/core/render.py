from pathlib import Path
import subprocess, tempfile
from . import config
from .edit_plan import build_edit_plan


def _ass_time(sec: float) -> str:
    sec=max(0.0,float(sec)); h=int(sec//3600); m=int((sec%3600)//60); s=sec%60
    return f'{h}:{m:02d}:{s:05.2f}'


def _hex_to_ass(c: str) -> str:
    c=(c or '#FFFFFF').lstrip('#')
    if len(c)!=6: c='FFFFFF'
    return '&H00'+c[4:6]+c[2:4]+c[0:2]


def _esc_ass(s: str) -> str:
    return str(s).replace('\\','\\\\').replace('{','(').replace('}',')').replace('\n',' ')


def _ass_filter_path(path: Path) -> str:
    # FFmpeg filter parser treats Windows drive ':' as an option separator.
    p=path.resolve().as_posix().replace("'", "\\'")
    p=p.replace(':', r'\:')
    return p


def _make_ass(segments, clip_start, clip_end, path: Path, settings, hook_text: str):
    W=int(settings.get('width', config.OUTPUT_WIDTH)); H=int(settings.get('height', config.OUTPUT_HEIGHT))
    fs=int(settings.get('font_size',68)); font=str(settings.get('font','Arial'))
    cap=_hex_to_ass(settings.get('caption_color','#FFFFFF')); hi=_hex_to_ass(settings.get('highlight_color','#00D7FF')); outline=_hex_to_ass(settings.get('outline_color','#101010'))
    lines=['[Script Info]','ScriptType: v4.00+','PlayResX: %d'%W,'PlayResY: %d'%H,
      '[V4+ Styles]','Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
      f'Style: Caption,{font},{fs},{cap},{cap},{outline},&HAA000000,1,0,1,4,1,2,80,80,120,1',
      f'Style: Hook,{font},{max(42,int(fs*0.72))},{hi},{hi},{outline},&HCC000000,1,0,1,5,1,8,80,80,80,1',
      '[Events]','Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
    dur=max(0.05,clip_end-clip_start)
    if hook_text:
        lines.append(f'Dialogue: 10,0:00:00.00,{_ass_time(dur)},Hook,,0,0,0,,{{\\an8}}{_esc_ass(hook_text)}')
    for seg in segments:
        a=max(float(seg.get('start',0)),clip_start); b=min(float(seg.get('end',0)),clip_end)
        if b<=a: continue
        words=seg.get('words') or []
        if words:
            for w in words:
                wa=max(float(w.get('start',a)),clip_start); wb=min(float(w.get('end',b)),clip_end)
                if wb<=wa: continue
                text=_esc_ass(w.get('word','').strip())
                if not text: continue
                lines.append(f'Dialogue: 5,{_ass_time(wa-clip_start)},{_ass_time(wb-clip_start)},Caption,,0,0,0,,{{\\an2}}{text}')
        else:
            lines.append(f'Dialogue: 1,{_ass_time(a-clip_start)},{_ass_time(b-clip_start)},Caption,,0,0,0,,{{\\an2}}{_esc_ass(seg.get("text",""))}')
    path.write_text('\n'.join(lines), encoding='utf-8')


def render_clip(source, segments, clip, out_path, hook='', visual_hook='', layout='center', visual=None, candidate=None, edit_plan=None, settings=None):
    settings=dict(config.DEFAULT_SETTINGS, **(settings or {}))
    out_path=Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    start=float(clip.get('start',0)); end=float(clip.get('end',0)); duration=max(0.2,end-start)
    candidate=candidate or clip
    if edit_plan is None:
        edit_plan=build_edit_plan(segments, candidate, visual, settings)
    hook_text=((edit_plan.get('hook') or {}).get('text') or hook or visual_hook or '').strip()

    with tempfile.TemporaryDirectory(prefix='aiclip_') as td:
        ass=Path(td)/'captions.ass'
        _make_ass(segments,start,end,ass,settings,hook_text)
        W=int(settings.get('width',1080)); H=int(settings.get('height',1920))
        blur_strength=max(0.0,float(settings.get('blur_strength',18)))
        bg=f'scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}'
        if settings.get('blur',True): bg += f',boxblur={blur_strength}:2'
        fg=f'scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2'
        # Apply a bounded event-specific zoom to the foreground. If no event exists, do not zoom.
        events=edit_plan.get('zoom_events') or []
        if settings.get('zoom',True) and events:
            e=events[0] if isinstance(events[0],dict) else {}
            try: amount=max(1.0,min(float(e.get('amount',1.06)),float(settings.get('zoom_max',1.12))))
            except Exception: amount=1.06
            fg=f'scale=trunc(iw*{amount}/2)*2:trunc(ih*{amount}/2)*2,crop={W}:{H}'
        ass_path=_ass_filter_path(ass)
        # Use the dedicated ASS filter. This avoids the previous subtitles/original_size path parsing bug.
        filter_complex=f'[0:v]{bg}[bg];[0:v]{fg}[fg];[bg][fg]overlay=0:0,ass=filename=\'{ass_path}\'[v]'
        quality=str(settings.get('quality','ultra')).lower()
        presets={'ultra':'slow','high':'slow','balanced':'medium','fast':'veryfast'}
        crfs={'ultra':'16','high':'18','balanced':'20','fast':'23'}
        preset=str(settings.get('preset') or presets.get(quality,'slow'))
        crf=str(settings.get('crf') or crfs.get(quality,'16'))
        audio_bitrate=str(settings.get('audio_bitrate','320k'))
        cmd=['ffmpeg','-hide_banner','-y','-ss',str(start),'-i',str(source),'-t',str(duration),
             '-filter_complex',filter_complex,'-map','[v]','-map','0:a?',
             '-c:v','libx264','-preset',preset,'-crf',crf,'-pix_fmt','yuv420p',
             '-c:a','aac','-b:a',audio_bitrate,'-movflags','+faststart',str(out_path)]
        p=subprocess.run(cmd,capture_output=True,text=True)
        if p.returncode!=0:
            raise RuntimeError('ffmpeg render failed:\n'+p.stderr[-5000:])
    return str(out_path)
