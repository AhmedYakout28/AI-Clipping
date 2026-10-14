import json
from typing import Any
import requests
from . import config
from .hook import generate_hooks, choose_hook


def _json_response(prompt: str) -> dict[str, Any] | None:
    try:
        r = requests.post(f'{config.OLLAMA_URL}/api/generate', json={
            'model': config.OLLAMA_TEXT_MODEL, 'prompt': prompt, 'stream': False,
            'format': 'json', 'options': {'temperature': 0.35, 'num_predict': 900}
        }, timeout=120)
        r.raise_for_status()
        raw = r.json().get('response', '{}')
        data = json.loads(raw) if isinstance(raw, str) else raw
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _f(v, d=0.0):
    try: return float(v)
    except Exception: return d


def _clamp_events(items, duration, fields=('time', 'duration')):
    out=[]
    for x in items or []:
        if not isinstance(x, dict): continue
        y=dict(x)
        if 'time' in y: y['time']=max(0.0, min(duration, _f(y['time'])))
        if 'duration' in y: y['duration']=max(0.05, min(duration, _f(y['duration'], 0.5)))
        if 'amount' in y: y['amount']=max(1.0, min(1.15, _f(y['amount'], 1.06)))
        out.append(y)
    return out


def _fallback(duration):
    return {
        'hook': {'enabled': True, 'start': 0.0, 'end': duration, 'position': 'top_safe', 'style': 'headline', 'persist': True},
        'zoom_events': [], 'emphasis': [], 'emoji': [], 'replay': [], 'freeze': [],
        'sfx': [], 'music': {'enabled': False}, 'transition': {'enabled': False},
        'ending': {'type': 'payoff', 'time': max(0.0, duration - 0.05)},
        'caption_style': {'position': 'bottom_safe', 'style': 'word_highlight'},
    }


def build_edit_plan(segments, candidate, visual=None, settings=None):
    settings = dict(config.DEFAULT_SETTINGS, **(settings or {}))
    start, end = _f(candidate.get('start')), _f(candidate.get('end'))
    duration = max(0.1, end-start)
    transcript = ' '.join(str(s.get('text','')) for s in segments if _f(s.get('end')) >= start and _f(s.get('start')) <= end)
    hooks = generate_hooks(transcript, candidate, visual)
    hook = choose_hook(hooks, transcript, candidate)
    plan = _fallback(duration)
    plan['hook']['text'] = hook
    plan['hook']['alternatives'] = hooks

    prompt = f'''Create a precise edit plan for a vertical short-form video.
The hook is an ORIGINAL headline and must stay separate from captions and remain visible for the full clip.
Do not generate caption text.

HOOK: {hook}
DURATION: {duration:.2f}
TRANSCRIPT: {transcript[:10000]}
VISUAL: {json.dumps(visual or {}, ensure_ascii=False)[:2500]}
SETTINGS: {json.dumps(settings, ensure_ascii=False)[:2500]}

Return JSON only with:
zoom_events:[{{"time":number,"duration":number,"amount":number}}],
emphasis:[{{"word":string,"style":string}}],
emojis:[{{"time":number,"emoji":string}}],
replay:[{{"time":number,"duration":number}}],
freeze:[{{"time":number,"duration":number}}],
ending:{{"type":string,"time":number}}.
Keep all times within 0..{duration:.2f}. Use effects sparingly and only when the content supports them.'''
    ai = _json_response(prompt)
    if ai:
        plan['zoom_events'] = _clamp_events(ai.get('zoom_events'), duration)
        plan['emphasis'] = ai.get('emphasis') if isinstance(ai.get('emphasis'), list) else []
        plan['emoji'] = ai.get('emojis') if isinstance(ai.get('emojis'), list) else (ai.get('emoji') if isinstance(ai.get('emoji'), list) else [])
        plan['replay'] = _clamp_events(ai.get('replay'), duration)
        plan['freeze'] = _clamp_events(ai.get('freeze'), duration)
        if isinstance(ai.get('ending'), dict):
            plan['ending'] = dict(ai['ending'])
            plan['ending']['time'] = max(0.0, min(duration, _f(ai['ending'].get('time'), duration-0.05)))
    return plan
