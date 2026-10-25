import json
from typing import Any
from . import config
from .hook import generate_hooks, choose_hook
import requests


from .utils import extract_json


def _json_response(model: str, prompt: str) -> dict[str, Any] | None:
    try:
        r = requests.post(f'{config.OLLAMA_URL}/api/chat', json={
            'model': model,
            'messages': [{'role': 'user', 'content': prompt}],
            'stream': False,
            'format': 'json',
            'think': False,
            'options': {'temperature': 0.3, 'num_predict': 350},
        }, timeout=25)
        r.raise_for_status()
        content = r.json().get('message', {}).get('content', '{}')
        data = extract_json(content) if isinstance(content, str) else content
        return data if isinstance(data, dict) else None
    except Exception as exc:
        print(f"[EDIT_PLAN WARNING] Ollama edit plan notice: {exc}")
        return None




def _safe_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def _clamp_events(items, duration, fields=('time', 'duration')):
    out = []
    for x in items or []:
        if not isinstance(x, dict):
            continue
        y = dict(x)
        if 'time' in y:
            y['time'] = max(0.0, min(duration, _safe_float(y['time'])))
        if 'duration' in y:
            y['duration'] = max(0.05, min(duration, _safe_float(y['duration'], 0.5)))
        if 'amount' in y:
            y['amount'] = max(1.0, min(1.25, _safe_float(y['amount'], 1.08)))
        out.append(y)
    return out


def _fallback(duration):
    return {
        'hook': {'enabled': True, 'start': 0.0, 'end': min(3.0, duration), 'position': 'top_safe', 'style': 'headline', 'persist': False},
        'zoom_events': [], 'emphasis': [], 'emoji': [], 'replay': [], 'freeze': [],
        'sfx': [], 'music': {'enabled': False, 'duck_level': 0.3}, 'transition': {'enabled': False},
        'ending': {'type': 'payoff', 'time': max(0.0, duration - 0.15)},
        'caption_style': [{'time': 0, 'duration': duration, 'position': 'bottom_safe', 'style': 'word_highlight', 'color': '#00D7FF'}],
    }


def _analyze_payoff_timing(transcript, duration):
    """Find the payoff/conclusion moment in the transcript."""
    words = transcript.lower().split()
    payoff_keywords = ['finally', 'result', 'conclusion', 'answer', 'secret', 'truth', 'realized', 'learned', 'mistake', 'wrong', 'right', 'because', 'so ', 'therefore', 'thus', 'hence', 'this is why', 'the reason', 'turns out', 'actually', 'in the end', 'ultimately']
    for i, word in enumerate(words):
        for kw in payoff_keywords:
            if kw in word:
                pos = (i / max(1, len(words))) * duration
                return max(0.5, min(duration - 1.0, pos))
    return duration - 1.5


def _detect_emphasis_words(transcript):
    """Auto-detect words that should be emphasized based on linguistic patterns."""
    emphasis = []
    words = transcript.split()
    for i, word in enumerate(words):
        clean = word.strip('.,!?;:"\'()[]{}').lower()
        if len(clean) < 3:
            continue
        # Superlatives
        if clean.endswith(('est', 'most', 'least')) or clean in ('best', 'worst', 'biggest', 'smallest', 'craziest', 'insane', 'wild', 'massive', 'huge', 'tiny'):
            emphasis.append({'word': clean, 'style': 'bold'})
        # Negations/contrast
        elif clean in ('not', 'never', 'nothing', 'nowhere', 'no one', 'nobody', 'neither', 'nor', 'but', 'however', 'actually', 'wrong', 'fake', 'lie', 'truth', 'real', 'fake'):
            emphasis.append({'word': clean, 'style': 'color'})
        # Emotional intensifiers
        elif clean in ('so', 'very', 'really', 'extremely', 'incredibly', 'absolutely', 'totally', 'completely', 'literally', 'actually', 'seriously', 'obviously'):
            emphasis.append({'word': clean, 'style': 'scale'})
        # Numbers/specifics
        elif clean.replace('.', '').replace(',', '').isdigit() and len(clean) > 1:
            emphasis.append({'word': clean, 'style': 'color'})
        # Question words (curiosity)
        elif clean in ('why', 'how', 'what', 'when', 'who', 'where', 'which', 'whaat', 'hoow'):
            emphasis.append({'word': clean, 'style': 'bounce'})
    return emphasis[:15]  # Limit


def build_edit_plan(segments, candidate, visual=None, settings=None):
    settings = dict(config.DEFAULT_SETTINGS, **(settings or {}))
    start, end = _safe_float(candidate.get('start')), _safe_float(candidate.get('end'))
    duration = max(0.1, end - start)

    # Extract transcript text matching the candidate clip
    # Handles both relative segments (0 to duration) and absolute segments (start to end)
    matching_texts = []
    for s in (segments or []):
        s_start = _safe_float(s.get('start'))
        s_end = _safe_float(s.get('end'))
        text = str(s.get('text', '')).strip()
        if not text:
            continue
        # Check if segment falls within relative window
        if s_end <= duration + 1.5 and s_start >= -1.0:
            matching_texts.append(text)
        # Check if segment falls within absolute window
        elif s_end >= start - 1.0 and s_start <= end + 1.0:
            matching_texts.append(text)

    transcript = ' '.join(matching_texts).strip()
    if not transcript and segments:
        transcript = ' '.join(str(s.get('text', '')).strip() for s in segments if s.get('text')).strip()
    if not transcript:
        transcript = str(candidate.get('hook', '') or candidate.get('reason', '') or '').strip()

    existing_hook = candidate.get('hook') or candidate.get('hook_text') or candidate.get('title')
    if existing_hook and len(str(existing_hook).strip()) >= 2:
        from .hook import _clean
        hook = _clean(existing_hook)
        hooks = [hook] if hook else generate_hooks(transcript, candidate, visual)
        if not hook and hooks:
            hook = hooks[0]
    else:
        hooks = generate_hooks(transcript, candidate, visual)
        hook = choose_hook(hooks, transcript, candidate)

    plan = _fallback(duration)
    plan['hook']['text'] = hook
    plan['hook']['alternatives'] = hooks
    plan['hook']['persist'] = True  # Show hook for full duration now

    # Hook timing: full duration at top
    plan['hook']['start'] = 0.0
    plan['hook']['end'] = duration

    # Payoff timing
    payoff_time = _analyze_payoff_timing(transcript, duration)
    plan['ending'] = {'type': 'payoff', 'time': payoff_time}

    # Auto-detect emphasis words
    auto_emphasis = _detect_emphasis_words(transcript)
    plan['emphasis'] = auto_emphasis

    # Smart caption style changes based on content
    plan['caption_style'] = [
        {'time': 0, 'duration': min(3.0, duration * 0.3), 'position': 'bottom_safe', 'style': 'pop', 'color': '#00D7FF'},  # Hook phase: pop style
        {'time': min(3.0, duration * 0.3), 'duration': max(0.1, duration * 0.5), 'position': 'bottom_safe', 'style': 'word_highlight', 'color': '#FFFFFF'},  # Main content
        {'time': max(0.1, duration * 0.8), 'duration': duration * 0.2, 'position': 'center', 'style': 'karaoke', 'color': '#FFD700'},  # Payoff: center karaoke gold
    ]

    # Visual-driven zoom events
    visual_zoom = []
    sx = float(visual.get('speaker_x', 0.5)) if visual else 0.5
    if visual:
        reaction = float(visual.get('reaction_score', 0))
        energy = float(visual.get('energy_score', 0))
        movement = float(visual.get('movement_score', 0))
        visual_hook = visual.get('visual_hook', '')
        
        if reaction > 7 or energy > 7:
            # High reaction/energy moment - zoom in on speaker
            visual_zoom.append({'time': duration * 0.3, 'duration': min(2.0, duration * 0.25), 'amount': 1.15, 'focus_x': sx})
        if movement > 7:
            # High movement - slight zoom to follow action
            visual_zoom.append({'time': duration * 0.5, 'duration': min(1.5, duration * 0.2), 'amount': 1.10, 'focus_x': sx})
        if visual_hook and (reaction > 5 or energy > 5):
            # Visual hook moment
            visual_zoom.append({'time': duration * 0.15, 'duration': min(1.5, duration * 0.2), 'amount': 1.12, 'focus_x': sx})
    
    if not visual_zoom:
        # Default subtle punchy zoom on speaker
        visual_zoom.append({'time': 0.0, 'duration': duration, 'amount': 1.12, 'focus_x': sx})

    plan['zoom_events'] = visual_zoom[:3]  # Max 3 zoom events

    plan['emoji'] = []   # Emojis disabled — they collide with captions

    transcript_lower = transcript.lower()

    # Replay at high-energy moments
    replay_events = []
    if visual and float(visual.get('energy_score', 0)) > 7:
        replay_events.append({'time': duration * 0.4, 'duration': min(1.5, duration * 0.15)})
    plan['replay'] = replay_events

    # Freeze at payoff/reveal moments
    freeze_events = []
    if 'secret' in transcript_lower or 'reveal' in transcript_lower or 'truth' in transcript_lower:
        freeze_events.append({'time': payoff_time, 'duration': 0.8})
    plan['freeze'] = freeze_events

    # SFX suggestions (metadata only, actual SFX would need audio mixing)
    sfx = []
    if visual and float(visual.get('movement_score', 0)) > 7:
        sfx.append({'time': duration * 0.5, 'type': 'whoosh'})
    if 'boom' in transcript_lower or 'bang' in transcript_lower or 'crash' in transcript_lower:
        sfx.append({'time': duration * 0.5, 'type': 'impact'})
    if visual and float(visual.get('reaction_score', 0)) > 8:
        sfx.append({'time': duration * 0.3, 'type': 'ding'})
    plan['sfx'] = sfx

    # Music based on mood
    mood = 'upbeat'
    if 'sad' in transcript_lower or 'cry' in transcript_lower or 'emotional' in transcript_lower:
        mood = 'chill'
    elif 'scary' in transcript_lower or 'creepy' in transcript_lower or 'horror' in transcript_lower:
        mood = 'dramatic'
    elif 'funny' in transcript_lower or 'lol' in transcript_lower or 'joke' in transcript_lower:
        mood = 'upbeat'
    # Disable music ducking since no external music track is mixed in (keeps voice at 100% volume)
    plan['music'] = {'enabled': False, 'duck_level': 1.0, 'track': mood}

    # Transition
    plan['transition'] = {'enabled': True, 'type': 'fade', 'duration': 0.3}

    # AI-enhanced plan
    prompt = f'''You are a VIRAL short-form video editor (Reels/Shorts/TikTok). Create a precision edit plan that MAXIMIZES retention and virality.

HOOK (already generated, shows FULL duration at top): "{hook}"
CLIP DURATION: {duration:.2f} seconds
TRANSCRIPT: {transcript[:12000]}
VISUAL ANALYSIS: {json.dumps(visual or {}, ensure_ascii=False)[:3000]}

VIRAL EDIT PRINCIPLES:
1. ZOOM: Zoom IN (1.08-1.25x) at: high reaction moments, visual hooks, reveals, emotional peaks, action starts. Max 3 zooms per clip.
2. EMPHASIS: Mark key words for visual emphasis: "bold" for power words, "color" for numbers/secrets/contrast, "scale" for intensifiers, "bounce" for questions/hooks.
3. EMOJI: Place 1-3 emojis at emotional peaks, reveals, funny moments. Use: 🤯😱💀🔥💯😂😭🤫⚡💡🎩👑🐐💰🏆
4. REPLAY: Replay 1-2s at the MOST viral moment (high energy/reaction) to lock it in memory.
5. FREEZE: Freeze frame (0.5-1s) at the EXACT payoff/reveal/truth moment for impact.
6. SFX: Suggest sound effects: "whoosh" for fast motion, "ding" for realization, "impact" for hits, "pop" for appears, "swell" for emotional build.
7. MUSIC: Enable for clips >20s. Duck to 0.2-0.3. Track: "upbeat" (fun/energy), "chill" (story/emotional), "dramatic" (suspense/horror).
8. CAPTION STYLE CHANGES: 
   - 0-3s: "pop" style (bouncy, attention-grab)
   - Main: "word_highlight" (karaoke-style word-by-word)
   - Payoff (last 20%): "karaoke" center, gold color
   - Emotional peaks: "typewriter" for dramatic reveal
9. TRANSITION: "fade" (default), "slide" (topic change), "zoom" (energy), "cut" (fast pace).
10. ENDING: "payoff" at detected conclusion, "hold" on final frame, "fade" to black.

Return ONLY valid JSON with these fields (omit empty arrays/objects):
{{
  "zoom_events": [{{"time":float,"duration":float,"amount":float}}],
  "emphasis": [{{"word":"string","style":"bold|color|scale|bounce"}}],
  "emojis": [{{"time":float,"emoji":"string"}}],
  "replay": [{{"time":float,"duration":float}}],
  "freeze": [{{"time":float,"duration":float}}],
  "sfx": [{{"time":float,"type":"whoosh|ding|impact|pop|swell"}}],
  "music": {{"enabled":bool,"duck_level":0.0-1.0,"track":"upbeat|chill|dramatic"}},
  "caption_style": [{{"time":float,"duration":float,"position":"bottom|center|top","style":"word_highlight|karaoke|pop|typewriter","color":"#hex"}}],
  "transition": {{"enabled":bool,"type":"fade|slide|zoom|cut","duration":float}},
  "ending": {{"type":"payoff|fade|hold","time":float}}
}}

ALL TIMES MUST BE WITHIN 0..{duration:.2f}. Be precise. Sparing but high-impact.'''

    # Only call LLM for edit plan if explicitly enabled in settings;
    # default uses instant deterministic timing + speaker_x focus to avoid 25s render latency.
    if settings.get('use_llm_edit_plan', False):
        ai = _json_response(config.OLLAMA_TEXT_MODEL, prompt)
        if ai:
            plan['zoom_events'] = _clamp_events(ai.get('zoom_events'), duration) + plan['zoom_events']
            plan['zoom_events'] = plan['zoom_events'][:3]
            
            plan['emphasis'] = (ai.get('emphasis') if isinstance(ai.get('emphasis'), list) else []) + plan['emphasis']
            seen = set()
            uniq_emphasis = []
            for e in plan['emphasis']:
                if isinstance(e, dict) and e.get('word') not in seen:
                    seen.add(e['word'])
                    uniq_emphasis.append(e)
            plan['emphasis'] = uniq_emphasis[:15]
            plan['emoji'] = []

            plan['replay'] = _clamp_events(ai.get('replay'), duration) + plan['replay']
            plan['replay'] = plan['replay'][:2]

            plan['freeze'] = _clamp_events(ai.get('freeze'), duration) + plan['freeze']
            plan['freeze'] = plan['freeze'][:2]

            if isinstance(ai.get('sfx'), list):
                plan['sfx'] = ai['sfx'] + plan['sfx']

            if isinstance(ai.get('music'), dict):
                plan['music'] = dict(ai['music'])

            if isinstance(ai.get('caption_style'), list):
                plan['caption_style'] = ai['caption_style']

            if isinstance(ai.get('transition'), dict):
                plan['transition'] = dict(ai['transition'])

        if isinstance(ai.get('ending'), dict):
            plan['ending'] = dict(ai['ending'])
            plan['ending']['time'] = max(0.0, min(duration, _safe_float(ai['ending'].get('time'), duration - 0.05)))

    # Force music ducking to False so voice audio is 100% volume
    plan['music'] = {'enabled': False, 'duck_level': 1.0}
    return plan