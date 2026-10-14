import whisper
_model_cache={}
def _get_model(name):
    if name not in _model_cache: _model_cache[name]=whisper.load_model(name)
    return _model_cache[name]
def transcribe(path,model_name='base'):
    r=_get_model(model_name).transcribe(str(path),fp16=False,verbose=False,condition_on_previous_text=True,word_timestamps=True)
    out=[]
    for s in r.get('segments',[]):
        text=(s.get('text') or '').strip()
        if not text: continue
        words=[]
        for w in s.get('words',[]):
            word=(w.get('word') or '').strip()
            if word: words.append({'start':float(w.get('start',s.get('start',0))),'end':max(float(w.get('start',s.get('start',0))),float(w.get('end',s.get('end',0)))),'word':word})
        out.append({'start':float(s.get('start',0)),'end':float(s.get('end',0)),'text':text,'words':words})
    return out
def shift_segments(segments,offset,clip_end=None):
    offset=float(offset); clip_end=None if clip_end is None else float(clip_end); out=[]
    for s in segments:
        a=float(s['start']); b=float(s['end'])
        if b<=offset or (clip_end is not None and a>=clip_end): continue
        words=[]
        for w in s.get('words',[]):
            ws=float(w['start'])-offset; we=float(w['end'])-offset
            if we<=0 or (clip_end is not None and ws>=clip_end-offset): continue
            ws=max(0,ws); we=max(ws,we)
            if clip_end is not None: we=min(we,max(0,clip_end-offset))
            if we>ws: words.append({'start':round(ws,3),'end':round(we,3),'word':w.get('word','')})
        start=max(0,a-offset); end=max(start,b-offset)
        if clip_end is not None: end=min(end,max(0,clip_end-offset))
        if end>0: out.append({'start':round(start,3),'end':round(end,3),'text':s['text'],'words':words})
    return out
def correct_boundaries(start,end,segments,duration,min_seconds,max_seconds):
    words=[w for s in segments for w in s.get('words',[])]
    start=max(0,min(duration,float(start))); end=max(start,min(duration,float(end)))
    if words:
        starts=[w['start'] for w in words if w['start']<=start+1.25]
        if starts: start=min(starts,key=lambda x:abs(x-start))
        ends=[w['end'] for w in words if w['end']>=end-1.0]
        if ends: end=min([x for x in ends if x>=end] or ends,key=lambda x:abs(x-end))
        nearby=[s for s in segments if s['start']<end+.8 and s['end']>=end-.8]
        if nearby:
            se=min(nearby,key=lambda s:abs(s['end']-end))['end']
            if se>=end and se-end<=2.5: end=se
    if end-start<min_seconds: end=min(duration,start+min_seconds)
    if end-start>max_seconds: end=min(duration,start+max_seconds)
    return round(start,3),round(end,3)
