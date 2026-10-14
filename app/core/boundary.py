from .transcriber import correct_boundaries
def refine_candidate(candidate,segments,duration,min_seconds,max_seconds):
    r=dict(candidate); r['start'],r['end']=correct_boundaries(candidate.get('start',0),candidate.get('end',0),segments,duration,min_seconds,max_seconds); r['duration']=round(r['end']-r['start'],3)
    near=[s for s in segments if s['start']>=r['start'] and s['end']<=r['end']+1.5]
    if near: r['payoff_text']=near[-1].get('text',''); r['payoff_end']=round(near[-1]['end'],3)
    return r
