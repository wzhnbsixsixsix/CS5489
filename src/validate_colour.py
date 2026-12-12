"""Recheck the exact exported postprocessing on all validation images."""
import json
from concurrent.futures import ThreadPoolExecutor
from clip_fill import np, OUT, CACHE, fill, load_grid, split_ids

def evaluate(k):
    p=np.load(OUT/'probs_colour4k'/(k+'.npy'))
    s=np.unpackbits(np.load(CACHE/'sat'/(k+'.npy')),count=p.size).reshape(p.shape).view(bool)
    _,y=load_grid('val',k)
    m=fill(p,s,90)>=102
    tp=np.count_nonzero(m&y)
    gt=np.count_nonzero(y)
    if not gt:
        return [float(not m.any())]*2
    return tp/(gt+np.count_nonzero(m)-tp),tp/gt

if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(evaluate,split_ids('val')))
    i,r=np.mean(rows,axis=0)
    summary=dict(checkpoint='colour_4000.pt',threshold=.40,support=90,count=len(rows),miou=i,mrecall=r,score=.7*i+.3*r)
    print(summary)
    (OUT/'colour4000_t40_s90_summary.json').write_text(json.dumps(summary,indent=2))
