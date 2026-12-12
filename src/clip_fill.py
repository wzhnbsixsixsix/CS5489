"""Recover clipped-colour regions supported by their visible perimeter."""
import numpy as np
from PIL import Image
from native_data import CACHE,OUT,split_ids
from cache_grid import load_grid

def reduce4(a):
    return np.asarray(Image.fromarray(a).reduce(4))

def support(prob,sat):
    # Ignore image edges when counting observable neighbours.
    s=reduce4(sat.astype(np.uint8)*255)
    p=reduce4(prob)
    unknown=(s>=160)&(p<128)
    if unknown.sum()<8:
        return None
    a=np.pad(unknown,1)
    b=np.pad(p.astype(np.int16),1,constant_values=-1).ravel()
    w=a.shape[1]
    active=set(np.flatnonzero(a).tolist())
    out=np.zeros(a.size,np.uint8)
    offsets=(-1,1,-w,w)
    while active:
        group=[active.pop()]
        yes=total=0
        for i in group:
            for off in offsets:
                j=i+off
                if j in active:
                    active.remove(j)
                    group.append(j)
                elif not a.flat[j] and b[j]>=0:
                    total+=1
                    if b[j]>=90: yes+=1
        if len(group)>=8 and total:
            out[group]=round(100*yes/total)
    return out.reshape(a.shape)[1:-1,1:-1]

def fill(prob,sat,cut):
    q=support(prob,sat)
    if q is not None and q.max()>=cut:
        mask=(q>=cut).repeat(4,0).repeat(4,1)
        prob=prob.copy()
        prob[sat & mask[:prob.shape[0],:prob.shape[1]]]=255
    return prob

def trial(k):
    p=np.load(OUT/'probs_colour4k'/(k+'.npy'))
    s=np.unpackbits(np.load(CACHE/'sat'/(k+'.npy')),count=p.size).reshape(p.shape).view(bool)
    _,y=load_grid('val',k)
    q=support(p,s)
    if q is None or q.max()<35:
        return k,None
    idx=np.where(s & (q.repeat(4,0).repeat(4,1)[:p.shape[0],:p.shape[1]]>=35))
    v=q[idx[0]//4,idx[1]//4]
    gt=y.sum(dtype=np.int64)
    result=[]
    for t in [77,90,102,115,128]:
        pred=p>=t
        tp=np.count_nonzero(pred&y)
        n=np.count_nonzero(pred)
        add=(p[idx]<t)&(v>=np.array([101,90,80,70,60,50,40,35])[:,None])
        nt=tp+(add&y[idx]).sum(1,dtype=np.int64)
        nn=n+add.sum(1)
        result.append(.7*nt/(nn+gt-nt)+.3*nt/max(gt,1))
    return k,np.array(result)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    from native_data import Archive
    from concurrent.futures import ThreadPoolExecutor
    keys=split_ids('val')
    directory=CACHE/'sat'
    directory.mkdir(exist_ok=True)
    archive=Archive()
    def cache(k):
        path=directory/(k+'.npy')
        if not path.exists():
            rgb,_=archive.load(k)
            np.save(path,np.packbits(((rgb==0)|(rgb==255)).any(axis=2)))
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(cache,keys))
    results={}
    with ProcessPoolExecutor(3) as pool:
        for i,(k,r) in enumerate(pool.map(trial,keys),1):
            if r is not None: results[k]=r
            if i%150==0 and results:
                a=np.array(list(results.values()))
                print(i,len(a),((a-a[:,:,:1]).sum(0)/i).round(5),flush=True)
    np.savez(OUT/'clip_trials.npz',**results)
