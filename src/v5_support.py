import numpy as np
from clip_fill import reduce4
def enclosed(prob,sat):
    # Do not infer enclosure where multiple frame edges hide the perimeter.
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
        edges=set()
        for i in group:
            for off in offsets:
                j=i+off
                if b[j]<0: edges.add(off)
                if j in active:
                    active.remove(j)
                    group.append(j)
                elif not a.flat[j] and b[j]>=0:
                    total+=1
                    if b[j]>=90: yes+=1
        if len(edges)<2 and len(group)>=8 and total:
            out[group]=round(100*yes/total)
    return out.reshape(a.shape)[1:-1,1:-1]

