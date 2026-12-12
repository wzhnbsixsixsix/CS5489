"""Adaptive sparse-evidence completion. No test annotations are used."""
from context_predict import *
from clip_fill import fill
from PIL import Image

def holes(m):
    # Flood exterior runs on a coarse grid. Ignore regions that touch the frame.
    b=np.asarray(Image.fromarray(m.astype(np.uint8)*255).reduce(4))<95
    runs=np.diff(np.pad(b.view(np.int8),((0,0),(1,1))),axis=1)
    ys,l=np.where(runs==1)
    r=np.where(runs==-1)[1]
    parent=list(range(len(l)+1))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    starts=np.searchsorted(ys,np.arange(len(b)+1))
    ls,rs=l.tolist(),r.tolist()
    for y in range(len(b)):
        j=int(starts[y-1]) if y else 0
        for i in range(starts[y],starts[y+1]):
            if y==0 or y==len(b)-1 or ls[i]==0 or rs[i]==b.shape[1]:
                parent[i+1]=0
            while j<starts[y] and rs[j]<ls[i]: j+=1
            k=j
            while k<starts[y] and ls[k]<=rs[i]:
                u,v=root(i+1),root(k+1)
                if u!=v: parent[max(u,v)]=min(u,v)
                k+=1
    h=np.zeros_like(b)
    for i in range(len(l)):
        if root(i+1): h[ys[i],ls[i]:rs[i]]=True
    return h.repeat(4,0).repeat(4,1)[:m.shape[0],:m.shape[1]]

def candidates(k,split):
    p,q=read(k,split)
    x,y=load_grid(split,k)
    path=CACHE/'public_colour4000'/(k+'.npz') if split=='public' else CACHE/'sat'/(k+'.npy')
    if split=='public':
        with np.load(path) as z: s=z['s']
    else: s=np.load(path)
    s=np.unpackbits(s,count=p.size).reshape(p.shape).view(bool)
    orig=p>=102
    n=max(1,np.count_nonzero(orig))
    density=np.count_nonzero(x)/n
    extra=np.count_nonzero((q>=102)&~orig)/n
    m=fill(p,s,90)>=102
    yield m,y
    if density<.6 and extra>.05:
        m=m|(q>=95)
    yield m,y
    if density<.6 and extra>.05:
        h=holes(m)
        m=m|(h & (q>=10))
        yield m,y
        if np.count_nonzero(h)<.65*n:
            m=m|h
    else:
        yield m,y
    yield m,y

def trial(k):
    row=[]
    for m,y in candidates(k,'val'):
        gt=np.count_nonzero(y)
        t=np.count_nonzero(m&y)
        n=np.count_nonzero(m)
        row.append((t/(gt+n-t),t/gt,.7*t/(gt+n-t)+.3*t/gt))
    return row

def export(version):
    a=Archive(True)
    path=OUT/f'context_v3_{version}_submission.csv'
    with path.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['ID','Predicted'])
        diffs=[]
        for i,(k,row) in enumerate(a.rows.items()):
            gen=candidates(k,'public')
            base,_=next(gen)
            m=base
            for j in range(version): m,_=next(gen)
            assert m.shape==(int(row['height']),int(row['width']))
            rle=encode(m)
            assert np.array_equal(decode(rle,*m.shape),m)
            wr.writerow([k,rle])
            diffs.append(np.count_nonzero(m!=base)/max(1,np.count_nonzero(base)))
            if i%100==99: print(i+1,flush=True)
    path.with_suffix('.tmp').replace(path)
    print(path,np.count_nonzero(diffs),np.mean(diffs),max(diffs))

if __name__=='__main__':
    if len(sys.argv)>1: export(int(sys.argv[1]))
    else:
        with ThreadPoolExecutor(4) as pool:
            a=np.array(list(pool.map(trial,split_ids('val'))))
        np.save(CACHE/'context_eval.npy',a)
        print(a.mean(0))
        d=a[:,:,2]-a[:,0:1,2]
        print((d>0).sum(0),(d<0).sum(0),d.min(0),d.max(0))

