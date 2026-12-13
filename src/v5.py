"""V5. Use V3 when sparse context completion triggers, Phase elsewhere."""
from v5_ablation import OUT,CACHE,split_ids,csv,np,load_grid,near,score,ThreadPoolExecutor
from v5_support import enclosed
from native_data import Archive,encode,decode
from adaptive_context import candidates
import sys,json

def read_masks(name):
    with (OUT/(name+'_submission.csv')).open(newline='') as f:
        return {r['ID']:r['Predicted'] for r in csv.DictReader(f)}

def masks(k,split):
    x,y=load_grid(split,k)
    p=np.load(CACHE/('phase_'+split)/(k+'.npy'))
    if split=='public':
        with np.load(CACHE/'public_colour4000'/(k+'.npz')) as f: s=f['s']
    else: s=np.load(CACHE/'sat'/(k+'.npy'))
    s=np.unpackbits(s,count=p.size).reshape(p.shape).view(bool)
    a=np.where(near(x,8),p,0)
    z=enclosed(a,s)
    m=a>=105
    if z is not None and z.max()>=90:
        m|=s & (z>=90).repeat(4,0).repeat(4,1)[:p.shape[0],:p.shape[1]]
    return m,y

def routes(split):
    # Predictions only. These diagnostics were computed on original ColourNet
    # and ContextNet outputs, before V3's saturation recovery.
    t=np.loadtxt(OUT/(split+'_ctx.csv'),delimiter=',')
    return {'%06d'%i for i,_,density,extra,*rest in t if density<.6 and extra>.05}

def validate():
    sparse=routes('val')
    def row(k):
        m,y=masks(k,'val')
        v3=m
        if k in sparse:
            c=list(candidates(k,'val'))
            if np.count_nonzero(c[-1][0]) >= 1.05*np.count_nonzero(c[0][0]):
                v3=c[-1][0]
        return [k,v3 is not m,*score(m,y),*score(v3,y)]
    with ThreadPoolExecutor(3) as pool,(OUT/'v5_val.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['ID','sparse','closed_fp','closed_fn','closed_iou','closed_recall','closed_score','fp','fn','iou','recall','score'])
        for i,r in enumerate(pool.map(row,split_ids('val')),1):
            wr.writerow(r)
            if i%150==0: print(i,flush=True)

def export():
    a=Archive(True)
    v3=read_masks('context_v3_3')
    v2=read_masks('colour4000_t40_s90')
    v4=read_masks('v4')
    sparse=routes('public')
    assert sparse=={k for k in v3 if v3[k]!=v2[k]}
    def area(rle):
        return np.fromstring(rle,sep=' ',dtype=np.int64)[1::2].sum()
    sparse={k for k in sparse if area(v3[k])>=1.05*area(v2[k])}
    assert list(v3)==list(a.rows)==list(v4)
    def one(k):
        r=a.rows[k]
        h,w=int(r['height']),int(r['width'])
        if k in sparse:
            m=decode(v3[k],h,w)
        else:
            m,_=masks(k,'public')
        assert m.shape==(h,w)
        enc=encode(m)
        assert np.array_equal(m,decode(enc,h,w))
        return k,enc
    path=OUT/'v5_submission.csv'
    diff=empty=0
    with ThreadPoolExecutor(3) as pool,path.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['ID','Predicted'])
        for k,enc in pool.map(one,a.rows):
            wr.writerow([k,enc])
            diff+=int(enc!=v4[k])
            empty+=int(not enc)
    path.with_suffix('.tmp').replace(path)
    assert list(read_masks('v5'))==list(a.rows)
    print(len(v3),len(sparse),diff,empty)
if __name__=='__main__':
    {'val':validate,'export':export}[sys.argv[1]]()
