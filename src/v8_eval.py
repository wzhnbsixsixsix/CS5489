from native_data import *
import json,sys,hashlib
D=OUT/'v8'
def load(k,mode):
    with np.load(CACHE/('v8_'+mode)/(k+'.npz')) as f:
        p=f['p']
        b=np.unpackbits(f['b'],count=p.size).reshape(p.shape).view(bool)
    return b,p
def keys(mode):
    return split_ids('val',817)[:120] if mode=='stress' else ['%06d'%r[0] for r in np.load(CACHE/('holes6_'+mode+'.npy')) if r[2]<.65]
def row(k,mode):
    from cache_grid import load_grid
    b,p=load(k,mode)
    _,y=load_grid('val',k)
    g=np.count_nonzero(y)
    n=np.count_nonzero(b);t=np.count_nonzero(b&y)
    idx=~b
    total=np.bincount(p[idx],minlength=256)[::-1].cumsum()[::-1]
    pos=np.bincount(p[idx&(y!=0)],minlength=256)[::-1].cumsum()[::-1]
    vals=[]
    for c in [256,128,160,192,215,230,240,248,252,255,-1]:
        if c<0:
            m=p>=105; a=np.count_nonzero(m);tp=np.count_nonzero(m&y)
        else:
            a=n+(total[c] if c<256 else 0)
            tp=t+(pos[c] if c<256 else 0)
        i=tp/(a+g-tp) if g else float(a==0)
        r=tp/g if g else float(a==0)
        vals.append([i,r,.7*i+.3*r])
    return vals
def assess(mode):
    ks=keys(mode)
    with ThreadPoolExecutor(3) as pool:
        a=np.array(list(pool.map(lambda k:row(k,mode),ks)))
    np.save(D/(mode+'_paired.npy'),a)
    for u in ([a] if mode=='val' else [a[:60],a[60:]]):
        base=u[:,0,2,None]
        print(mode,np.stack([u[:,:,2].mean(0),(u[:,:,2]>base).sum(0),(u[:,:,2]<base).sum(0)],1).round(7))
def export(c):
    v=list(csv.DictReader(open(OUT/'v7_final_submission.csv')))
    arc=Archive(True)
    selected=set(keys('public'))
    dest=D/'v8_submission.csv'
    assert len(v)==500 and [r['ID'] for r in v]==list(arc.rows)
    changes=[]
    with dest.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','Predicted'])
        for row in v:
            k=row['ID']; a=arc.rows[k]
            m=decode(row['Predicted'],int(a['height']),int(a['width'])).view(bool)
            if k in selected:
                b,p=load(k,'public')
                assert np.array_equal(b,m)
                z=m|(p>=c)
            else:z=m
            rle=encode(z); assert rle and np.array_equal(z,decode(rle,*m.shape))
            wr.writerow([k,rle])
            if not np.array_equal(z,m): changes.append([k,int(m.sum()),int(z.sum()),float(z.sum()/m.sum()-1)])
    dest.with_suffix('.tmp').replace(dest)
    with (D/'changes.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','V7','V8','increase']);wr.writerows(changes)
    print('changes',len(changes),sum(r[-1]>.01 for r in changes),sorted(changes,key=lambda r:-r[-1])[:8])
    (D/'config.json').write_text(json.dumps(dict(cut=c,folds=5,eligible=len(selected),changes=len(changes),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':
    for m in sys.argv[1:]:
        if m.isdigit(): export(int(m))
        else:assess(m)
