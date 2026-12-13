"""V6 sparse completion. Baseline is the frozen V5 prediction."""
from native_data import OUT, CACHE, Archive, csv, np, split_ids, decode, encode
from cache_grid import load_grid
from adaptive_context import holes
from concurrent.futures import ThreadPoolExecutor
import sys,json

def score(m,y):
    n=np.count_nonzero(m);g=np.count_nonzero(y);tp=np.count_nonzero(m&y)
    i=tp/(g+n-tp) if g else float(n==0)
    r=tp/g if g else float(n==0)
    return [i,r,.7*i+.3*r]

def proposals(k,split,m,x,archive):
    area=np.count_nonzero(m)
    d=np.count_nonzero(x)/max(1,area)
    if d>=.58 or not area:
        return [m]*5

    core=m.copy()
    if d<.45:
        h=holes(m)&~m
        if np.count_nonzero(h)>.001*area:
            rgb,_=archive.load(k)
            # Clipped and nearly grey colours provide weak JPEG evidence.
            pixels=rgb[h]
            weak=(np.ptp(pixels,axis=1)<=3)|((pixels==0)|(pixels==255)).any(1)
            if weak.mean()>.85 and len(pixels)<.8*area: core|=h
    if split=='public' and sys.argv[1]=='1': return [m,core]
    p=np.load(CACHE/('wide_'+split)/(k+'.npy'))
    result=[m,core]
    for cut in [125,160,200]:
        # Require greater confidence outside very sparse scenes.
        c=cut if d<.45 else min(cut+55,250)
        extra=(p>=c)&~core
        if np.count_nonzero(extra)<.003*area: result.append(core)
        else: result.append(core|extra)
    return result

def validate():
    a=Archive()
    def row(k):
        x,y=load_grid('val',k)
        m=np.unpackbits(np.load(CACHE/'v6_base'/(k+'.npy')),count=x.size).reshape(x.shape).view(bool)
        return [score(q,y) for q in proposals(k,'val',m,x,a)]
    keys=split_ids('val')
    with ThreadPoolExecutor(4) as pool: scores=np.array(list(pool.map(row,keys)))
    print(scores.mean(0))
    delta=scores[:,:,2]-scores[:,0:1,2]
    print((delta>0).sum(0),(delta<0).sum(0),delta.min(0),delta.max(0))
    assert abs(scores[:,0,2].mean()-.9911333)<1e-7
    with (OUT/'v6_validation.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['ID','V5','enclosed','cut125','cut160','cut200'])
        for k,r in zip(keys,scores): wr.writerow([k,*r[:,2]])
    np.save(CACHE/'v6_scores.npy',scores)
def export(j):
    a=Archive(True)
    with (OUT/'v5_submission.csv').open(newline='') as f: v={r['ID']:r['Predicted'] for r in csv.DictReader(f)}
    assert list(v)==list(a.rows) and len(v)==500
    def row(k):
        x,_=load_grid('public',k)
        assert x.shape==(int(a.rows[k]['height']),int(a.rows[k]['width']))
        m=decode(v[k],*x.shape).view(bool)
        p=proposals(k,'public',m,x,a)[j]
        enc=encode(p)
        assert enc and np.array_equal(decode(enc,*p.shape),p)
        return k,enc,np.count_nonzero(p)/np.count_nonzero(m)-1
    path=OUT/'v6_final_submission.csv'
    with path.with_suffix('.tmp').open('w',newline='') as f,ThreadPoolExecutor(4) as pool:
        wr=csv.writer(f)
        wr.writerow(['ID','Predicted'])
        diff=[]
        for k,enc,growth in pool.map(row,v):
            wr.writerow([k,enc])
            diff.append([k,growth])
    path.with_suffix('.tmp').replace(path)
    with path.open() as f: assert [r['ID'] for r in csv.DictReader(f)]==list(v)
    with (OUT/'v6_changes.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','relative_growth']);wr.writerows(diff)
    growth=np.array([r[1] for r in diff])
    print(np.count_nonzero(growth),growth.mean(),growth.max(),np.mean(growth/(1+growth)))
if __name__=='__main__':
    if sys.argv[1]=='val': validate()
    else: export(int(sys.argv[1]))

