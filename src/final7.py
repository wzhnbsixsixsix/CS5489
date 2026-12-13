"""Final version: union V5 with confident V7 recovery and V6 enclosed gaps."""
from assess7 import *
from texture7_infer import stress_rgb
from adaptive_context import holes
import hashlib
def recover(b,p,d,read):
    out=merge(b,p,d,4)
    if d<.45 and b.any():
        h=holes(b)&~b
        n=np.count_nonzero(h); area=np.count_nonzero(b)
        if .001*area<n<.8*area:
            pixels=read()[h]
            grey=(np.ptp(pixels,axis=1)<=3)|((pixels==0)|(pixels==255)).any(1)
            if grey.mean()>.85:out=out|h
    return out

def evaluate(mode):
    archive=Archive()
    def calc(k):
        b,p,d=data(k,mode)
        def rgb():
            r,_=archive.load(k)
            return stress_rgb(k,r) if mode=='stress' else r
        m=recover(b,p,d,rgb)
        y=load_grid('val',k)[1]
        return [score(b,y),score(m,y)]
    keys=split_ids('val',817)[:120] if mode=='stress' else ['%06d'%r[0] for r in np.load(CACHE/'holes6_val.npy') if r[2]<.65]
    with ThreadPoolExecutor(3) as pool:
        a=np.array(list(pool.map(calc,keys)))
    return keys,a

def result(a):
    d=a[:,1,2]-a[:,0,2]
    ci=np.percentile(np.random.default_rng(42).choice(d,(10000,len(d))).mean(1),[2.5,97.5])
    return dict(n=len(a),means=a.mean(0).tolist(),gain=float(d.mean()),ci=ci.tolist(),wins=int((d>0).sum()),losses=int((d<0).sum()))

def validate():
    with (OUT/'v5_val.csv').open() as f: old={r['ID']:[float(r[k]) for k in ['iou','recall','score']] for r in csv.DictReader(f)}
    keys,v=evaluate('val')
    assert np.allclose([old[k] for k in keys],v[:,0])
    sids,s=evaluate('stress')
    both={k:[r,r] for k,r in old.items()}
    both.update(dict(zip(keys,v)))
    full=np.array(list(both.values()))
    out=dict(val=result(full),sparse=result(v),stress_cal=result(s[:60]),stress_check=result(s[60:]))
    with (OUT/'v7_final_validation.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['ID','V5','V7','delta'])
        for k,(a,b) in both.items(): w.writerow([k,a[2],b[2],b[2]-a[2]])
    print(out,flush=True)
    (OUT/'v7_final_metrics.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':validate()
