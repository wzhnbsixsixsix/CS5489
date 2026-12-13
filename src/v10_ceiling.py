"""Bound the score attainable by correcting only eligible contour pixels.
Uses validation labels for diagnostics only, never changes the prediction.
"""
from v10_assess import *

def diagnose():
    sig=json.loads((D/'config.json').read_text())
    assert sig['sig']==SIG
    rows=[]
    for k in KEYS:
        z,q,y,(g,tp,n)=load(k,'val')
        b,d,ev,ph=z.T[:4]
        eligible=(d<=3)&(ev==0)&((ph>=105)==b)
        tp=int(tp)-np.count_nonzero(y&b)
        n=int(n)-np.count_nonzero(b)
        def measure(m):
            t=tp+np.count_nonzero(m&y)
            a=n+np.count_nonzero(m)
            return .7*t/(int(g)+a-t)+.3*t/int(g)
        before,after=masks(z,q,[BASE,sig['rule']])
        best=np.where(eligible,y,before)
        rows.append([k,measure(before),measure(after),measure(best),
                     np.count_nonzero(before&~after&~y),np.count_nonzero(before&~after&y),
                     np.count_nonzero(~before&after&y),np.count_nonzero(~before&after&~y)])
    with open(D/'ceiling.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['ID','V9','V10','oracle','correct_remove','wrong_remove','correct_add','wrong_add'])
        w.writerows(rows)
    a=np.array([r[1:] for r in rows],float)
    with open(D/'paired.csv') as f:
        pairs=list(csv.DictReader(f))
        assert [p['ID'] for p in pairs]==KEYS
        wt=np.array([float(p['local_weight']) for p in pairs])
        assert np.allclose(a[:,:2],[[float(p['V9']),float(p['V10'])] for p in pairs])
    out={}
    for name,v in [('all',a),('check',a[250:]),('public_like',a[wt.argsort()[-187:]])]:
        before,after,oracle=v[:,:3].mean(0)
        c,w,t,f=v[:,3:].sum(0)
        out[name]=dict(oracle=oracle,remaining_share_in_band=(oracle-after)/(1-after),
                       removal_precision=c/(c+w),addition_precision=t/(t+f),
                       gain_percentiles=np.percentile(v[:,1]-v[:,0],[0,5,50,95,100]).tolist())
    print(out)
    (D/'ceiling.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':diagnose()
