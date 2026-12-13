"""Inspect support for deployment using historical input-derived density only."""
from v10_assess import *

def run():
    val,public=[np.load(CACHE/('holes6_'+s+'.npy'))[:,[0,2]] for s in ['val','public']]
    assert len(val)==750 and len(public)==500
    with open(D/'paired.csv') as f:
        lookup={r['ID']:r for r in csv.DictReader(f)}
    scores=np.array([[float(lookup['%06d'%i][name]) for name in ('V9','V10')] for i in val[:,0]])
    bins=[0,.2,.4,.5,.65,1.1]
    stats=[]
    for lo,hi in zip(bins,bins[1:]):
        a,b=[(x[:,1]>=lo)&(x[:,1]<hi) for x in [val,public]]
        stats.append(dict(lower=lo,upper=hi,val=int(a.sum()),public=int(b.sum()),
                          mean_scores=scores[a].mean(0).tolist() if a.any() else None))
    o=dict(bins=stats,public_below_min_val=int((public[:,1]<val[:,1].min()).sum()),
           val_min=val[:,1].min(),public_min=public[:,1].min())
    print(o)
    (D/'support.json').write_text(json.dumps(o,indent=2))

if __name__=='__main__':run()
