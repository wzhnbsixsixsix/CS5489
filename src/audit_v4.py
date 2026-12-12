"""Audit the V4 result without running inference or adjusting model parameters."""
from native_data import OUT,ROOT,csv,np
import json,hashlib

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit():
    lock=OUT/'v4_config.json'
    cfg=json.loads(lock.read_text())
    hold=OUT/'v4_holdout.csv'
    sub=OUT/'v4_submission.csv'
    for f in [hold,sub]:
        result=json.loads(f.with_suffix('.json').read_text())
        assert result['csv_sha256']==digest(f) and result['config_sha256']==digest(lock)
    with hold.open() as f:
        r=list(csv.DictReader(f))
    with (ROOT/'data_split'/'test_split.csv').open(encoding='utf-8-sig') as f:
        meta=list(csv.DictReader(f))
    assert [d['ID'] for d in r]==[d['ID'] for d in meta]
    scores=np.array([[float(d[k]) for k in ('iou','recall','score')] for d in r])
    assert np.isfinite(scores).all() and np.allclose(scores[:,2],scores[:,0]*.7+scores[:,1]*.3)
    assert np.allclose(scores.mean(0),[json.loads(hold.with_suffix('.json').read_text())[k] for k in ['miou','mrecall','score']])
    areas=np.array([float(d['area_ratio']) for d in meta])
    rng=np.random.default_rng(42)
    ci=np.percentile(rng.choice(scores[:,2],(10000,len(r))).mean(1),[2.5,97.5])
    bins=[]
    for low,high in [(0,.01),(.01,.05),(.05,.2),(.2,1.01)]:
        mask=(areas>=low)&(areas<high)
        bins.append(dict(min_area=low,count=int(mask.sum()),score=float(scores[mask,2].mean())))
    def read(path):
        with path.open(newline='') as f:
            rows=list(csv.DictReader(f))
        return {d['ID']:d['Predicted'] for d in rows}
    a,b=read(OUT/'grid_submission.csv'),read(sub)
    assert list(a)==list(b) and len(b)==len(r)==500
    report=dict(holdout_bootstrap_95=ci.tolist(),holdout_buckets=bins,
                changed_vs_grid=sum(a[k]!=b[k] for k in a),empty=sum(not v for v in b.values()))
    print(report)
    (OUT/'v4_audit.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__': audit()
