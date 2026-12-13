"""Apply the frozen V10 rule and audit all public RLE masks."""
from v10_assess import *
from native_data import Archive,decode,encode
from concurrent.futures import ThreadPoolExecutor
def export():
    a=Archive(True)
    cfg=json.loads((D/'config.json').read_text())
    assert cfg['sig']==SIG and cfg['base']==V9
    rule=cfg['rule']
    if rule[0]=='base': raise RuntimeError('V9 won calibration. No duplicate export.')
    with (OUT/'v9'/'v9_submission.csv').open() as f:
        old=list(csv.DictReader(f))
    assert [r['ID'] for r in old]==list(a.rows) and len(old)==500
    def row(r):
        k=r['ID'];meta=a.rows[k]
        m=decode(r['Predicted'],int(meta['height']),int(meta['width'])).view(bool)
        with np.load(CACHE/'pred9_public'/(k+'.npz')) as f:x,y=f['x'],f['y']
        z,q,_,_=load(k,'public')
        b=m[y,x]
        assert np.array_equal(b,old_predict(z,V9))
        v=next(masks(z,q,[rule]))
        plus=np.count_nonzero(v&~b);minus=np.count_nonzero(b&~v)
        n=np.count_nonzero(m)
        assert not np.any((v!=b)&((z[:,1]>3)|(z[:,2]!=0)|((z[:,3]>=105)!=z[:,0])))
        m[y,x]=v
        enc=encode(m)
        assert enc and np.array_equal(decode(enc,*m.shape),m)
        return k,enc,[k,n,plus,minus,(plus+minus)/max(n,1)]
    path=D/'v10_submission.csv'
    changes=[]
    with ThreadPoolExecutor(3) as pool,path.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','Predicted'])
        for k,enc,change in pool.map(row,old):
            wr.writerow([k,enc]);changes.append(change)
    path.with_suffix('.tmp').replace(path)
    with path.open() as f:assert [r['ID'] for r in csv.DictReader(f)]==list(a.rows)
    with (D/'changes.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['ID','V9_pixels','added','removed','fraction_changed']);w.writerows(changes)
    frac=np.array([c[-1] for c in changes])
    audit=dict(count=len(frac),changed=int((frac>0).sum()),over_1pct=int((frac>.01).sum()),median_fraction=float(np.median(frac)),max_fraction=float(frac.max()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(audit)
    (D/'submission_audit.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':export()
