"""Reproduce a selected V7 candidate from frozen V5 RLE and cached network output."""
from assess7 import *
from final7 import recover
import hashlib

def export(j):
    assert j==4
    a=Archive(True)
    eligible={'%06d'%r[0] for r in np.load(CACHE/'holes6_public.npy') if r[2]<.65}
    with (OUT/'v5_submission.csv').open() as f: old=list(csv.DictReader(f))
    assert [r['ID'] for r in old]==list(a.rows) and len(old)==500
    path=OUT/'v7_final_submission.csv'
    changed=[]
    def row(r):
        k=r['ID'];s=r['Predicted']
        shape=(int(a.rows[k]['height']),int(a.rows[k]['width']))
        m=decode(s,*shape).view(bool)
        if k in eligible:
            b,p,d=data(k,'public')
            assert np.array_equal(m,b)
            out=recover(m,p,d,lambda: a.load(k)[0])
        else: out=m
        enc=encode(out)
        assert out.any() and np.array_equal(decode(enc,*shape),out)
        return k,enc,np.count_nonzero(m),np.count_nonzero(out&~m),np.count_nonzero(m&~out)
    with ThreadPoolExecutor(3) as pool, path.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','Predicted'])
        for k,s,n,add,drop in pool.map(row,old):
            wr.writerow([k,s])
            if add+drop: changed.append([k,n,add,drop,(add+drop)/n])
    path.with_suffix('.tmp').replace(path)
    with path.open() as f:
        assert [r['ID'] for r in csv.DictReader(f)]==list(a.rows)
    with (OUT/'v7_changes.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','v5_foreground','added','removed','relative_change'])
        wr.writerows(changed)
    r=np.array([c[-1] for c in changed])
    print(len(changed),np.percentile(r,[25,50,75,95,100]),(r>.01).sum(),(r>.05).sum())
    meta=dict(variant=options[j],enclosed=True,density_cut=.65,eligible=len(eligible),changed=len(r),above_one_percent=int((r>.01).sum()),
              csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),weight_sha256=hashlib.sha256((OUT/'texture7_6300.pt').read_bytes()).hexdigest())
    (OUT/'v7_selection.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__': export(int(sys.argv[1]))
