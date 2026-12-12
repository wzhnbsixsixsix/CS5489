"""Compare actual RLE outputs, requiring exact IDs, order and nonempty masks."""
import json
from native_data import OUT,csv,np
def rows(file):
    with (OUT/file).open(newline='') as f:
        rd=csv.DictReader(f)
        assert rd.fieldnames==['ID','Predicted']
        yield from rd

def counts(rle):
    runs=np.fromstring(rle,sep=' ',dtype=np.int64).reshape(-1,2)
    assert len(runs)>0 and (runs>0).all()
    assert (runs[:-1].sum(1)<runs[1:,0]).all()
    return int(runs[:,1].sum())

if __name__=='__main__':
    seen=set()
    result=[]
    for a,b in zip(rows('colour4000_t40_s90_submission.csv'),rows('context_v3_3_submission.csv'),strict=True):
        k=a['ID']
        assert k==b['ID'] and k not in seen
        seen.add(k)
        n=counts(b['Predicted'])
        if a['Predicted']!=b['Predicted']:
            m=counts(a['Predicted'])
            assert n>=m
            result.append([k,m,n,n/m-1])
    assert len(seen)==500
    with (OUT/'context_v3_changes.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['ID','v2_pixels','v3_pixels','relative_increase'])
        w.writerows(result)
    print(len(seen),len(result),np.percentile([r[-1] for r in result],[0,50,90,100]))
