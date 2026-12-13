from v8_cluster import *
def select(b,p):
    x,f=additions(b,p,160)
    if np.count_nonzero(x&(f>=128)) < .02*max(1,np.count_nonzero(b)): return b
    return b|(p>=128)
def validation(mode):
    def ratio(k):
        b,p=load(k,mode)
        x,f=additions(b,p,160)
        return np.count_nonzero(x&(f>=128))/max(1,np.count_nonzero(b))
    with ThreadPoolExecutor(3) as pool:
        ratios=np.array(list(pool.map(ratio,keys(mode))))
    assert np.allclose(ratios,np.load(D/(mode+'_ratio.npy'))) if (D/(mode+'_ratio.npy')).exists() else True
    a=np.load(D/(mode+'_paired.npy'))
    chosen=np.where((ratios>=.02)[:,None],a[:,1],a[:,0])
    out=[]
    for idx in ([slice(None)] if mode=='val' else [slice(60),slice(60,None)]):
        b=a[idx,0];z=chosen[idx];delta=z[:,2]-b[:,2]
        out.append(dict(n=len(z),base=b.mean(0).tolist(),final=z.mean(0).tolist(),improved=int((delta>0).sum()),worse=int((delta<0).sum())))
    return out
def main():
    archive=Archive(True)
    old=list(csv.DictReader(open(OUT/'v7_final_submission.csv')))
    assert len(old)==500 and [r['ID'] for r in old]==list(archive.rows)
    eligible=set(keys('public'))
    changes=[]
    def row(r):
        k=r['ID'];a=archive.rows[k]
        m=decode(r['Predicted'],int(a['height']),int(a['width'])).view(bool)
        z=m
        if k in eligible:
            b,p=load(k,'public')
            assert np.array_equal(m,b)
            z=select(b,p)
        s=encode(z)
        assert s and np.array_equal(z,decode(s,*m.shape))
        return k,s,int(m.sum()),int(z.sum())
    dest=D/'v8_submission.csv'
    with ThreadPoolExecutor(3) as pool,dest.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','Predicted'])
        for k,s,n,t in pool.map(row,old):
            wr.writerow([k,s])
            if n!=t: changes.append([k,n,t])
    dest.with_suffix('.tmp').replace(dest)
    assert [r['ID'] for r in csv.DictReader(open(dest))]==list(archive.rows)
    result=dict(folds=5,oof_pixels=4320000,changes=changes,val_sparse=validation('val'),stress=validation('stress'),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    (D/'results.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()
