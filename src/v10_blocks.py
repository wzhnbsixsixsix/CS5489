"""Compare image-level DCT statistics on matched types of predicted blocks.
No truth masks are used. Fixed V8 predictions only define the diagnostic strata.
"""
from v10_domain import D,CACHE,np,auc,csv,Archive,split_ids,ThreadPoolExecutor
from scipy.fft import dctn
import json
q=np.array(json.loads((D/'fingerprint.json').read_text())['step_hypothesis'])
def rows(pair):
    mode,k=pair
    with np.load(CACHE/('tiles9_'+mode)/(k+'.npz')) as f:
        z=f['chips']
        z=z[np.linspace(0,len(z)-1,min(12,len(z)),dtype=int),:5,24:88,24:88]
    r,g,b,ev,mask=z.transpose(1,0,2,3)
    def blocks(x):
        return x.reshape(-1,8,8,8,8).transpose(0,1,3,2,4).reshape(-1,8,8)
    lum=np.rint(.299*r+.587*g+.114*b).astype(np.float32)
    c=dctn(blocks(lum-128),axes=(-2,-1),norm='ortho').reshape(-1,64)[:,1:]
    ok=np.abs(c)>2
    valid=ok.sum(1)>=8
    score=(np.cos(c*2*np.pi/q)*ok).sum(1)/ok.sum(1).clip(1)
    area=blocks(mask).sum((1,2))
    evidence=blocks(ev).mean((1,2))
    def avg(x,m):return x[m].mean() if m.any() else np.nan
    return [avg(score,valid&(area==0)),avg(score,valid&(area==64)),avg(evidence,area==64),
            avg(evidence,area==0),avg((lum<5)|(lum>250),mask>0),avg(np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b]),mask>0)]
pairs=[('val',k) for k in split_ids('val')]+[('public',k) for k in Archive(True).rows]
cols=['bg_coherence','fg_coherence','fg_ev','bg_ev','extreme_luma','channel_range']
with ThreadPoolExecutor(3) as pool:
    a=np.array(list(pool.map(rows,pairs)))
out={}
for name,x in zip(cols,a.T):
    good=np.isfinite(x)
    y=(np.arange(len(x))>=750)
    s=auc(y[good],x[good])
    out[name]=dict(val=np.nanmean(x[:750]),public=np.nanmean(x[750:]),n=[int(good[:750].sum()),int(good[750:].sum())],auc=max(s,1-s))
print(out)
(D/'block_shift.json').write_text(json.dumps(out,indent=2))
with open(D/'block_shift.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['split','ID',*cols])
    for (mode,k),row in zip(pairs,a):w.writerow([mode,k,*row])
