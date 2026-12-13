from v10_domain import *
from cache_grid import load_grid
from PIL import Image
import json
public=set(Archive(True).rows)
ks=split_ids('val')+list(Archive(True).rows)
assert len(set(ks))==1250 and all((int(k)>5000)==(k in public) for k in ks)
def features(k):
    x,_=load_grid('public' if k in public else 'val',k)
    z=[]
    for size in (4,16,64):
        d=np.array(Image.fromarray(x*255).reduce(size))
        nz=d[d!=0]/255
        z.extend([len(nz)/d.size,nz.mean(),nz.std(),*np.percentile(nz,[10,50,90]),np.mean(nz<.25)])
    return z
with ThreadPoolExecutor(4) as pool: X=np.array(list(pool.map(features,ks)))
np.save(CACHE/'local_domain10.npy',X)
assert np.isfinite(X).all()
y=np.r_[np.zeros(750),np.ones(500)]
rng=np.random.default_rng(1010)
fold=np.empty(len(y),int)
for v in (0,1):
    idx=rng.permutation(np.flatnonzero(y==v));fold[idx]=np.arange(len(idx))%5
p,_=classify(X,y,fold)
w=np.clip(p[:750]/(1-p[:750]+1e-9)*1.5,.1,10)
w/=w.mean()
a=dict(auc=auc(y,p),effective_n=750**2/(w@w),mean_local_density_val=X[:750,8].mean(),mean_local_density_public=X[750:,8].mean())
with open(D/'local_weights.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['ID','weight']);wr.writerows(zip(ks,w))
with open(ROOT/'error_analysis/reports/feature_analysis.csv') as f:
    rows={(r['split'],r['ID']):r for r in csv.DictReader(f) if r['split'] in ('val','public')}
cols='height width aspect_ratio mean_r mean_g mean_b std_y mean_hsv_sat clip_sat_ratio evidence_ratio hp_residual_mean fft_hf_ratio jpeg_blockiness chroma_y_lap_ratio'.split()
G=np.array([[float(rows['public' if t else 'val',k][c]) for c in cols] for k,t in zip(ks,y)])
a['global_same_split']=auc(y,classify(G,y,fold)[0])
a['drop_scale_auc']={str(s):a['auc']-auc(y,classify(np.delete(X,np.s_[i*7:i*7+7],axis=1),y,fold)[0]) for i,s in enumerate([4,16,64])}
with open(OUT/'v9/paired.csv') as f: v={r['ID']:float(r['V9']) for r in csv.DictReader(f)}
a['weighted_v9']=np.average([v[k] for k in ks[:750]],weights=w)
a['quartiles']=[]
for idx in np.array_split(w.argsort(),4):
    a['quartiles'].append(dict(n=len(idx),score=np.mean([v[ks[i]] for i in idx]),density=X[idx,8].mean()))
print(a)
(D/'local_domain.json').write_text(json.dumps(a,indent=2))
