from native_data import *
from adaptive_context import holes
from cache_grid import load_grid
def measure(k):
 x,y=load_grid(split,k)
 m=decode(v[k],*x.shape).view(bool) if y is None else np.unpackbits(np.load(CACHE/'v6_base'/(k+'.npy')),count=x.size).reshape(x.shape).view(bool)
 u,t=np.where(m)
 box=(slice(u.min(),u.max()+1),slice(t.min(),t.max()+1))
 z=m[box]
 h=holes(z)&~z
 n=m.sum()
 return [int(k),h.sum()/n,x.sum()/n,(y[box]&h).sum()/n if y is not None else 0]
v={r['ID']:r['Predicted'] for r in csv.DictReader(open(OUT/'v5_submission.csv'))}
for split in ['public','val']:
 with ThreadPoolExecutor(3) as pool:
  d=np.array(list(pool.map(measure,v if split=='public' else split_ids('val'))))
 np.save(CACHE/('holes6_'+split+'.npy'),d)
 print(split,d[d[:,1].argsort()[-12:]].round(4),flush=True)
