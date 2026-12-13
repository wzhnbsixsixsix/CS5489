"""Choose the V7 merge on 60 degraded images. The next 60 are evaluation only."""
from native_data import CACHE,OUT,ROOT,np,csv,split_ids,decode,encode,Archive
from cache_grid import load_grid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,json
# Capped correction: preserve positives, permit high confidence additions.
# Replacement: remove V5 pixels when the network strongly disagrees.
options=[('v5',256,0),('texture',105,105),('union_128',128,0),
         ('union_180',180,0),('union_225',225,0),('blend',170,30)]
def data(k,mode):
    with np.load(CACHE/('v7_'+mode)/(k+'.npz')) as f:
        p=f['p']
        b=np.unpackbits(f['base'],count=p.size).reshape(p.shape).view(bool)
        d=float(f['density'])
    return b,p,d

def merge(b,p,d,j):
    if d>=.65 or j==0: return b
    _,cut,low=options[j]
    return (b&(p>=low))|(p>=cut)

def score(m,y):
    t=np.count_nonzero(m&y); n=np.count_nonzero(m); g=np.count_nonzero(y)
    if not g: return [float(n==0)]*3
    i=t/(g+n-t); r=t/g
    return [i,r,.7*i+.3*r]

def metrics(k,mode):
    b,p,d=data(k,mode)
    _,y=load_grid('val',k)
    return [score(merge(b,p,d,j),y) for j in range(len(options))]

def compute(mode,keys):
    with ThreadPoolExecutor(3) as pool:
        a=np.array(list(pool.map(lambda k:metrics(k,mode),keys)))
    with (OUT/('v7_'+mode+'_paired.csv')).open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['ID']+[t[0] for t in options])
        for k,row in zip(keys,a): wr.writerow([k,*row[:,2]])
    return a

def summary(a):
    diff=a[:,:,2]-a[:,0:1,2]
    for j,opt in enumerate(options):
        print(opt[0],a[:,j].mean(0).round(6),round(diff[:,j].mean(),6),
              (diff[:,j]>0).sum(),(diff[:,j]<0).sum(),flush=True)

def main():
    stress=compute('stress',split_ids('val',817)[:120])
    orig=compute('val',['%06d'%r[0] for r in np.load(CACHE/'holes6_val.npy') if r[2]<.65])
    np.savez(CACHE/'eval7.npz',stress=stress,orig=orig)
    print('calibration');summary(stress[:60])
    print('natural sparse');summary(orig)
    print('test stress');summary(stress[60:])
    with open(OUT/'v5_val.csv') as f:
        rows={r['ID']:float(r['score']) for r in csv.DictReader(f)}
    keys=['%06d'%r[0] for r in np.load(CACHE/'holes6_val.npy') if r[2]<.65]
    assert np.allclose([rows[k] for k in keys],orig[:,0,2])
if __name__=='__main__':main()
