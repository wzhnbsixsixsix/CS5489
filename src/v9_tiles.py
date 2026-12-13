"""Build aligned image tiles that intersect the prediction contour.
The original mask determines the tiles, without using ground truth.
"""
from native_data import *
from cache_grid import load_grid
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import sys
T=64
M=24
W=T+2*M
D=OUT/'v9'
def candidates(mode):
    a=Archive(mode=='public')
    if mode=='public':
        with (OUT/'v8'/'v8_submission.csv').open() as f:
            rows={row['ID']:row['Predicted'] for row in csv.DictReader(f)}
        keys=list(a.rows)
        assert keys==list(rows)
    else:
        keys=split_ids('val',seed=907)
        with (OUT/'v7_final_validation.csv').open() as f:
            baseline={row['ID']:float(row['V7']) for row in csv.DictReader(f)}
    def build(k):
        path=CACHE/('tiles9_'+mode)/(k+'.npz')
        if path.exists():return
        x,y=load_grid(mode,k)
        h,w=x.shape
        if mode=='public': b=decode(rows[k],h,w)
        else:
            src=CACHE/'v8_val'/(k+'.npz')
            buf=np.load(src)['b'] if src.exists() else np.load(CACHE/'v6_base'/(k+'.npy'))
            b=np.unpackbits(buf,count=h*w).reshape(h,w)
            g=np.count_nonzero(y);t=np.count_nonzero(y&b)
            assert abs(.7*t/(g+np.count_nonzero(b)-t)+.3*t/g-baseline[k])<1e-8
        # Expand contour search by 3 pixels before splitting.
        edge=np.zeros_like(b)
        edge[1:,:]|=b[1:,:]^b[:-1,:]
        edge[:,1:]|=b[:,1:]^b[:,:-1]
        yy,xx=np.nonzero(edge)
        cols=(w+T-1)//T
        ids=np.unique(np.concatenate([np.clip(yy+u,0,h-1)//T*cols+np.clip(xx+v,0,w-1)//T for u in (-3,3) for v in (-3,3)]))
        i,j=ids//cols,ids%cols
        pad=((M,M+(-h)%T),(M,M+(-w)%T))
        def split(arr):
            p=np.pad(arr,pad+((0,0),) if arr.ndim==3 else pad,mode='symmetric')
            return np.lib.stride_tricks.sliding_window_view(p,(W,W),axis=(0,1))[::T,::T][i,j]
        rgb,_=a.load(k)
        phase=np.load(CACHE/('phase_'+mode)/(k+'.npy'))
        chips=np.concatenate([split(rgb),split(x)[:,None],split(b)[:,None],split(phase)[:,None]],1)
        if mode=='val':
            gt=split(y)[:,M:M+T,M:M+T]
            counts=np.array([g,t,np.count_nonzero(b)])
        else:gt=counts=np.empty(0)
        with path.with_suffix('.tmp').open('wb') as f:
            np.savez(f,chips=chips,i=i,j=j,h=h,w=w,gt=gt,counts=counts)
        path.with_suffix('.tmp').replace(path)
    (CACHE/('tiles9_'+mode)).mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(build,keys),1):
            if i%100==0 or i==len(keys):print(mode,i,flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        assert mode in ('val','public')
        candidates(mode)
