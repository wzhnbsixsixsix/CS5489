from wide_v6 import load,infer,np,torch,CACHE,OUT,split_ids
from cache_grid import load_grid
from native_data import Archive,decode,encode,csv
from v5 import masks,read_masks
from context_net import net
from context_predict import predict
from adaptive_context import holes
from PIL import Image
import sys,time,json

def score(m,y):
    n=np.count_nonzero(m)
    t=np.count_nonzero(m&y)
    g=np.count_nonzero(y)
    if not g: return [float(n==0)]*3
    i=t/(g+n-t);r=t/g
    return [i,r,.7*i+.3*r]

def degraded(x,k):
    rng=np.random.default_rng(int(k)+867)
    h,w=x.shape
    u= rng.integers(0,256,size=(max(3,h//45),max(3,w//45)),dtype=np.uint8)
    field=np.asarray(Image.fromarray(u).resize((w,h),Image.Resampling.BILINEAR))
    return x*(field>=93)*(rng.integers(0,256,size=x.shape,dtype=np.uint8)<145)

def stress():
    wide=load()
    ctx=net()
    ctx.load_state_dict(torch.load(OUT/'context.pt',map_location='cpu',weights_only=True))
    ctx=ctx.eval().cuda().half()
    results=[]
    keys=sorted(split_ids('val'),key=lambda k:int(k))[::5]
    for k in keys:
        x,y=load_grid('val',k)
        x=degraded(x,k)
        q=predict(ctx,x); q[x>0]=255
        m=q>=95
        h=holes(m)
        if h.sum()<.65*np.count_nonzero(m): m=m|h
        else: m=m|(h&(q>=10))
        p=infer(wide,x)
        results.append([score(m,y)]+[score(m|(p>=t),y) for t in [125,160,190,215,235,250]])
    a=np.array(results)
    print(a.mean(0),flush=True)
    np.save(CACHE/'v6_stress.npy',a)

def cache(split):
    wide=load()
    keys=split_ids('val') if split=='val' else list(Archive(True).rows)
    d=CACHE/('wide_'+split)
    d.mkdir(exist_ok=True)
    for i,k in enumerate(keys):
        x,y=load_grid(split,k)
        p=infer(wide,x)
        np.save(d/k,p)
        if i%200==199: print(split,i+1,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        if arg=='stress': stress()
        else: cache(arg)
