"""Paired sparse-image evaluation. Test labels and local holdout are never loaded."""
from texture7 import Texture,torch,np,CACHE,OUT,split_ids,F
from native_data import Archive,decode,encode,csv
from grid_predict import predict,load_model
from context_predict import predict as context, net
from final_v4 import phase_model,saturation,near
from v5_support import enclosed
from v5 import read_masks
from clip_fill import fill
from adaptive_context import holes
from jpeg_grid import evidence
from cache_grid import load_grid
from PIL import Image
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import time,sys

def get_model():
    m=Texture()
    m.load_state_dict(torch.load(OUT/'texture7_6300.pt',map_location='cpu',weights_only=True))
    return m.eval().to('cuda',memory_format=torch.channels_last)

@torch.inference_mode()
def infer(m,rgb,x):
    h,w=x.shape
    size,margin=192,48
    hh,ww=h+(-h)%size,w+(-w)%size
    a=np.pad(x,((margin,margin+hh-h),(margin,margin+ww-w)),mode='symmetric')
    b=np.pad(rgb,((margin,margin+hh-h),(margin,margin+ww-w),(0,0)),mode='symmetric')
    d=size+2*margin
    xx=np.lib.stride_tricks.sliding_window_view(a,(d,d))[::size,::size]
    rr=np.lib.stride_tricks.sliding_window_view(b,(d,d),axis=(0,1))[::size,::size]
    iy,ix=np.nonzero(xx.any((-1,-2)))
    result=np.zeros((hh,ww),np.uint8)
    for i in range(0,len(ix),12):
        rows,cols=iy[i:i+12],ix[i:i+12]
        z=np.concatenate([rr[rows,cols],xx[rows,cols,None]],axis=1)
        batch=torch.from_numpy(z).to('cuda',dtype=torch.float32,memory_format=torch.channels_last)
        with torch.autocast('cuda'):
            p=m(batch)[0][:,0,margin:-margin,margin:-margin].float().sigmoid()
        for j,k,v in zip(rows,cols,(p*255).round().byte().cpu().numpy()):
            result[j*size:(j+1)*size,k*size:(k+1)*size]=v
    result=result[:h,:w]
    result[x>0]=255
    return result

def baselines():
    ctx=net()
    ctx.load_state_dict(torch.load(OUT/'context.pt',map_location='cpu',weights_only=True))
    return load_model(OUT/'colour_4000.pt'),ctx.cuda().eval().half(),phase_model()

def old(models,rgb,x):
    colour,ctx,phase=models
    p=predict(colour,x,rgb=rgb)
    q=context(ctx,x)
    q[x>0]=255
    sat=saturation(rgb)
    n=max(1,np.count_nonzero(p>=102))
    if np.count_nonzero(x)<.6*n and np.count_nonzero((q>=102)&(p<102))>.05*n:
        base=fill(p,sat,90)>=102
        m=base|(q>=95)
        hole=holes(m)
        m|=hole&(q>=10)
        if np.count_nonzero(hole)<.65*n: m|=hole
        if np.count_nonzero(m)>=1.05*np.count_nonzero(base): return m,True
    a=np.where(near(x,8),predict(phase,x,rgb=rgb),0)
    z=enclosed(a,sat)
    m=a>=105
    if z is not None and z.max()>=90:
        m|=sat&(z>=90).repeat(4,0).repeat(4,1)[:m.shape[0],:m.shape[1]]
    return m,False

def stress_rgb(k,rgb):
    h,w=rgb.shape[:2]
    rng=np.random.default_rng(7340+int(k))
    size=int(rng.choice([25,48,85]))
    field=rng.integers(256,size=(max(2,h//size),max(2,w//size)),dtype=np.uint8)
    gray=np.asarray(Image.fromarray(rgb).convert('L'))
    # Always recompute evidence from the transformed RGB input.
    zone=np.asarray(Image.fromarray(field).resize((w,h),Image.Resampling.BICUBIC))<int(rng.choice([78,105,130]))
    r=rgb.copy()
    r[zone]=gray[zone,None]
    return r

def run(mode):
    m=get_model()
    public=mode=='public'
    a=Archive(public)
    d=CACHE/('v7_'+mode);d.mkdir(exist_ok=True)
    if mode=='stress':
        models=baselines()
        keys=split_ids('val',seed=817)[:120]
    else:
        data=np.load(CACHE/('holes6_'+mode+'.npy'))
        keys=['%06d'%row[0] for row in data if row[2]<.65]
        if public: prev=read_masks('v5')
    keys=[k for k in keys if not (d/(k+'.npz')).exists()]
    def read(k):
        r,_=a.load(k)
        if mode=='stress':
            r=stress_rgb(k,r)
            return r,evidence(r)
        return r,load_grid(mode,k)[0]
    start=time.time()
    with ThreadPoolExecutor(3) as pool:
        jobs=deque()
        for i,k in enumerate(keys):
            while len(jobs)<6 and i+len(jobs)<len(keys):
                jobs.append(pool.submit(read,keys[i+len(jobs)]))
            r,x=jobs.popleft().result()
            sparse=False
            if mode=='stress': base,sparse=old(models,r,x)
            elif public: base=decode(prev[k],*x.shape).view(bool)
            else: base=np.unpackbits(np.load(CACHE/'v6_base'/(k+'.npy')),count=x.size).reshape(x.shape).view(bool)
            p=infer(m,r,x)
            dest=d/(k+'.npz')
            with dest.with_suffix('.tmp').open('wb') as f:
                np.savez(f,p=p,base=np.packbits(base),density=np.count_nonzero(x)/max(1,np.count_nonzero(base)),sparse=sparse)
            dest.with_suffix('.tmp').replace(dest)
            if i%25==0 or i==len(keys)-1:print(mode,i+1,len(keys),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for mode in sys.argv[1:]:
        assert mode in ['stress','val','public']
        run(mode)
