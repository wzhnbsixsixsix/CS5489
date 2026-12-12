"""Full-resolution V4 evaluation, using train/val only for development."""
from native_data import Archive,OUT,CACHE,split_ids,decode,encode,csv,np
from detail_v4 import Detail,torch
from grid_predict import predict,inputs
from cache_grid import load_grid
from clip_fill import fill
from PIL import Image
import time,sys,json
from concurrent.futures import ThreadPoolExecutor

def load():
    model=Detail()
    model.load_state_dict(torch.load(OUT/'detail_8200.pt',map_location='cpu',weights_only=True))
    return model.eval().to('cuda',dtype=torch.float16,memory_format=torch.channels_last)

def saturation(rgb):
    s=np.zeros(rgb.shape[:2],bool)
    for c in range(3):
        s|=(rgb[:,:,c]==0)|(rgb[:,:,c]==255)
    return s

def histogram(p,y):
    n=np.bincount(p.ravel(),minlength=256)
    t=np.bincount(p[y!=0],minlength=256)
    return np.stack([n,t])

def curves(a):
    n,t=a[:,:,::-1].cumsum(2)[:,:,::-1].transpose(1,0,2)
    gt=t[:,:1]
    i=t/np.maximum(1,gt+n-t)
    r=t/np.maximum(1,gt)
    i[gt[:,0]==0]=r[gt[:,0]==0]=n[gt[:,0]==0]==0
    return np.stack([i,r,.7*i+.3*r],2)

def report(stats):
    for j,b in enumerate(np.array(stats).transpose(1,0,2,3)):
        z=curves(b).mean(0)
        t=z[:,2].argmax()
        print(j,t,z[t].round(6),flush=True)

def near(x,size):
    h,w=x.shape
    # Expand only from the input evidence, never from predictions or masks.
    small=np.asarray(Image.fromarray(x*255).reduce(size))>0
    pad=np.pad(small,1)
    any_near=np.logical_or.reduce([pad[j:j+len(small),i:i+small.shape[1]] for j in range(3) for i in range(3)])
    return any_near.repeat(size,0).repeat(size,1)[:h,:w]

def experiment(k):
    x,y=load_grid('val',k)
    p=np.load(CACHE/'detail_val'/(k+'.npy'))
    q=np.load(OUT/'probs_colour4k'/(k+'.npy'))
    s=np.unpackbits(np.load(CACHE/'sat'/(k+'.npy')),count=p.size).reshape(p.shape).view(bool)
    z=fill(p,s,90)
    avg=((p.astype(np.uint16)+q)//2).astype(np.uint8)
    return [histogram(v,y) for v in [p,z,avg,fill(avg,s,90),np.where(near(x,5),p,0)]]

def run(split):
    model=load()
    d=CACHE/('detail_'+split)
    d.mkdir(exist_ok=True)
    keys=split_ids('val') if split=='val' else list(Archive(True).rows)
    sat_dir=CACHE/'sat'
    sat_dir.mkdir(exist_ok=True)
    keys=[k for k in keys if not (d/(k+'.npy')).exists() or
          (split=='val' and not (sat_dir/(k+'.npy')).exists())]
    t=time.time()
    stat=[]
    for i,(k,x,y,rgb) in enumerate(inputs(keys,split,model),1):
        p=predict(model,x,rgb=rgb)
        if split=='val':
            np.save(sat_dir/k,np.packbits(saturation(rgb)))
        path=d/(k+'.npy')
        with path.with_suffix('.tmp').open('wb') as f: np.save(f,p)
        path.with_suffix('.tmp').replace(path)
        if y is not None: stat.append([histogram(p,y)])
        if i%100==0 or i in (25,len(keys)):
            print(i,round(time.time()-t,1),flush=True)
            if stat: report(stat)

if __name__=='__main__':
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        if arg=='evaluate':
            with ThreadPoolExecutor(4) as pool:
                stats=list(pool.map(experiment,split_ids('val')))
            np.save(CACHE/'v4_stats.npy',np.array(stats))
            report(stats)
        elif arg in ('val','public'): run(arg)
        else: raise ValueError(arg)
