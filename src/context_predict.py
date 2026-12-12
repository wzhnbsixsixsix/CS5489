from context_net import net,torch,F,np,CACHE,OUT,split_ids
from cache_grid import load_grid
from native_data import Archive,encode,decode,csv
from concurrent.futures import ThreadPoolExecutor
import sys

@torch.inference_mode()
def predict(model,x):
    h,w=x.shape
    a=torch.as_tensor(x,device='cuda',dtype=torch.float16)[None,None]
    a=F.pad(a,(48,48+(-w)%4,48,48+(-h)%4),mode='reflect')
    result=[]
    for j in range(0,h,768):
        z=model(a[:,:,j:j+864].contiguous(memory_format=torch.channels_last))
        result.append(z[0,0,48:-48,48:48+w])
    return (torch.cat(result)[:h].float().sigmoid()*255).round().byte().cpu().numpy()

def cache(split):
    model=net()
    model.load_state_dict(torch.load(OUT/'context.pt',map_location='cpu',weights_only=True))
    model=model.eval().to('cuda',dtype=torch.float16,memory_format=torch.channels_last)
    d=CACHE/('ctx_'+split)
    d.mkdir(exist_ok=True)
    keys=split_ids('val') if split!='public' else list(Archive(True).rows)
    for i,k in enumerate(keys):
        x,y=load_grid('val' if split=='stress' else split,k)
        if split=='stress':
            rng=np.random.default_rng(int(k))
            x=x*(rng.integers(256,size=x.shape,dtype=np.uint8)<96)
        p=predict(model,x)
        p[x>0]=255
        np.save(d/k,p)
        if (i+1)%100==0: print(split,i+1,flush=True)

def read(k,split):
    q=np.load(CACHE/('ctx_'+split)/(k+'.npy'))
    p=np.load(OUT/'probs_colour4k'/(k+'.npy')) if split=='val' else np.load(CACHE/'public_colour4000'/(k+'.npz'))['p']
    return p,q

def hist(k):
    p,q=read(k,'val')
    _,y=load_grid('val',k)
    idx=p.astype(np.uint16)*256+q
    a=np.bincount(idx.ravel(),minlength=65536)
    b=np.bincount(idx[y!=0],minlength=65536)
    return np.stack([a,b]).astype(np.int32)

def metrics(a,m):
    n,t=a[:,:,m.ravel()].sum(2).T
    g=a[:,1].sum(1)
    i=t/(g+n-t)
    r=t/g
    return np.stack([i,r,.7*i+.3*r],1)

def evaluate():
    with ThreadPoolExecutor(4) as pool:
        a=np.stack(list(pool.map(hist,split_ids('val'))))
    np.save(CACHE/'context_hist.npy',a)
    p,q=np.indices((256,256))
    for label,z in [('colour',p),('context',q),('max',np.maximum(p,q)),('blend',p*.5+q*.5),('boost',np.maximum(p,q*.55))]:
        for t in [64,89,102,128,150]:
            print(label,t,metrics(a,z>=t).mean(0).round(6),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        if arg=='eval': evaluate()
        else: cache(arg)
