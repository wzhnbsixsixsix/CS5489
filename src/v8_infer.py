from v8_train import *
from final7 import recover,data,score,stress_rgb
from cache_grid import load_grid
from jpeg_grid import evidence
from collections import deque
import sys

def models():
    ms=[]
    for j in range(1,6):
        m=Experts()
        m.load_state_dict(torch.load(D/f'fold{j}.pt',weights_only=True,map_location='cpu'))
        ms.append(m.eval().to('cuda',memory_format=torch.channels_last))
    g=gate()
    g.load_state_dict(torch.load(D/'gate.pt',weights_only=True,map_location='cpu'))
    return ms,g.eval().cuda()

@torch.inference_mode()
def predict(ms,g,rgb,x):
    h,w=x.shape
    t=256; pad=80
    H=h+(-h)%t; W=w+(-w)%t
    border=((pad,pad+H-h),(pad,pad+W-w))
    dim=t+2*pad
    def tiles(arr):
        return np.lib.stride_tricks.sliding_window_view(arr,(dim,dim),axis=(0,1))[::t,::t]
    xx=tiles(np.pad(x,border,mode='symmetric'))
    r=tiles(np.pad(rgb,border+((0,0),),mode='symmetric'))
    rows,cols=np.nonzero(xx.any((-1,-2)))
    out=np.zeros((H,W),np.uint8)
    for j in range(0,len(rows),6):
        i,k=rows[j:j+6],cols[j:j+6]
        a=features(torch.tensor(r[i,k],device='cuda').float(),torch.tensor(xx[i,k,None],device='cuda').float())
        a=(a*64).clamp(0,255).round().div(64).contiguous(memory_format=torch.channels_last)
        probs=0
        for m in ms:
            with torch.autocast('cuda'): z=m(a).float().clamp(-12,12)
            probs=probs+combine(g,meta(a,z)).sigmoid()
        y=(F.pixel_shuffle(probs/5,8)[:,0,pad:-pad,pad:-pad]*255).round().byte().cpu().numpy()
        for l,b,v in zip(i,k,y):out[l*t:l*t+t,b*t:b*t+t]=v
    return out[:h,:w]

def run(mode):
    ms,g=models()
    archive=Archive(mode=='public')
    keys=split_ids('val',817)[:120] if mode=='stress' else ['%06d'%r[0] for r in np.load(CACHE/('holes6_'+mode+'.npy')) if r[2]<.65]
    dest=CACHE/('v8_'+mode)
    dest.mkdir(exist_ok=True)
    def read(k):
        rgb,_=archive.load(k)
        if mode=='stress':rgb=stress_rgb(k,rgb)
        x=evidence(rgb) if mode=='stress' else load_grid(mode,k)[0]
        b,p,d=data(k,mode)
        v=recover(b,p,d,lambda:rgb)
        return rgb,x,v
    t=time.time()
    jobs=deque()
    with ThreadPoolExecutor(3) as pool:
        for i,k in enumerate(keys):
            while len(jobs)<5 and i+len(jobs)<len(keys):
                jobs.append(pool.submit(read,keys[i+len(jobs)]))
            rgb,x,v=jobs.popleft().result()
            p=predict(ms,g,rgb,x)
            np.savez(dest/k,p=p,b=np.packbits(v))
            if i%30==0 or i+1==len(keys):print(mode,i+1,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:run(mode)
