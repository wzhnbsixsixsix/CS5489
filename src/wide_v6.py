"""Wide-context completion learned on downsampled training masks only."""
from native_data import CACHE,OUT,split_ids,np
import torch
from torch import nn
from torch.nn import functional as F
import time

def model():
    layers=[]
    for j,d in enumerate([1,1,2,4,8,4,2,1,1]):
        layers += [nn.Conv2d(1 if j==0 else 32,32,3,padding=d,dilation=d),nn.ReLU()]
    return nn.Sequential(*layers,nn.Conv2d(32,1,1))

def train():
    torch.manual_seed(455)
    rng=np.random.default_rng(455)
    torch.set_num_threads(2)
    a=np.load(CACHE/'packed_train.npy')
    assert len(a)==3*len(split_ids('train'))
    # Sum 4x4 blocks using byte lookup.
    pop=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).reshape(256,2,4).sum(2,dtype=np.uint8)
    b=np.empty((len(a),2,80,80),np.uint8)
    for i in range(0,len(a),100):
        b[i:i+100]=pop[a[i:i+100]].reshape(-1,2,80,4,80).sum(3)
    data=torch.from_numpy(b).cuda().float()/16
    m=model().to('cuda',memory_format=torch.channels_last)
    steps=3800
    opt=torch.optim.AdamW(m.parameters(),lr=.0017,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0017,steps,pct_start=.07)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    t=time.time()
    for i in range(steps):
        pair=data[torch.randint(len(data),(24,),device='cuda')]
        if rng.random()<.5: pair=pair.transpose(2,3)
        if rng.random()<.5: pair=pair.flip(2)
        if rng.random()<.5: pair=pair.flip(3)
        x,y=pair.split(1,1)
        if rng.random()<.83:
            u=int(rng.choice([4,6,10,16]))
            z=F.interpolate(torch.randn(24,1,u,u,device='cuda'),size=80,mode='bilinear')
            keep=torch.rand(24,1,1,1,device='cuda')*.8+.2
            x=x*keep*(z>-(torch.rand_like(keep)*1.2+.15))
            x=(x*16+torch.rand_like(x)).floor()/16
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            logits=m(x.contiguous(memory_format=torch.channels_last))
            loss=F.binary_cross_entropy_with_logits(logits.float(),y)
        scaler.scale(loss).backward()
        scaler.step(opt);scaler.update();sched.step()
        if i%500==0: print(i,float(loss),time.time()-t,flush=True)
    torch.save(m.state_dict(),OUT/'wide_v6.pt')

@torch.inference_mode()
def infer(net,x):
    h,w=x.shape
    v=torch.as_tensor(x,device='cuda',dtype=torch.float32)[None,None]
    v=F.pad(v,(0,(-w)%4,0,(-h)%4),mode='replicate')
    p=F.avg_pool2d(v,4)
    r=net(p.half()).float().sigmoid()
    return (F.interpolate(r,scale_factor=4,mode='bilinear')[0,0,:h,:w]*255).round().byte().cpu().numpy()
def load():
    m=model()
    m.load_state_dict(torch.load(OUT/'wide_v6.pt',weights_only=True,map_location='cpu'))
    return m.eval().to('cuda',dtype=torch.half,memory_format=torch.channels_last)
if __name__=='__main__': train()
