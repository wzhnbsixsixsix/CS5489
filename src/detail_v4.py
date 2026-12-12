"""Native-resolution boundary model with JPEG chroma and multiscale gradient features."""
from grid_model import ColourNet
from native_data import OUT,CACHE
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
import time

class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.f=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.ReLU(),nn.Conv2d(width,width,3,padding=1))
    def forward(self,x):
        return F.relu(x+self.f(x))

class Detail(ColourNet):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.ReLU(),Residual(32))
        self.core=nn.Sequential(nn.Conv2d(32,48,3,stride=2,padding=1),nn.ReLU(),
             Residual(48),Residual(48),Residual(48),nn.Conv2d(48,64,3,padding=1),nn.PixelShuffle(2))
        self.final=nn.Sequential(nn.Conv2d(48,32,3,padding=1),nn.ReLU(),Residual(32),nn.Conv2d(32,1,1))
    def forward(self,x):
        rgb=x[:,:3]
        d=F.conv2d(rgb,self.diff,padding=1)
        sat=((rgb==0)|(rgb==255)).to(d.dtype)
        strength=d[:,4:8].abs()+d[:,8:12].abs()
        f=torch.cat([x[:,3:4].to(d.dtype)*3,sat,d.clamp(-6,6)/3,
                     d.clamp(-60,60)/30,(strength==0).to(d.dtype)],1)
        a=self.stem(f.contiguous(memory_format=torch.channels_last))
        return self.final(torch.cat([a,self.core(a)],1))

def train(steps=8200):
    torch.manual_seed(74)
    rng=np.random.default_rng(74)
    torch.set_num_threads(2)
    model=Detail().to('cuda',memory_format=torch.channels_last)
    data=torch.from_numpy(np.load(CACHE/'colour.npy')).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0012,steps,pct_start=.07)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    t=time.time()
    for i in range(1,steps+1):
        pair=data[torch.randint(len(data),(32,),device='cuda')]
        if rng.random()<.5: pair=pair.transpose(2,3)
        if rng.random()<.5: pair=pair.flip(2)
        if rng.random()<.5: pair=pair.flip(3)
        r,c=rng.integers(0,33,size=2)
        pair=pair[:,:,r:r+64,c:c+64].float()
        x,y=pair[:,[0,1,2,4]],pair[:,3:4]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            z=model(x.contiguous(memory_format=torch.channels_last))
            loss=F.binary_cross_entropy_with_logits(z[:,:,8:-8,8:-8],y[:,:,8:-8,8:-8])
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if i%500==0 or i==steps or i==10:
            print(i,float(loss),round(time.time()-t,1),flush=True)
            if i%2000==0 or i==steps: torch.save(model.state_dict(),OUT/f'detail_{i}.pt')
if __name__=='__main__':
    train()
