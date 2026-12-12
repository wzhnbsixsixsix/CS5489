"""Multiscale completion trained on the training split with missing colour evidence."""
from native_data import CACHE, OUT, split_ids
from jpeg_grid import evidence,valid_colours
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def pack(k):
    a=np.load(CACHE/(k+'.npy'))
    x=evidence(a[...,:3])
    return np.packbits(np.stack([x,a[...,3]],1),axis=-1)

def net():
    layers=[nn.PixelUnshuffle(4)]
    for i,d in enumerate([1,1,2,4,2,1,1]):
        layers.extend([nn.Conv2d(16 if not i else 32,32,3,padding=d,dilation=d), nn.ReLU()])
    return nn.Sequential(*layers,nn.Conv2d(32,16,1),nn.PixelShuffle(4))

def train():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    path=CACHE/'packed_train.npy'
    if not path.exists():
        valid_colours()
        with ThreadPoolExecutor(4) as pool:
            a=np.concatenate(list(pool.map(pack,split_ids('train'))))
        np.save(path,a)
    data=torch.from_numpy(np.load(path)).cuda()
    model=net().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,fused=True)
    steps=3200
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.06)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    bits=2**torch.arange(7,-1,-1,device='cuda',dtype=torch.uint8)
    rng=np.random.default_rng(42)
    B=20
    for i in range(steps):
        r,c=rng.integers(0,17,2)
        z=data[torch.randint(len(data),(B,),device='cuda'),:,r*8:r*8+192,c:c+24]
        z=((z.unsqueeze(-1)&bits)>0).flatten(-2).float()
        if rng.random()<.5: z=z.transpose(2,3)
        if rng.random()<.5: z=z.flip(2)
        if rng.random()<.5: z=z.flip(3)
        x,y=z.split(1,1)
        if rng.random()<.7:
            keep=torch.rand(B,1,1,1,device='cuda')*.85+.15
            x=x*(torch.rand_like(x)<keep)
            if rng.random()<.65:
                field=F.interpolate(torch.randn(B,1,int(rng.choice([6,12,24])),12,device='cuda'),size=(192,192),mode='bilinear')
                x=x*(field>-.95)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            logits=model(x.contiguous(memory_format=torch.channels_last))
            loss=F.binary_cross_entropy_with_logits(logits.float(),y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (i+1)%400==0:
            print(i+1,loss.item(),flush=True)
            torch.save(model.state_dict(),OUT/'context.pt')
if __name__=='__main__':
    train()

