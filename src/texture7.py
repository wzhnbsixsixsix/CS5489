"""V7: texture + luminance DCT + evidence U-Net, native 8x8 alignment."""
from native_data import CACHE,OUT,split_ids,np
from jpeg_grid import evidence,valid_colours
from concurrent.futures import ThreadPoolExecutor
import torch,time
from torch import nn
from torch.nn import functional as F

def prepare():
    keys=split_ids('train')
    valid_colours()
    path=CACHE/'texture7.npy'
    if path.exists(): return
    def pack(k):
        a=np.load(CACHE/(k+'.npy'))
        x=evidence(a[...,:3])
        return np.concatenate([a,x[...,None]],axis=3)
    dest=np.lib.format.open_memmap(CACHE/'texture7.tmp',mode='w+',dtype='uint8',shape=(len(keys)*3,320,320,5))
    with ThreadPoolExecutor(4) as pool:
        for i,r in enumerate(pool.map(pack,keys)):
            dest[3*i:3*i+3]=r
            if i%1000==0:print('packed',i,flush=True)
    dest.flush()
    del dest
    (CACHE/'texture7.tmp').replace(path)

def conv(i,o,s=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride=s,padding=1,bias=False),nn.BatchNorm2d(o),nn.SiLU())
class Texture(nn.Module):
    def __init__(self):
        super().__init__()
        a=torch.arange(8).float()
        b=torch.cos((a+.5)*torch.pi*a[:,None]/8)*.5
        b[0]/=2**.5
        self.register_buffer('dct',(b[:,None,:,None]*b[None,:,None,:]).reshape(64,1,8,8))
        f=torch.tensor([[.299,.587,.114],[1.,-1.,0.],[0.,-1.,1.]])
        k=torch.zeros(4,3,3);k[:,1,1]=1
        k[range(4),[0,2,1,1],[1,1,0,2]]=-1
        self.register_buffer('diff',(f[:,None,:,None,None]*k[None,:,None]).reshape(12,3,3,3))
        self.s0=nn.Sequential(conv(32,24),conv(24,24))
        self.s1=nn.Sequential(conv(24,32,2),conv(32,32))
        self.s2=nn.Sequential(conv(32,48,2),conv(48,48))
        self.s3=nn.Sequential(conv(48,64,2))
        self.body=nn.Sequential(conv(128,64),conv(64,64),conv(64,64),conv(64,64))
        self.up2=nn.Sequential(conv(112,48),conv(48,48))
        self.up1=nn.Sequential(conv(80,32),conv(32,32))
        self.up0=nn.Sequential(conv(56,24),conv(24,24),nn.Conv2d(24,1,1))
        self.aux=nn.Conv2d(64,1,1)
    def forward(self,x):
        rgb=x[:,:3]
        y=(rgb[:,0:1]*.299+rgb[:,1:2]*.587+rgb[:,2:3]*.114).round()
        d=F.conv2d(rgb,self.diff,padding=1)
        freq=F.conv2d(y-128,self.dct,stride=8).abs()
        freq=(freq+1).log().clamp(max=5)
        f=torch.cat([d.clamp(-5,5)/3,d.clamp(-60,60)/30,(rgb==0).to(d.dtype),
             (rgb==255).to(d.dtype),y.to(d.dtype)/128-1,x[:,3:4].to(d.dtype)*3],1)
        a=self.s0(f.contiguous(memory_format=torch.channels_last))
        b=self.s1(a); c=self.s2(b)
        z=self.body(torch.cat([self.s3(c),freq],1))
        def join(t,skip):
            return torch.cat([F.interpolate(t,scale_factor=2,mode='nearest'),skip],1)
        out=self.up0(join(self.up1(join(self.up2(join(z,c)),b)),a))
        return out,self.aux(z)

def train():
    prepare()
    torch.set_num_threads(2);torch.manual_seed(640)
    rng=np.random.default_rng(640)
    data=np.load(CACHE/'texture7.npy',mmap_mode='r')
    m=Texture().to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,fused=True)
    steps=6300; B=12
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.08)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    t=time.time()
    for i in range(1,steps+1):
        ids=rng.integers(len(data),size=B)
        r,c=rng.integers(0,25,2)*8
        pair=torch.from_numpy(data[ids,r:r+128,c:c+128]).cuda().permute(0,3,1,2).float()
        if rng.random()<.5:pair=pair.transpose(2,3)
        if rng.random()<.5:pair=pair.flip(2)
        if rng.random()<.5:pair=pair.flip(3)
        rgb,y,x=pair[:,:3],pair[:,3:4],pair[:,4:5]
        if rng.random()<.75:
            size=int(rng.choice([3,5,9,16]))
            a=F.interpolate(torch.randn(B,1,size,size,device='cuda'),size=128,mode='bilinear')
            drop=a<-(torch.rand(B,1,1,1,device='cuda')*1.3+.12)
            if rng.random()<.6:
                gray=(rgb[:,0:1]*.299+rgb[:,1:2]*.587+rgb[:,2:3]*.114).round()
                rgb=torch.where(drop,gray,rgb)
            x=x*(~drop)*(torch.rand_like(x)<(.18+.82*torch.rand(B,1,1,1,device='cuda')))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            z,aux=m(torch.cat([rgb,x],1))
            loss=F.binary_cross_entropy_with_logits(z[:,:,8:-8,8:-8],y[:,:,8:-8,8:-8])+.2*F.binary_cross_entropy_with_logits(aux,F.avg_pool2d(y,8))
        scaler.scale(loss).backward()
        scaler.step(opt);scaler.update();sched.step()
        if i%500==0 or i in [1,steps]:print(i,float(loss),round(time.time()-t,1),flush=True)
        if i in (3000,steps):torch.save(m.state_dict(),OUT/f'texture7_{i}.pt')
if __name__=='__main__': train()
