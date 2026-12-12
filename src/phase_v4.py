"""Refine the edge model with integer chroma differences on aligned JPEG crops."""
from detail_v4 import Detail,torch,nn,F,CACHE,OUT,time,np

class Phase(Detail):
    def __init__(self):
        super().__init__()
        self.stem[0]=nn.Conv2d(40,32,3,padding=1)
        self.register_buffer('uv',torch.tensor([[-.168736,-.331264,.5],[.5,-.418688,-.081312]]).view(2,3,1,1))
        self.register_buffer('uvdiff',torch.cat([self.diff[:4,:1]*4]*2,dim=0))
    def forward(self,x):
        rgb=x[:,:3]
        d=F.conv2d(rgb,self.diff,padding=1)
        sat=((rgb==0)|(rgb==255)).to(d.dtype)
        strength=d[:,4:8].abs()+d[:,8:12].abs()
        with torch.autocast('cuda',enabled=False):
            uv=F.conv2d(rgb.float(),self.uv.float()).round().to(d.dtype)
        c=F.conv2d(uv,self.uvdiff,padding=1,groups=2)
        f=torch.cat([x[:,3:4].to(d.dtype)*3,sat,d.clamp(-6,6)/3,
                     d.clamp(-60,60)/30,(strength==0).to(d.dtype),c.clamp(-3,3)],1)
        a=self.stem(f.contiguous(memory_format=torch.channels_last))
        return self.final(torch.cat([a,self.core(a)],1))

def train():
    torch.manual_seed(418)
    rng=np.random.default_rng(418)
    torch.set_num_threads(2)
    model=Phase()
    state=torch.load(OUT/'detail_8200.pt',weights_only=True,map_location='cpu')
    state['stem.0.weight']=F.pad(state['stem.0.weight'],(0,0,0,0,0,8))
    model.load_state_dict(state,strict=False)
    model=model.to('cuda',memory_format=torch.channels_last)
    data=torch.from_numpy(np.load(CACHE/'aligned.npy')).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00055,weight_decay=.002,fused=True)
    steps=6000
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00055,steps,pct_start=.06)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    t=time.time()
    for i in range(1,steps+1):
        pair=data[torch.randint(len(data),(24,),device='cuda')]
        if rng.random()<.5: pair=pair.transpose(2,3)
        if rng.random()<.5: pair=pair.flip(2)
        if rng.random()<.5: pair=pair.flip(3)
        r,c=rng.integers(0,5,size=2)*8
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
        if i%500==0 or i==10:
            print(i,float(loss),round(time.time()-t,1),flush=True)
    torch.save(model.state_dict(),OUT/'phase_6000.pt')

if __name__=='__main__':
    train()

