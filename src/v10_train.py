"""OOF texture error correction. Classes are keep, remove FP, recover FN."""
from v9_oof import CACHE,OUT,torch,nn,F,np,time,split_ids,csv,ROOT
from phase_v4 import Phase
from v9_train import mine
D=OUT/"v10"
D.mkdir(exist_ok=True)
from detail_v4 import Residual
class Boundary(Phase):
    def __init__(self):
        super().__init__()
        self.stem[0]=nn.Conv2d(48,32,3,padding=1)
        self.core[4]=nn.Sequential(Residual(48),Residual(48))
        self.register_buffer('second',torch.tensor([[0.,0.,0.],[1.,-2.,1.],[0.,0.,0.]]).reshape(1,1,3,3))
        state=torch.load(OUT/'v9'/'boundary.pt',map_location='cpu',weights_only=True)
        self.stem[0]=nn.Conv2d(56,32,3,padding=1)
        state['stem.0.weight']=F.pad(state['stem.0.weight'],(0,0,0,0,0,8))
        self.final[-1]=nn.Conv2d(32,3,1)
        for name in ('final.3.weight','final.3.bias'):
            old=state[name]
            state[name]=torch.cat([torch.zeros_like(old),-old,old])
        self.load_state_dict(state)

    def forward(self,x,ablate=False):
        rgb=x[:,:3]
        d=F.conv2d(rgb,self.diff,padding=1)
        dt=d.dtype
        sat=((rgb==0)|(rgb==255)).to(dt)
        strength=d[:,4:8].abs()+d[:,8:12].abs()
        with torch.autocast('cuda',enabled=False):
            uv=F.conv2d(rgb.float(),self.uv.float()).round().to(dt)
        c=F.conv2d(uv,self.uvdiff,padding=1,groups=2)
        k=self.second.expand(2,1,3,3)
        curve=torch.cat([F.conv2d(uv,k,padding=1,groups=2),
                         F.conv2d(uv,k.transpose(2,3),padding=1,groups=2)],1)
        prior=x[:,4:5].to(dt)
        hard=(prior>=.4).to(dt)
        hints=torch.cat([prior,hard,F.avg_pool2d(prior,5,1,2),F.avg_pool2d(prior,13,1,6)],1)
        f=torch.cat([x[:,3:4].to(dt)*3,sat,d.clamp(-6,6)/3,d.clamp(-60,60)/30,
                     (strength==0).to(dt),c.clamp(-3,3),curve.clamp(-4,4)/2,hints],1)
        # Adjacent 2x interpolated chroma pairs imply two estimates
        # of the same central sample. Their difference is a third difference.
        def residual(z):
            u=F.pad(z,(1,1,0,0),mode='replicate')
            e=u[...,0:-2:2]-3*u[...,1:-1:2]+3*u[...,2::2]-u[...,3::2]
            return e.repeat_interleave(2,-1)
        h=residual(uv)
        v=residual(uv.transpose(2,3)).transpose(2,3)
        r=torch.cat([h,v],1)
        aux=torch.cat([r.clamp(-6,6)/3,(r.abs()>3).to(dt)],1)
        f=torch.cat([f,torch.zeros_like(aux) if ablate else aux],1)
        a=self.stem(f.contiguous(memory_format=torch.channels_last))
        keep,remove,add=self.final(torch.cat([a,self.core(a)],1)).float().chunk(3,1)
        b=x[:,4:5]>=.4
        return torch.cat([keep,remove.masked_fill(~b,-1e4),add.masked_fill(b,-1e4)],1)

def train():
    rng=np.random.default_rng(1010)
    torch.manual_seed(1010)
    a=np.load(CACHE/'train9.npy')
    p=np.load(CACHE/'oof9.npy')
    fold=np.load(CACHE/'fold9.npy')
    for i in range(1,6):
        assert np.array_equal(p[fold==i],np.load(CACHE/f'oof9_{i}.npy'))
    pools=mine(a,p)
    data=torch.from_numpy(np.concatenate([a,p[...,None]],3)).cuda()
    # One loss per image crop. FP/FN mining is limited to a subset of each batch.
    m=Boundary().to('cuda',memory_format=torch.channels_last)
    steps=3600
    opt=torch.optim.AdamW(m.parameters(),lr=.00038,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00038,steps,pct_start=.08)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    t=time.time()
    offsets=torch.arange(64,device='cuda')
    for i in range(steps):
        batches=[]
        for pool,n in zip(pools,[7,7,4,6]):
            rows=pool[rng.integers(len(pool),size=n)].copy()
            if len(batches)>1: rows[:,1:]=rng.integers(5,size=(n,2))
            batches.append(rows)
        idx,r,c=torch.as_tensor(np.concatenate(batches),device='cuda').T
        block=data[idx[:,None,None],r[:,None,None]*8+offsets[None,:,None],c[:,None,None]*8+offsets].permute(0,3,1,2).float()
        if rng.random()<.5:block=block.transpose(2,3)
        if rng.random()<.5:block=block.flip(2)
        if rng.random()<.5:block=block.flip(3)
        rgb=block[:,:3]
        y=block[:,3:4]
        ev=block[:,4:5]
        prior=torch.maximum(block[:,5:6]/255,ev)
        if rng.random()<.25:prior=(prior>rng.uniform(.32,.60)).float()
        x=torch.cat([rgb,ev,prior],1)
        edge=F.max_pool2d(y,7,1,3)+F.max_pool2d(-y,7,1,3)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            logits=m(x.contiguous(memory_format=torch.channels_last)).float()
        sl=(slice(None),slice(None),slice(8,-8),slice(8,-8))
        logits,y,edge=logits[sl],y[sl],edge[sl]
        b=prior[sl]>=.4
        target=(b & (y==0)).long()+2*(~b & (y==1)).long()
        ce=F.cross_entropy(logits,target[:,0],reduction="none")[:,None]
        pr=logits.softmax(1)
        q=pr[:,2:3]+pr[:,:1]*b
        tp=(q*y).sum((1,2,3))
        gt=y.sum((1,2,3))
        iou=(tp+10)/(gt+q.sum((1,2,3))-tp+10)
        recall=(tp+10)/(gt+10)
        loss=.3*ce.mean()+.4*(1-iou.mean())+.2*(ce*edge).sum()/(edge.sum()+1)+.1*(1-recall.mean())
        scaler.scale(loss).backward()
        scaler.step(opt);scaler.update();sched.step()
        if (i+1)%600==0:
            print(i+1,float(loss),round(time.time()-t,1),flush=True)
    torch.save(m.state_dict(),D/'corrector.pt')
if __name__=='__main__':train()

