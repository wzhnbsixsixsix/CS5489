"""Native-resolution OOF boundary refiner."""
from v9_oof import D,CACHE,OUT,torch,nn,F,np,time,split_ids,csv,ROOT
from phase_v4 import Phase
from detail_v4 import Residual
class Boundary(Phase):
    def __init__(self):
        super().__init__()
        self.stem[0]=nn.Conv2d(48,32,3,padding=1)
        self.core[4]=nn.Sequential(Residual(48),Residual(48))
        self.register_buffer('second',torch.tensor([[0.,0.,0.],[1.,-2.,1.],[0.,0.,0.]]).reshape(1,1,3,3))
    def forward(self,x):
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
        a=self.stem(f.contiguous(memory_format=torch.channels_last))
        return self.final(torch.cat([a,self.core(a)],1))

def mine(a,p):
    # Select one centre per crop and error type. The folds are already excluded.
    rng=np.random.default_rng(923)
    pools=[[],[],[],[]]
    for i in range(len(a)):
        y=a[i,:,:,3].view(bool)
        pred=(p[i]>=102)|(a[i,:,:,4]>0)
        for j,err in enumerate([pred&~y,y&~pred]):
            yy,xx=np.where(err[8:88,8:88])
            if len(yy):
                h=rng.integers(len(yy))
                r,c=np.clip((np.array([yy[h],xx[h]])+8-rng.integers(20,44,2))//8,0,4)
                pools[j].append((i,r,c))
        if y.any() and a[i,:,:,4].sum()<.55*y.sum():
            pools[2].append((i,2,2))
        pools[3].append((i,2,2))
    print('mining pools',list(map(len,pools)),flush=True)
    return [np.asarray(rows) for rows in pools]

def train():
    rng=np.random.default_rng(901)
    torch.manual_seed(901)
    a=np.load(CACHE/'train9.npy')
    p=np.load(CACHE/'oof9.npy')
    fold=np.load(CACHE/'fold9.npy')
    for i in range(1,6):
        assert np.array_equal(p[fold==i],np.load(CACHE/f'oof9_{i}.npy'))
    pools=mine(a,p)
    data=torch.from_numpy(np.concatenate([a,p[...,None]],3)).cuda()
    # One loss per image crop. FP/FN mining is limited to a subset of each batch.
    m=Boundary().to('cuda',memory_format=torch.channels_last)
    steps=6400
    opt=torch.optim.AdamW(m.parameters(),lr=.0013,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0013,steps,pct_start=.08)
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
        bce=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
        q=logits.sigmoid()
        tp=(q*y).sum((1,2,3))
        gt=y.sum((1,2,3))
        iou=(tp+10)/(gt+q.sum((1,2,3))-tp+10)
        recall=(tp+10)/(gt+10)
        loss=.3*bce.mean()+.4*(1-iou.mean())+.2*(bce*edge).sum()/(edge.sum()+1)+.1*(1-recall.mean())
        scaler.scale(loss).backward()
        scaler.step(opt);scaler.update();sched.step()
        if (i+1)%800==0:
            print(i+1,float(loss),round(time.time()-t,1),flush=True)
    torch.save(m.state_dict(),D/'boundary.pt')
if __name__=='__main__':train()

