"""V8 group-stratified OOF experts on native 8x8 cells."""
from native_data import *
import torch,time,json
from torch import nn
from torch.nn import functional as F
D=OUT/'v8'
D.mkdir(exist_ok=True)
torch.set_num_threads(2)

def folds():
    keys=split_ids('train')
    rows={r['ID']:r for r in csv.DictReader(open(ROOT/'data_split/train_split.csv'))}
    assert len(set(rows[k]['group'] for k in keys))==len(keys)==3750
    idx=sorted(range(len(keys)),key=lambda i:float(rows[keys[i]]['area_ratio']))
    a=np.zeros(len(keys),int)
    rng=np.random.default_rng(880)
    for j in range(0,len(idx),5):a[idx[j:j+5]]=rng.permutation(5)
    with open(D/'folds.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','group','fold'])
        for k,i in zip(keys,a):wr.writerow([k,rows[k]['group'],i+1])
    return np.repeat(a,3)

def features(rgb,x):
    # Float32 DCT. Test candidate quantization steps without assuming a JPEG quality.
    y=(rgb[:,:1]*.299+rgb[:,1:2]*.587+rgb[:,2:3]*.114).round()
    a=torch.arange(8,device=x.device).float()
    b=torch.cos((a+.5)*torch.pi*a[:,None]/8)*.5
    b[0]*=.70710678
    bank=(b[:,None,:,None]*b[None,:,None,:]).reshape(64,1,8,8)
    c=F.conv2d(y-128,bank,stride=8).abs()[:,1:]
    pool=lambda t:F.avg_pool2d(t,8)
    sat=((rgb==0)|(rgb==255)).float()
    chroma=rgb.amax(1,True)-rgb.amin(1,True)
    lap=(y-F.avg_pool2d(y,3,1,1)).abs()
    extra=[pool(sat),pool((chroma<=3).float()),pool(chroma)/64,pool(lap.clamp(max=12))/4,pool(y)/255]
    for q in [1,2,3,4,6,8,12,16]:
        z=c/q
        extra.append((z-z.round()).abs().mean(1,True)*4)
    extra.append((c<.65).float().mean(1,True))
    return torch.cat([F.pixel_unshuffle(x,8),*extra,c.log1p()/4,torch.zeros_like(extra[-1])],1)

def prepare():
    dest=CACHE/'feat8.npy'
    if dest.exists():return
    a=np.load(CACHE/'texture7.npy',mmap_mode='r')
    t=np.lib.format.open_memmap(CACHE/'feat8.tmp',mode='w+',shape=(len(a),208,40,40),dtype=np.uint8)
    for i in range(0,len(a),32):
        v=torch.tensor(a[i:i+32],device='cuda').permute(0,3,1,2).float()
        x=features(v[:,:3],v[:,4:])
        t[i:i+32]=torch.cat([(x*64).clamp(0,255).round(),F.pixel_unshuffle(v[:,3:4],8)],1).byte().cpu().numpy()
        if i%1600==0: print('features',i,flush=True)
    del t
    (CACHE/'feat8.tmp').replace(dest)

class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        def branch(n,ds):
            layers=[]
            for d in ds:
                layers.extend([nn.Conv2d(n,32,3,padding=d,dilation=d),nn.ReLU()])
                n=32
            return nn.Sequential(*layers,nn.Conv2d(32,64,1))
        self.local=branch(64,[1,1,1])
        self.wide=branch(64,[1,2,4,2,1])
        self.forensic=branch(144,[1,1,2,1])
    def forward(self,x):
        e=x[:,:64]
        return torch.stack([self.local(e),self.wide(e),self.forensic(x)],1)

def gate():
    return nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,3))

def meta(x,z):
    e=x[:,:64]
    def broad(t):return t.expand_as(e)
    return torch.stack([*z.unbind(1),e,broad(e.mean(1,True)),broad(x[:,64:67].mean(1,True)),broad(x[:,67:68]),broad(x[:,79:80])],-1)
def combine(g,u):
    return (g(u).softmax(-1)*u[...,:3]).sum(-1)

def train():
    torch.manual_seed(881)
    split=folds()
    prepare()
    a=torch.from_numpy(np.load(CACHE/'feat8.npy')).cuda()
    oof=[];start=time.time()
    for fold in range(5):
        train_ids=torch.tensor(np.where(split!=fold)[0],device='cuda')
        valid=np.where(split==fold)[0]
        m=Experts().to('cuda',memory_format=torch.channels_last)
        opt=torch.optim.AdamW(m.parameters(),lr=.002,fused=True)
        steps=2400
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.08)
        scaler=torch.amp.GradScaler('cuda',init_scale=512)
        for i in range(steps):
            ids=train_ids[torch.randint(len(train_ids),(24,),device='cuda')]
            r,c=np.random.default_rng(i+fold*steps).integers(0,17,2)
            pair=a[ids,:,r:r+24,c:c+24].float()
            x,y=pair[:,:144]/64,pair[:,144:]
            if i%3:
                field=F.interpolate(torch.randn(24,1,5,5,device='cuda'),size=24,mode='bilinear')
                x[:,:64]*=(field>-.65)*(torch.rand_like(y)<(.22+.78*torch.rand(24,1,1,1,device='cuda')))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                z=m(x.contiguous(memory_format=torch.channels_last))
                loss=F.binary_cross_entropy_with_logits(z,y[:,None].expand_as(z))
            scaler.scale(loss).backward()
            scaler.step(opt);scaler.update();sched.step()
            if (i+1)%1200==0: print(fold+1,i+1,round(time.time()-start,1),float(loss),flush=True)
        torch.save(m.state_dict(),D/f'fold{fold+1}.pt')
        m.eval()
        with torch.no_grad():
            for offset in range(0,len(valid),16):
                pair=a[valid[offset:offset+16]].float()
                y=pair[:,144:]
                for sparse in (False,True):
                    x=pair[:,:144]/64
                    if sparse:
                        field=F.interpolate(torch.randn(len(y),1,6,6,device='cuda'),size=40,mode='bilinear')
                        x[:,:64]*=(field>-.55)*(torch.rand_like(y)<.5)
                    with torch.autocast('cuda'): z=m(x.contiguous(memory_format=torch.channels_last)).float().clamp(-12,12)
                    # Equal number of pixel samples per held-out crop.
                    u=meta(x,z).reshape(len(y),-1,8)
                    idx=torch.randint(u.shape[1],(len(y),192),device='cuda')
                    b=torch.arange(len(y),device='cuda')[:,None]
                    oof.append(torch.cat([u[b,idx],y.flatten(1)[b,idx,None]],-1).half().cpu())
    del a
    o=torch.cat(oof)
    torch.save(o,CACHE/'oof8.pt')
    o=o.reshape(-1,9).float().cuda()
    g=gate().cuda()
    opt=torch.optim.AdamW(g.parameters(),lr=.004)
    for _ in range(1400):
        t=o[torch.randint(len(o),(4096,),device='cuda')]
        loss=F.binary_cross_entropy_with_logits(combine(g,t[:,:8]),t[:,8])
        opt.zero_grad();loss.backward();opt.step()
    torch.save(g.state_dict(),D/'gate.pt')
    print('OOF pixels',len(o),flush=True)
if __name__=='__main__':train()
