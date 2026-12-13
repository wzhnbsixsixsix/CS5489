"""Five independent Texture runs. Each chip is scored by its excluded fold."""
from native_data import CACHE,OUT,ROOT,np,csv,split_ids
from texture7 import Texture,torch,nn,F
from jpeg_grid import valid_colours,evidence
from concurrent.futures import ThreadPoolExecutor
import time,json
D=OUT/'v9'
D.mkdir(exist_ok=True)
torch.set_num_threads(2)
def prepare():
    keys=split_ids('train')
    with open(OUT/'v8'/'folds.csv') as f: rows=list(csv.DictReader(f))
    assert keys==[r['ID'] for r in rows] and len({r['group'] for r in rows})==len(keys)==3750
    assert not set(keys)&set(split_ids('val'))
    fold=np.repeat([int(r['fold']) for r in rows],4)
    assert np.all(np.bincount(fold)[1:]==3000)
    valid_colours()
    def chips(k):
        a=np.load(CACHE/(k+'.npy'))
        rng=np.random.default_rng(int(k)*9+239)
        out=[]
        for i in [1,1,0,2]:
            m=a[i,:,:,3]
            yy,xx=np.where((m[1:,1:]!=m[1:,:-1])|(m[1:,1:]!=m[:-1,1:]))
            if len(yy):
                j=rng.integers(len(yy))
                y,x=np.clip(np.array([yy[j],xx[j]])-rng.integers(24,72,2),0,224)//8*8
            else:y,x=rng.integers(29,size=2)*8
            p=a[i,y:y+96,x:x+96]
            out.append(np.concatenate([p,evidence(p[:,:,:3])[...,None]],2))
        return np.stack(out)
    z=np.empty((15000,96,96,5),dtype=np.uint8)
    with ThreadPoolExecutor(4) as pool:
        for j,t in enumerate(pool.map(chips,keys)):z[j*4:j*4+4]=t
    np.save(CACHE/'train9.npy',z)
    np.save(CACHE/'fold9.npy',fold)
    return z,fold

def run():
    z,fold=prepare()
    data=torch.from_numpy(z).cuda().permute(0,3,1,2)
    oof=np.empty((len(z),96,96),np.uint8)
    t=time.time()
    for f in range(1,6):
        torch.manual_seed(1900+f)
        rng=np.random.default_rng(1900+f)
        train=torch.tensor(np.where(fold!=f)[0],device='cuda')
        val=np.where(fold==f)[0]
        model=Texture().to('cuda',memory_format=torch.channels_last)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,fused=True)
        steps=1500
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.09)
        scaler=torch.amp.GradScaler('cuda',init_scale=512)
        for i in range(steps):
            u,v=rng.integers(0,5,size=2)*8
            a=data[train[torch.randint(len(train),(16,),device='cuda')],:,u:u+64,v:v+64].float()
            if rng.random()<.5:a=a.flip(2)
            if rng.random()<.5:a=a.flip(3)
            if rng.random()<.5:a=a.transpose(2,3)
            x=a[:,[0,1,2,4]]
            y=a[:,3:4]
            if rng.random()<.45:
                field=F.interpolate(torch.randn(16,1,4,4,device='cuda'),size=64,mode='bilinear')
                x[:,3:4]*=(field>-.75)*(torch.rand_like(y)<(.3+.7*torch.rand(16,1,1,1,device='cuda')))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                logits,aux=model(x.contiguous(memory_format=torch.channels_last))
                loss=F.binary_cross_entropy_with_logits(logits[:,:,6:-6,6:-6],y[:,:,6:-6,6:-6])+.15*F.binary_cross_entropy_with_logits(aux,F.avg_pool2d(y,8))
            scaler.scale(loss).backward()
            scaler.step(opt);scaler.update();sched.step()
            if (i+1)%500==0:print(f,i+1,round(time.time()-t,1),float(loss),flush=True)
        torch.save(model.state_dict(),D/f'texture_fold{f}.pt')
        model.eval()
        with torch.no_grad(),torch.autocast('cuda'):
            for j in range(0,len(val),24):
                ids=val[j:j+24]
                x=data[ids][:,[0,1,2,4]].float()
                p=model(x.contiguous(memory_format=torch.channels_last))[0][:,0].float().sigmoid()
                assert torch.isfinite(p).all()
                oof[ids]=(p*255).round().byte().cpu().numpy()
        np.save(CACHE/f'oof9_{f}.npy',oof[val])
        print('OOF fold',f,len(val),flush=True)
    np.save(CACHE/'oof9.npy',oof)
if __name__=='__main__':run()
