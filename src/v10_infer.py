"""Evaluate corrections on the exact V9 candidate coordinates."""
from v9_infer import model, Texture, torch, T, M, CACHE, OUT, np, Archive, split_ids, ThreadPoolExecutor, sys, time
from v10_train import Boundary,D
import hashlib

def digest():
    return hashlib.sha256((D/'corrector.pt').read_bytes()).hexdigest()

@torch.inference_mode()
def forward(chips,ensemble,ref,ablation):
    pred=[]
    for start in range(0,len(chips),48):
        x=torch.tensor(chips[start:start+48,:4],device='cuda').float().contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda'):
            prior=sum(m(x)[0].float().sigmoid() for m in ensemble)/5
            prior=torch.maximum(prior,x[:,3:4])
            inp=torch.cat([x,prior],1)
            def run(axes,drop):
                z=inp.flip(axes) if axes else inp
                logits=ref(z.contiguous(memory_format=torch.channels_last),drop)
                q=logits.softmax(1)
                p=q[:,2:3]+q[:,:1]*(z[:,4:5]>=.4)
                return p.flip(axes) if axes else p
            views=[(),(2,3)]
            data=[sum(run(ax,drop) for ax in views)/len(views) for drop in ([False,True] if ablation else [False])]
            data=torch.cat(data+[prior],1)[:,:,M:M+T,M:M+T]
        assert torch.isfinite(data).all()
        pred.append((data*255).round().byte().cpu().numpy())
    return np.concatenate(pred)

def run(mode,ens,ref):
    assert mode in ('val','public')
    directory=CACHE/('pred10_'+mode)
    directory.mkdir(exist_ok=True)
    keys=split_ids('val',seed=907) if mode=='val' else list(Archive(True).rows)
    sig=digest()
    def read(k):
        with np.load(CACHE/('tiles9_'+mode)/(k+'.npz')) as r, np.load(CACHE/('pred9_'+mode)/(k+'.npz')) as f:
            y,x,z=f['y'],f['x'],f['data']
            lut=np.full(((int(r['h'])+T-1)//T,(int(r['w'])+T-1)//T),-1)
            lut[r['i'],r['j']]=np.arange(len(r['i']))
            idx=lut[y//T,x//T]
            assert (idx>=0).all()
            chips=r['chips']
            assert np.array_equal(chips[idx,4,y%T+M,x%T+M],z[:,0])
            return chips,idx,y%T,x%T,z[:,7]
    start=time.time()
    with ThreadPoolExecutor(2) as pool:
        for j in range(0,len(keys),10):
            for k,(chips,idx,y,x,p) in zip(keys[j:j+10],pool.map(read,keys[j:j+10])):
                data=forward(chips,ens,ref,mode=='val')[idx,:,y,x]
                assert np.abs(data[:,-1].astype(int)-p).max(initial=0)<=1
                np.savez(directory/(k+'.npz'),q=data[:,:-1],sig=sig)
            if j%50==0 or j+10>=len(keys):print(mode,j+10,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    ens=[model(Texture,f'texture_fold{i}.pt') for i in range(1,6)]
    ref=model(Boundary,D/'corrector.pt')
    for mode in sys.argv[1:]:run(mode,ens,ref)
