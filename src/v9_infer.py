"""Five-fold texture ensemble and boundary TTA. Store predictions only for the contour."""
from v9_tiles import *
from v9_train import Boundary,torch,F
from texture7 import Texture
import time

def model(ctor,file):
    m=ctor()
    m.load_state_dict(torch.load(D/file,weights_only=True,map_location='cpu'))
    return m.eval().to('cuda',memory_format=torch.channels_last)
def load_models():
    return [model(Texture,f'texture_fold{i}.pt') for i in range(1,6)],model(Boundary,'boundary.pt')

@torch.inference_mode()
def forward(chips,models):
    ensemble,ref=models
    pred=[]
    for i in range(0,len(chips),48):
        batch=torch.tensor(chips[i:i+48],device='cuda').float().contiguous(memory_format=torch.channels_last)
        x=batch[:,:4].contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda'):
            prior=sum(m(x)[0].float().sigmoid() for m in ensemble)/5
            prior=torch.maximum(prior,x[:,3:4])
            inp=torch.cat([x,prior],1)
            def run(z):return ref(z.contiguous(memory_format=torch.channels_last)).float().sigmoid()
            native=run(inp)
            mirrored=run(inp.flip(3)).flip(3)
            vertical=run(inp.flip(2)).flip(2)
            both=run(inp.flip((2,3))).flip((2,3))
            hard=run(batch[:,:5])
            data=torch.cat([native,(native+mirrored+vertical+both)*.25,hard,prior],1)
        assert torch.isfinite(data).all()
        pred.append((data[:,:,M:M+T,M:M+T]*255).round().byte().cpu().numpy())
    return np.concatenate(pred) if pred else np.empty((0,4,T,T),np.uint8)

def run(mode,models):
    directory=CACHE/('pred9_'+mode)
    directory.mkdir(exist_ok=True)
    keys=split_ids('val',seed=907) if mode=='val' else list(Archive(True).rows)
    keys=[k for k in keys if not (directory/(k+'.npz')).exists()]
    def read(k):
        with np.load(CACHE/('tiles9_'+mode)/(k+'.npz')) as z:
            return {n:z[n] for n in z.files}
    start=time.time()
    queue=deque()
    with ThreadPoolExecutor(2) as pool:
        for step,k in enumerate(keys):
            while len(queue)<4 and step+len(queue)<len(keys):
                queue.append(pool.submit(read,keys[step+len(queue)]))
            r=queue.popleft().result()
            chips=r['chips']
            b=chips[:,4].view(bool)
            core=b[:,M:M+T,M:M+T]
            dist=np.zeros(core.shape,np.uint8)
            for radius in (3,2,1):
                # A change in any neighbour within the Chebyshev radius.
                sub=b[:,M-radius:M+T+radius,M-radius:M+T+radius]
                pad=sub[:,:,radius:radius+T].copy()
                for u in range(2*radius+1):
                    pad|=sub[:,:,u:u+T]!=sub[:,:,radius:radius+T]
                # Compare horizontal and vertical extremes against current class.
                lo=np.logical_and.reduce([sub[:,:,u:u+T] for u in range(2*radius+1)])
                edge=np.logical_or.reduce([pad[:,u:u+T] for u in range(2*radius+1)]) & ~np.logical_and.reduce([lo[:,u:u+T] for u in range(2*radius+1)])
                dist[edge]=radius
            idx,yy,xx=np.where(dist>0)
            y=r['i'][idx]*T+yy;x=r['j'][idx]*T+xx
            valid=(y<r['h'])&(x<r['w'])
            idx,yy,xx=idx[valid],yy[valid],xx[valid]
            ind=idx,yy,xx
            pred=forward(chips,models)
            data=np.column_stack([core[ind],dist[ind],chips[idx,3,yy+M,xx+M],chips[idx,5,yy+M,xx+M],pred[idx,:,yy,xx]])
            gt=r['gt'][ind] if mode=='val' else np.empty(0)
            dest=directory/(k+'.npz')
            with dest.with_suffix('.tmp').open('wb') as f:
                np.savez(f,x=x[valid],y=y[valid],data=data,gt=gt,counts=r['counts'])
            dest.with_suffix('.tmp').replace(dest)
            if step%50==0 or step+1==len(keys):print(mode,step+1,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    models=load_models()
    for mode in sys.argv[1:]:
        assert mode in ('val','public')
        run(mode,models)
