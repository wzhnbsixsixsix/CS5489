from v8_eval import *
from PIL import Image
from cache_grid import load_grid
def additions(b,p,c):
    # Require a coherent cluster of additions within a local cell.
    x=(p>=c)&~b
    f=np.asarray(Image.fromarray(x.astype(np.uint8)*255).reduce(8))
    return x,f.repeat(8,0).repeat(8,1)[:b.shape[0],:b.shape[1]]
def trial(k,mode):
    b,p=load(k,mode)
    y=load_grid('val',k)[1]
    g=np.count_nonzero(y);n=np.count_nonzero(b);t=np.count_nonzero(b&y)
    out=[]
    for cut in (128,160,192,215):
        x,f=additions(b,p,cut)
        hist=np.bincount(f[x],minlength=256)[::-1].cumsum()[::-1]
        tp=np.bincount(f[x&(y!=0)],minlength=256)[::-1].cumsum()[::-1]
        for c in (64,128,192,224):
            nt=t+tp[c];nn=n+hist[c]
            out.append([.7*nt/(nn+g-nt)+.3*nt/g,nn-n])
    return out
def compare(mode):
    with ThreadPoolExecutor(3) as pool:a=np.array(list(pool.map(lambda k:trial(k,mode),keys(mode))))
    np.save(D/(mode+'_cluster.npy'),a)
    for z in ([a] if mode=='val' else [a[:60],a[60:]]):
        print(mode,z[:,:,0].mean(0).round(7).reshape(4,4),flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]: compare(mode)
