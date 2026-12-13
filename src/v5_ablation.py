"""Paired validation ablations from cached predictions. No holdout access."""
from native_data import OUT,CACHE,split_ids,csv,np
from cache_grid import load_grid
from clip_fill import support
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
def near(x,size):
    h,w=x.shape
    a=np.asarray(Image.fromarray(x*255).reduce(size))>0
    b=np.pad(a,1)
    return np.logical_or.reduce([b[i:i+a.shape[0],j:j+a.shape[1]] for i in range(3) for j in range(3)]).repeat(size,0).repeat(size,1)[:h,:w]

def inputs(k,split):
    x,y=load_grid(split,k)
    p=np.load(CACHE/('phase_'+split)/(k+'.npy'))
    if split=='public':
        with np.load(CACHE/'public_colour4000'/(k+'.npz')) as f: s=f['s']
    else: s=np.load(CACHE/'sat'/(k+'.npy'))
    s=np.unpackbits(s,count=p.size).reshape(p.shape).view(bool)
    a=np.where(near(x,8),p,0)
    z=support(a,s)
    if z is None or z.max()<90: z=np.zeros_like(a)
    else:
        z=z.repeat(4,0).repeat(4,1)[:p.shape[0],:p.shape[1]]
        z[~s]=0
    return x,y,p,a,z

def score(m,y):
    t=np.count_nonzero(m&y)
    fp=np.count_nonzero(m)-t
    g=np.count_nonzero(y)
    i=t/(g+fp) if g else float(fp==0)
    r=t/g if g else float(fp==0)
    return [fp,g-t,i,r,.7*i+.3*r]

def one(k):
    x,y,p,a,z=inputs(k,'val')
    base=(a>=105)|(z>=90)
    small=base.mean()<.01
    out=[]
    def add(label,m):
        out.append([k,label,int(small),*score(m,y)])
    add('v4',base)
    add('raw',p>=105)
    add('no_fill',a>=105)
    for cut in (95,99,100):
        add('fill'+str(cut),(a>=105)|(z>=cut))
    for cut in (55,85,125,165):
        add('cut'+str(cut),(a>=cut)|(z>=90))
    grid=np.load(OUT/'probs_grid'/(k+'.npy'))
    add('guard',base&((a>=165)|(grid>=25)|(z>=90)))
    add('small_guard',base&((a>=165)|(grid>=25)|(z>=90)) if small else base)
    add('small_expand',base|((a>=55)&(grid>=90)) if small else base)
    return out
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool, (OUT/'v5_ablation.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['ID','variant','small_prediction','fp','fn','iou','recall','score'])
        for i,rows in enumerate(pool.map(one,split_ids('val')),1):
            wr.writerows(rows)
            if i%150==0: print(i,flush=True)
