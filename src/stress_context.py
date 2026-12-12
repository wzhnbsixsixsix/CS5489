from context_predict import *
from grid_predict import predict as grid, load_model
def test():
    model=load_model(OUT/'grid_3000.pt')
    result=[]
    for k in split_ids('val')[:150]:
        x,y=load_grid('val',k)
        rng=np.random.default_rng(int(k))
        x=x*(rng.integers(256,size=x.shape,dtype=np.uint8)<96)
        p=grid(model,x)
        q=np.load(CACHE/'ctx_stress'/(k+'.npy'))
        g=np.count_nonzero(y)
        row=[]
        for m in [p>=90,q>=102,(p>=90)|(q>=180)]:
            t=np.count_nonzero(m&y)
            row.append(.7*t/(g+np.count_nonzero(m)-t)+.3*t/g)
        result.append(row)
    print(np.mean(result,0))
if __name__=='__main__':
    torch.set_num_threads(2)
    test()
