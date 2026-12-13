from v5 import masks,split_ids,CACHE,np,ThreadPoolExecutor
def cache(k):
    m,y=masks(k,'val')
    np.save(CACHE/'v6_base'/(k+'.npy'),np.packbits(m))
(CACHE/'v6_base').mkdir(exist_ok=True)
with ThreadPoolExecutor(3) as pool: list(pool.map(cache,split_ids('val')))
