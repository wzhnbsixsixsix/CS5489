from final_v4 import *
torch.set_num_threads(2)
m=phase_model()
d=CACHE/'phase_public'
d.mkdir(exist_ok=True)
keys=[k for k in Archive(True).rows if not (d/(k+'.npy')).exists()]
for i,(k,x,y,rgb) in enumerate(inputs(keys,'public',m),1):
    p=predict(m,x,rgb=rgb)
    with (d/(k+'.tmp')).open('wb') as f: np.save(f,p)
    (d/(k+'.tmp')).replace(d/(k+'.npy'))
    if i%100==0: print(i,flush=True)
