"""Cache native predictions or export a validated ColourNet configuration."""
from grid_predict import inputs, predict, load_model, Archive, OUT, encode, decode, torch
from native_data import CACHE
from clip_fill import fill
import numpy as np
import argparse,csv

def clipped(rgb):
    s=np.zeros(rgb.shape[:2],bool)
    for c in range(3):
        s|=(rgb[:,:,c]==0)|(rgb[:,:,c]==255)
    return s

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--threshold',type=float)
    parser.add_argument('--support',type=int,default=101)
    args=parser.parse_args()
    archive=Archive(True)
    d=CACHE/'public_colour4000'
    d.mkdir(exist_ok=True)
    if args.threshold is None:
        torch.set_num_threads(2)
        model=load_model(OUT/'colour_4000.pt')
        for i,(k,x,_,rgb) in enumerate(inputs(list(archive.rows),'public',model),1):
            p=predict(model,x,rgb=rgb)
            np.savez(d/k,p=p,s=np.packbits(clipped(rgb)))
            if i%100==0: print(i,flush=True)
        return
    assert 0<args.threshold<1 and 0<args.support<=101
    path=OUT/f'colour4000_t{round(args.threshold*100)}_s{args.support}_submission.csv'
    with path.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['ID','Predicted'])
        changed=empty=0
        for k,row in archive.rows.items():
            with np.load(d/(k+'.npz')) as z:
                p=z['p']
                s=np.unpackbits(z['s'],count=p.size).reshape(p.shape).view(bool)
            assert p.shape==(int(row['height']),int(row['width']))
            q=fill(p,s,args.support) if args.support<=100 else p
            m=q>=int(np.ceil(args.threshold*255))
            changed+=int(np.any(m!=(p>=int(np.ceil(args.threshold*255)))))
            empty+=int(not m.any())
            rle=encode(m)
            assert np.array_equal(m,decode(rle,*p.shape))
            writer.writerow([k,rle])
    path.with_suffix('.tmp').replace(path)
    print(path,len(archive.rows),changed,empty)

if __name__=='__main__':
    main()
