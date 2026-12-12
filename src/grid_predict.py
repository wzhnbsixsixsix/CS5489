"""Whole-image evaluation and export. No labelled test examples are used."""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
import numpy as np
import torch
from cache_grid import load_grid
from grid_model import GridNet, ColourNet
from native_data import Archive, OUT, split_ids, encode, decode

TILE, HALO = 192, 16
THRESHOLDS = np.array([3,6,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95])
CUTS = (THRESHOLDS*255+99)//100


def load_model(weights):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = ColourNet() if "diff" in state else GridNet()
    model.load_state_dict(state)
    return model.eval().to("cuda", dtype=torch.float16, memory_format=torch.channels_last)


@torch.inference_mode()
def predict(model, x, tta=False, rgb=None):
    h,w = x.shape
    t,m = TILE,HALO
    h1,w1 = h+(-h)%t, w+(-w)%t
    padded = np.pad(x, ((m,m+h1-h),(m,m+w1-w)), mode="symmetric")
    tiles = np.lib.stride_tricks.sliding_window_view(padded,(t+2*m,t+2*m))[::t,::t]
    rows, cols = np.nonzero(tiles.any(axis=(-1,-2)))
    if rgb is not None:
        colour = np.pad(rgb, ((m,m+h1-h),(m,m+w1-w),(0,0)),mode="symmetric")
        colours = np.lib.stride_tricks.sliding_window_view(
            colour,(t+2*m,t+2*m),axis=(0,1))[::t,::t]
    output = np.zeros((h1,w1),np.uint8)
    for off in range(0,len(rows),32):
        ys,xs = rows[off:off+32],cols[off:off+32]
        arr = tiles[ys,xs,None]
        if rgb is not None:
            arr = np.concatenate((colours[ys,xs],arr),axis=1)
        batch = torch.from_numpy(arr).to('cuda',dtype=torch.float16,memory_format=torch.channels_last)
        prob = model(batch).float().sigmoid()
        if tta:
            for dim in [(2,),(3,),(2,3)]:
                prob.add_(model(batch.flip(dim)).float().sigmoid().flip(dim))
            prob.mul_(.25)
        pred = (prob[:,0,m:m+t,m:m+t]*255).round().byte().cpu().numpy()
        for y,a,p in zip(ys,xs,pred):
            output[y*t:y*t+t,a*t:a*t+t] = p
    pred = output[:h,:w]
    pred[x!=0] = 255
    return pred


def scores(prob,y):
    gt = np.count_nonzero(y)
    # Only nonzero predictions affect the positive threshold sweep.
    nz = prob!=0
    pred = np.bincount(prob[nz], minlength=256)[::-1].cumsum()[::-1][CUTS]
    tp = np.bincount(prob[y!=0], minlength=256)[::-1].cumsum()[::-1][CUTS]
    if gt==0:
        iou = recall = (pred==0).astype(float)
    else:
        iou = tp/(pred+gt-tp)
        recall = tp/gt
    return np.stack([iou,recall,.7*iou+.3*recall],axis=1)


def inputs(keys,split,model):
    archive = Archive(split=="public") if isinstance(model,ColourNet) else None
    def load(k):
        x,y=load_grid(split,k)
        if archive is None:
            return k,x,y,None
        from PIL import Image
        import io
        with Image.open(io.BytesIO(archive.z.read(archive.names[k]))) as im:
            rgb=np.asarray(im.convert("RGB"))
        assert rgb.shape[:2]==x.shape
        return k,x,y,rgb
    todo=deque()
    with ThreadPoolExecutor(4) as pool:
        for k in keys:
            todo.append(pool.submit(load,k))
            if len(todo)>=8:
                yield todo.popleft().result()
        while todo:
            yield todo.popleft().result()


def evaluate(model, args):
    keys = split_ids("val")[:args.limit]
    metrics, diagnostics = [], []
    t = time.perf_counter()
    directory = OUT/("probs_"+args.name)
    if args.cache:
        directory.mkdir(exist_ok=True)
    for i,(k,x,y,rgb) in enumerate(inputs(keys,"val",model),1):
        prob = predict(model,x,args.tta,rgb)
        if args.cache:
            np.save(directory/(k+".npy"),prob)
        metrics.append(scores(prob,y))
        gt = np.count_nonzero(y)
        raw = np.count_nonzero(x)
        tp = np.count_nonzero(x&y)
        diagnostics.append((k,gt,gt/y.size,raw-tp,tp/max(1,gt)))
        if i%100==0 or i in (20,len(keys)):
            a=np.mean(metrics,axis=0)
            b=int(np.argmax(a[:,2]))
            print(i, round(time.perf_counter()-t,1),THRESHOLDS[b],a[b],flush=True)
    save_report(args.name,metrics,diagnostics, args.weights.name, args.tta)


def save_report(name,metrics,diagnostics,checkpoint,tta):
    a=np.array(metrics)
    avg=a.mean(axis=0)
    b=int(np.argmax(avg[:,2]))
    with open(OUT/(name+"_thresholds.csv"),"w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["threshold","iou","recall","score"])
        for th,row in zip(THRESHOLDS,avg):
            wr.writerow([th/100,*row])
    with open(OUT/(name+"_per_image.csv"),"w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["ID","pixels","area","raw_fp","raw_recall","iou","recall","score"])
        for info,row in zip(diagnostics,a[:,b]):
            wr.writerow([*info,*row])
    areas=np.array([d[2] for d in diagnostics])
    report=dict(count=len(a),checkpoint=checkpoint,tta=tta,threshold=THRESHOLDS[b]/100,
                miou=avg[b,0],mrecall=avg[b,1],score=avg[b,2],
                images_with_raw_fp=sum(int(d[3]>0) for d in diagnostics),buckets=[])
    for lo,hi in [(0,.01),(.01,.05),(.05,.2),(.2,1.01)]:
        subset=a[(areas>=lo)&(areas<hi),b]
        if len(subset):
            report["buckets"].append(dict(min_area=lo,n=len(subset),score=subset[:,2].mean()))
    print(json.dumps(report,indent=2))
    (OUT/(name+"_summary.json")).write_text(json.dumps(report,indent=2)+"\n")


def export(model,args):
    if args.threshold is None or not 0<args.threshold<1:
        raise ValueError("Supply the validated threshold")
    archive = Archive(True)
    path = OUT/(args.name+"_submission.csv")
    with path.with_suffix(".tmp").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["ID","Predicted"])
        for i,(k,x,_,rgb) in enumerate(inputs(list(archive.rows),"public",model),1):
            row=archive.rows[k]
            assert x.shape==(int(row["height"]),int(row["width"]))
            mask = predict(model,x,args.tta,rgb)>=int(np.ceil(args.threshold*255))
            rle=encode(mask)
            assert np.array_equal(decode(rle,*x.shape),mask)
            wr.writerow([k,rle])
            if i%100==0:
                print(i,flush=True)
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["val","export"])
    p.add_argument("--name",default="grid")
    p.add_argument("--weights",type=Path,default=OUT/"grid_3000.pt")
    p.add_argument("--limit",type=int,default=750)
    p.add_argument("--threshold",type=float)
    p.add_argument("--tta",action="store_true")
    p.add_argument("--cache",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    model=load_model(args.weights)
    (evaluate if args.mode=="val" else export)(model,args)

