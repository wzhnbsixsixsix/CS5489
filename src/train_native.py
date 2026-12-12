"""Train a native-resolution segmenter only on the fixed training partition."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import numpy as np
import torch
from native_data import CACHE, OUT, split_ids
from native_net import NativeNet, objective


def batches(keys, batch, size, seed):
    rng = np.random.default_rng(seed)
    paths = [CACHE/(key+".npy") for key in keys]
    while True:
        order = rng.permutation(3*len(keys))
        for start in range(0, len(order)-batch+1, batch):
            arr = np.empty((batch, size, size, 4), np.uint8)
            for i, j in enumerate(order[start:start+batch]):
                # Keep the original 8x8 phase. Flips retain local noise statistics.
                a = np.load(paths[j//3], mmap_mode="r")[j%3]
                y, x = rng.integers((320-size)//8+1, size=2)*8
                sample = a[y:y+size, x:x+size]
                if rng.random() < .5:
                    sample = sample[:, ::-1]
                if rng.random() < .5:
                    sample = sample[::-1]
                arr[i] = sample
            yield torch.from_numpy(arr).pin_memory()


def main(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    keys = split_ids("train")
    if not all((CACHE/(k+".npy")).exists() for k in keys):
        raise RuntimeError("Finish native_data.py before training")
    OUT.mkdir(exist_ok=True, parents=True)
    model = NativeNet().to("cuda", memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(torch.load(args.init, weights_only=True, map_location="cpu")["model"])
    print("parameters", sum(p.numel() for p in model.parameters()), "args", vars(args), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=.06, div_factor=8., final_div_factor=30.)
    scaler = torch.amp.GradScaler("cuda", init_scale=2048)
    stream = batches(keys, args.batch, args.size, args.seed)
    start = time.perf_counter()
    totals = torch.zeros(5, device="cuda")
    count = 0
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(next, stream)
        for step in range(1, args.steps+1):
            data = future.result().to("cuda", non_blocking=True).permute(0,3,1,2)
            future = pool.submit(next, stream)
            x = data[:,:3].contiguous(memory_format=torch.channels_last).float()
            y = data[:,3:4].float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = objective(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                pred = logits > 0
                totals += torch.stack([loss.detach(), (pred*y).sum(), pred.sum(), y.sum(), y.new_tensor(y.numel())])
                count += 1
            if step in (1, 20) or step % 100 == 0 or step == args.steps:
                l, tp, npred, ngt, n = totals.tolist()
                stats = dict(step=step, loss=round(l/count, 5),
                             train_patch_iou=round(tp/max(1, npred+ngt-tp), 5),
                             train_patch_recall=round(tp/max(1, ngt), 5),
                             edited_fraction=round(ngt/n, 4), lr=opt.param_groups[0]["lr"],
                             seconds=round(time.perf_counter()-start, 2),
                             peak_mb=round(torch.cuda.max_memory_allocated()/2**20))
                print(json.dumps(stats), flush=True)
                with (OUT/(args.run+"_history.jsonl")).open("a") as f:
                    f.write(json.dumps(stats)+"\n")
                totals.zero_()
                count = 0
            if step % args.save_every == 0 or step == args.steps or step == 100:
                dest = OUT / f"{args.run}_{step}.pt"
                tmp = dest.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(), step=step, config=vars(args)), tmp)
                tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="local")
    p.add_argument("--steps", type=int, default=750)
    p.add_argument("--save-every", type=int, default=750)
    p.add_argument("--size", type=int, default=192, choices=range(64,321,16))
    p.add_argument("--lr", type=float, default=.002)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init")
    main(p.parse_args())

