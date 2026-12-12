"""Sample image edges using only the annotated training split."""
from concurrent.futures import ThreadPoolExecutor
from native_data import CACHE, split_ids
from jpeg_grid import evidence, valid_colours
import numpy as np
import time
import argparse
from functools import partial


def chips(k, rgb=False):
    path = CACHE / (k+".npy")
    rng = np.random.default_rng(int(k)*17+29)
    x = np.load(path, mmap_mode='r')
    samples = []
    for i in [1,0,2]:
        mask = x[i,:,:,3]
        yy, xx = np.where((mask[1:,1:]!=mask[1:,:-1]) | (mask[1:,1:]!=mask[:-1,1:]))
        if len(yy) == 0 and i != 1:
            continue
        for j in range(3 if i == 1 else 1):
            if len(yy):
                u = rng.integers(len(yy))
                y, a = np.clip(np.array([yy[u],xx[u]]) - rng.integers(28,68,2),0,224)
            else:
                y, a = rng.integers(225, size=2)
            y,a=y//8*8,a//8*8
            patch = x[i,y:y+96,a:a+96]
            e = evidence(patch[:,:,:3])
            if rgb:
                samples.append(np.concatenate((patch.transpose(2,0,1), e[None]),axis=0))
            else:
                samples.append(np.stack((e,patch[:,:,3])))
    return np.stack(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb",action="store_true")
    args = parser.parse_args()
    keys = split_ids("train")
    valid_colours()
    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        blocks = []
        for index, arr in enumerate(pool.map(partial(chips,rgb=args.rgb), keys),1):
            blocks.append(arr)
            if index % 500 == 0:
                print(index, round(time.perf_counter()-start,1), flush=True)
    chips_all = np.concatenate(blocks)
    print(chips_all.shape, flush=True)
    path=CACHE/("aligned.npy" if args.rgb else "aligned_binary.npy")
    with path.with_suffix(".tmp").open("wb") as f:
        np.save(f,chips_all)
    path.with_suffix(".tmp").replace(path)

