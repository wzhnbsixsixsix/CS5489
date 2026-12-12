"""Complete the foreground from sparse JPEG-incompatible colours on the pixel grid."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from native_data import OUT, CACHE


class GridNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1,16,3,padding=1), nn.ReLU())
        self.core = nn.Sequential(nn.Conv2d(16,24,3,stride=2,padding=1), nn.ReLU(),
                                  nn.Conv2d(24,32,3,padding=1), nn.ReLU(),
                                  nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
                                  nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
                                  nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
                                  nn.Conv2d(32,64,3,padding=1), nn.PixelShuffle(2))
        self.final = nn.Sequential(nn.Conv2d(32,16,3,padding=1),nn.ReLU(),
                                   nn.Conv2d(16,16,3,padding=1),nn.ReLU(),
                                   nn.Conv2d(16,1,1))

    def forward(self, x):
        a = self.stem(x)
        return self.final(torch.cat((a, self.core(a)), dim=1))


class ColourNet(GridNet):
    """Combine incompatible colours with the local colour jump and saturation."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(16,24,3,padding=1), nn.ReLU(),
                                  nn.Conv2d(24,16,3,padding=1), nn.ReLU())
        colour = torch.tensor([[.25,.5,.25],[1.,-1.,0.],[0.,-1.,1.]])
        kernel = torch.zeros(4,3,3)
        kernel[:,1,1] = 1
        kernel[range(4),[1,1,0,2],[0,2,1,1]] = -1
        bank = (colour[:,None,:,None,None]*kernel[None,:,None]).reshape(12,3,3,3)
        self.register_buffer("diff",bank)

    def forward(self, x):
        # Do not subtract in uint8. Derivatives are exact multiples of 1/4.
        rgb = x[:,:3]
        d = F.conv2d(rgb,self.diff,padding=1).clamp(-12,12)/6
        sat = ((rgb==0)|(rgb==255)).to(d.dtype)
        features = torch.cat((x[:,3:4].to(d.dtype)*3,sat,d),dim=1)
        return super().forward(features.contiguous(memory_format=torch.channels_last))


def train(args):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    name = "colour" if args.rgb else "grid"
    model = (ColourNet() if args.rgb else GridNet()).to('cuda',memory_format=torch.channels_last)
    samples = torch.from_numpy(np.load(CACHE/("colour.npy" if args.rgb else "boundary.npy"))).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.002, total_steps=args.steps,
                                                    pct_start=.08, div_factor=4)
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    t = time.perf_counter()
    stats = torch.zeros(5,device='cuda')
    rng = np.random.default_rng(42)
    for step in range(1,args.steps+1):
        pair = samples[torch.randint(len(samples),(48,),device="cuda")]
        if rng.random()<.5:
            pair = pair.transpose(2,3)
        if rng.random()<.5:
            pair = pair.flip(2)
        if rng.random()<.5:
            pair = pair.flip(3)
        y0,x0 = rng.integers(0,33,size=2)
        pair = pair[:,:,y0:y0+64,x0:x0+64].float()
        if args.rgb:
            x,y = torch.cat([pair[:,:3],pair[:,4:5]],dim=1),pair[:,3:4]
        else:
            x,y = pair.split(1,1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            z = model(x.contiguous(memory_format=torch.channels_last)).float()
            # Ignore patch-frame artefacts, learn probabilities near true boundaries.
            sl = (slice(None),slice(None),slice(8,-8),slice(8,-8))
            loss = F.binary_cross_entropy_with_logits(z[sl], y[sl])
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        schedule.step()
        with torch.no_grad():
            pred = (z[sl]>-.35) | (x[:,-1:][sl]>0)
            stats += torch.stack([loss.detach(),(pred*y[sl]).sum(),pred.sum(),y[sl].sum(),loss.new_tensor(1.)])
        if step % 100 == 0 or step == 1 or step == args.steps:
            l,tp,n,g,num = stats.tolist()
            stats.zero_()
            record = dict(step=step, seconds=round(time.perf_counter()-t,2),
                          loss=round(l/num,6), patch_iou=round(tp/(n+g-tp),6),
                          patch_recall=round(tp/g,6))
            print(json.dumps(record),flush=True)
            with (OUT/(name+"_history.jsonl")).open("a") as f:
                f.write(json.dumps(record)+"\n")
        if step % 500 == 0 or step == args.steps or step==100:
            path=OUT/f"{name}_{step}.pt"
            torch.save(model.state_dict(),path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb",action="store_true")
    parser.add_argument("--steps",type=int,default=3000)
    train(parser.parse_args())

