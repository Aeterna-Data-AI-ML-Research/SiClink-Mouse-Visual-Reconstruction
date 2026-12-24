"""Per-mouse encoding CNN and resumable inner/outer training for EXP208–215."""
from pathlib import Path
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from siclink.exp95a_core.folds import load_fold_ids
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
paths = load_paths()
out = paths.runs / "exp206_215"
cache = paths.root / ".cache_tmp/exp206_215"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
mice = ("mice1", "mice2")
N = 2408
SEED = 20615
BATCH = 64


def save(path, **arrays):
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, **arrays)
    temp.replace(path)


def counts(path, units, bins, demo=False):
    with np.load(path) as z:
        ptr, timepoints, unit, target, labels = (z[k] for k in
            ("trial_ptr", "spike_samples", "unit_index", "target", "sample_ids"))
    order = np.lexsort((labels.astype(str), target))
    reps = 1 if demo else 4
    if not demo:
        np.testing.assert_array_equal(target[order], np.repeat(np.arange(2748), reps))
    trial = np.repeat(np.arange(len(target),dtype="i"), np.diff(ptr))
    b = (timepoints.astype("i") - 1200) // (6300 // bins)
    keep = (b >= 0) & (b < bins)
    index = (trial[keep] * units + unit[keep])*bins + b[keep]
    raw = np.bincount(index,minlength=len(target)*units*bins).reshape(len(target),units*bins)
    return np.sqrt(raw[order].astype("f")+.375).reshape(-1,reps,units*bins)


def load_day(mouse, day, bins):
    path = cache / f"{mouse}_{day}_{bins}.npy"
    if not path.exists():
        raw = counts(paths.official / f"train/{mouse}/{day}.npz",134 if mouse=="mice1" else 78,bins)
        tmp = path.with_suffix(".partial.npy")
        np.save(tmp, raw)
        tmp.replace(path)
    return np.load(path)


def get_data(f, mouse, bins):
    fold = load_fold_ids(f)
    images = np.load(paths.official / "train/pictures.npz")["images"]
    np.testing.assert_array_equal(np.tile(fold.seen,3),
        np.load(paths.runs / f"exp70_union_reranker/f{f}_{mouse}.npz")["truth"])
    days = np.stack([load_day(mouse,d,bins)[fold.seen] for d in fold.train_sessions])
    assert days.shape[:3] == (3,N,4)
    return images[fold.seen], days


def standardize(train, all_trials):
    center = train.mean((1,2), keepdims=True)
    scale = train.std((1,2),keepdims=True).clip(.05)
    return (all_trials-center)/scale


def covariance(trials):
    residual = (trials-trials.mean(2,keepdims=True)).reshape(-1,trials.shape[-1])
    repeats = trials.shape[2]
    return (residual.T @ residual) / (len(residual)*(1-1/repeats))


def whiten(data):
    s = covariance(data)
    v, q = np.linalg.eigh(.4*s + np.diag(.6*np.diag(s)+.005))
    return (q / np.sqrt(v.clip(.005))) @ q.T


def conv(n, width, k):
    return nn.Sequential(nn.Conv2d(n,width,k,padding=k//2,bias=False),nn.BatchNorm2d(width),nn.ELU())


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(conv(64,64,3),conv(64,64,3))

    def forward(self,x):
        return x+self.block(x)


class Encoder(nn.Module):
    def __init__(self,units,bins):
        super().__init__()
        self.core = nn.Sequential(conv(1,16,9),conv(16,32,7),nn.AvgPool2d(2),
                                  conv(32,64,5),conv(64,64,5),nn.AvgPool2d(2),
                                  Residual(),Residual())
        self.mask = nn.Parameter(torch.randn(units,256)*.008)
        self.channel = nn.Parameter(torch.randn(units,64,3)*.04)
        self.time = nn.Parameter(torch.randn(3,bins)*.35)
        self.dm = nn.Parameter(torch.zeros(3,units,256))
        self.dc = nn.Parameter(torch.zeros(3,units,64,3))
        self.gain = nn.Parameter(torch.ones(3,units,1))
        self.bias = nn.Parameter(torch.zeros(3,units,bins))
        self.units = units
        self.bins = bins

    def read(self,features):
        spatial = self.mask + self.dm
        channel = self.channel + self.dc
        # Session, glyph, unit, channel
        projected = (features @ spatial.flatten(0,1).T).transpose(1,2)
        projected = projected.reshape(len(features),3,self.units,64).transpose(0,1)
        temporal = (projected.unsqueeze(-1)*channel[:,None]).sum(-2) @ self.time
        return (temporal*self.gain[:,None]+self.bias[:,None]).flatten(2)

    def forward(self, images):
        return self.read(self.core(images).flatten(2))


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32,device=device)


def shifted(images, dx, dy):
    return F.pad(images,(6,6,6,6))[:,:,6-dy:70-dy,6-dx:70-dx]


def predict(model, images, augment=True, features=False):
    shifts = [(i,j) for i in range(-1,2) for j in range(-1,2)] if augment else [(0,0)]
    model.eval()
    batches = []
    with torch.no_grad():
        for x in images.split(BATCH):
            spatial = sum(model.core(shifted(x,i,j)).flatten(2) for i,j in shifts) / len(shifts)
            batches.append((spatial if features else model.read(spatial)).cpu().numpy())
    return np.concatenate(batches,axis=0 if features else 1)


def fit(model, images, trials, idx, epochs, lr, seed, path):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    n_batches = math.ceil(len(idx)/BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,lr,epochs=epochs,steps_per_epoch=n_batches)
    losses = []
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        assert state["epochs"] == epochs
        model.load_state_dict(state["model"])
        losses = state["losses"]
        if len(losses)==epochs:
            return losses
        optimizer.load_state_dict(state["optim"])
        schedule.load_state_dict(state["schedule"])
        rng.bit_generator.state = json.loads(state["rng"])
    w = tensor(whiten(trials[:,idx]))
    days = np.arange(3)[:,None]
    for epoch in range(len(losses),epochs):
        tick = time.monotonic()
        model.train()
        running = torch.zeros((),device=device)
        order = rng.permutation(idx)
        for start in range(0,len(idx),BATCH):
            glyphs = order[start:start+BATCH]
            reps = rng.integers(trials.shape[2],size=(3,len(glyphs)))
            truth = tensor(trials[days,glyphs[None,:],reps])
            dx,dy = rng.integers(-1,2,size=2)
            x = shifted(images[torch.as_tensor(glyphs,device=device)],int(dx),int(dy))
            pred = model(x)
            mse = ((pred-truth) @ w).square().mean()
            penalty = 3*(model.dm.square().mean()+model.dc.square().mean())+.001*model.mask.abs().mean()
            optimizer.zero_grad(set_to_none=True)
            (mse+penalty).backward()
            optimizer.step()
            schedule.step()
            running += mse.detach() * len(glyphs)
        losses.append(float(running.cpu())/len(idx))
        assert np.isfinite(losses[-1])
        if (epoch+1)%4 == 0 or epoch+1==epochs:
            tmp = path.with_suffix(".partial")
            torch.save(dict(model=model.state_dict(),optim=optimizer.state_dict(),schedule=schedule.state_dict(),
                            losses=losses,epochs=epochs,rng=json.dumps(rng.bit_generator.state)),tmp)
            tmp.replace(path)
        print(path.stem,epoch+1,round(losses[-1],6),round(time.monotonic()-tick,2),flush=True)
    return losses


def smoke():
    x = np.load(paths.demo / "train/pictures.npz")["images"]
    y = counts(paths.demo / "train/mice1/session1.npz",134,5,True)
    model = Encoder(134,5).to(device)
    assert sum(p.numel() for p in model.parameters())>=300000
    output = model(tensor(x[:len(y),None]/255))
    assert output.shape == (3,len(y),670)
    output.square().mean().backward()
    print("demo OK", device,flush=True)


def train_cell(f,mouse,bins):
    stem = f"f{f}_{mouse}_{bins}"
    dst = cache / f"fit_{stem}.npz"
    if dst.exists():
        return
    images, raw = get_data(f,mouse,bins)
    seed = SEED + f*10 + int(mouse[-1])
    torch.manual_seed(seed)
    model = Encoder(raw.shape[-1]//bins,bins).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count >= 300000
    x = tensor(images[:,None].astype("f")/255)
    hold = np.random.default_rng(seed).permutation(N)[:340]
    train = np.setdiff1d(np.arange(N),hold)
    inner = standardize(raw[:,train,:2],raw)
    proxy_losses = fit(model,x,inner[:,:,:2],train,90,.003,seed,cache / f"proxy_{stem}.pt")
    proxy = predict(model,x)
    # Warm-start the final fit from the inner model. Add seen glyphs and repeat 3.
    final = standardize(raw[:,:,:3],raw)
    losses = fit(model,x,final[:,:,:3],np.arange(N),30,.0005,seed+100,cache / f"final_{stem}.pt")
    pred = predict(model,x)
    assert proxy_losses[-1] < proxy_losses[0] and np.isfinite(pred).all()
    save(dst,hold=hold,proxy=proxy,pred=pred,proxy_losses=proxy_losses,losses=losses,params=param_count)
    print(stem,"completed",param_count,proxy_losses[0],proxy_losses[-1],losses[-1],flush=True)


if __name__ == "__main__":
    import sys
    smoke()
    for f in (0,1):
        for mouse in mice:
            train_cell(f,mouse,int(sys.argv[1]))
