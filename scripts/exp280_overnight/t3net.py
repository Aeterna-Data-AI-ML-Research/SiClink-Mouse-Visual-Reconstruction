"""EXP280: second-stage net that re-ranks the Task 3 top 5 from the trial and labelled repeats.

Query = features of the hidden repeat. For each of the five likeliest characters the net
also sees the mean features of that character's labelled repeats in the same recording.
The hidden label is not an input. Trained on recordings 1-2, judged on recordings 3-4
with the official OCF table. The live pick stays unless the net's margin clears a
threshold chosen on the training recordings.

Prints parameter count, device, and loss. Full hidden set, no subsample.

usage: t3net.py mice1|mice2
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp252_neuroclip_t3"))
import v10_blocks as B

mouse = sys.argv[1]
name, nu = {"mice1": ("b33w", 134), "mice2": ("b24w", 78)}[mouse]
OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
DATA = Path("/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def session(j):
    raw = dict(np.load(DATA / f"train/{mouse}/session{j}.npz"))
    x = B.extract_trial_features(raw, nu, "rc12", "pow75")[0].astype("f4")
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd < 1e-3, 1, sd)
    x = ((x - mu) / sd).reshape(len(x), -1)
    tgt = raw["target"]
    by = np.argsort(tgt, kind="stable").reshape(G, 4)
    assert np.all(tgt[by] == np.arange(G)[:, None])
    return x, by


def live_and_top(j):
    h = hidden(mouse, j)
    P = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
    P = np.maximum(P, 0)
    P /= P.sum(1, keepdims=True)
    live = P.argmax(1)
    k = np.flatnonzero(P.max(1) <= 0.5)
    if len(k):
        live[k] = (P[k] @ TAB.T).argmax(1)
    top = np.argsort(-P, 1)[:, :5]
    post = np.take_along_axis(P, top, 1)
    return h, live, top, post


class Rank(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * d + 2, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, q, tmpl, post):
        # q (N, D), tmpl (N, 5, D), post (N, 5)
        qq = q[:, None, :].expand_as(tmpl)
        z = torch.cat([qq, tmpl, qq - tmpl, post[..., None], torch.log(post[..., None] + 1e-6)], -1)
        return self.net(z).squeeze(-1)


def build(j, feats, groups):
    h, live, top, post = live_and_top(j)
    x, by = feats[j], groups[j]
    q = x[by[h, 3]]
    hide = np.zeros(G, bool)
    hide[h] = True
    tmpl_all = np.zeros((G, x.shape[1]), "f4")
    for c in range(G):
        idx = by[c, :3] if hide[c] else by[c]
        tmpl_all[c] = x[idx].mean(0)
    tmpl = tmpl_all[top]
    y = (top == h[:, None]).astype("f4")
    return h, live, top, post, q, tmpl, y


print(mouse, "device", dev, flush=True)
feats, groups = {}, {}
for j in range(1, 5):
    feats[j], groups[j] = session(j)
    print(mouse, "session", j, feats[j].shape, flush=True)

train = [build(j, feats, groups) for j in (1, 2)]
d = feats[1].shape[1]
model = Rank(d).to(dev)
nparam = sum(p.numel() for p in model.parameters())
print(mouse, "params", nparam, flush=True)
assert nparam >= 300_000

q = torch.tensor(np.concatenate([t[4] for t in train]), device=dev)
tmpl = torch.tensor(np.concatenate([t[5] for t in train]), device=dev)
post = torch.tensor(np.concatenate([t[3] for t in train]), device=dev)
y = torch.tensor(np.concatenate([t[6] for t in train]), device=dev)
use = y.sum(1) > 0
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
losses = []
model.train()
for step in range(600):
    opt.zero_grad()
    s = model(q[use], tmpl[use], post[use])
    loss = nn.functional.cross_entropy(s, y[use].argmax(1))
    loss.backward()
    opt.step()
    losses.append(float(loss.detach().cpu()))
    if step % 100 == 0 or step == 599:
        print(f"  step {step} loss {losses[-1]:.4f}", flush=True)
print(mouse, "loss first/last", losses[0], losses[-1], "decreased", losses[-1] < losses[0], flush=True)

model.eval()


def margins(pack):
    h, live, top, post, q, tmpl, y = pack
    with torch.no_grad():
        s = model(
            torch.tensor(q, device=dev),
            torch.tensor(tmpl, device=dev),
            torch.tensor(post, device=dev),
        ).cpu().numpy()
    order = np.argsort(-s, 1)
    best = s[np.arange(len(s)), order[:, 0]]
    second = s[np.arange(len(s)), order[:, 1]]
    return top[np.arange(len(top)), order[:, 0]], best - second


best_m, best = 9e9, -1e9
for margin in (0.0, 0.5, 1.0, 2.0, 4.0, 9e9):
    sc = []
    for pack in train:
        h, live = pack[0], pack[1]
        pick, gap = margins(pack)
        out = live.copy()
        take = gap >= margin
        out[take] = pick[take]
        sc.append(TAB[out, h].mean())
    m = float(np.mean(sc))
    print(f"  train margin {margin:g}: {m:.2f}", flush=True)
    if m > best:
        best, best_m = m, margin

base, alt, takes = [], [], []
for j in (3, 4):
    pack = build(j, feats, groups)
    h, live = pack[0], pack[1]
    pick, gap = margins(pack)
    out = live.copy()
    take = gap >= best_m
    out[take] = pick[take]
    base.append(TAB[live, h])
    alt.append(TAB[out, h])
    takes.append(take)
    print(
        f"{name} {mouse} rec {j}: live {TAB[live, h].mean():.2f} net {TAB[out, h].mean():.2f} changed {take.mean():.3f}",
        flush=True,
    )
base, alt = np.concatenate(base), np.concatenate(alt)
dlt = alt - base
print(
    f"{name} {mouse} HELD margin {best_m:g}: live {base.mean():.2f} net {alt.mean():.2f} "
    f"delta {dlt.mean():+.2f} +- {dlt.std(ddof=1)/np.sqrt(len(dlt)):.2f} changed {np.concatenate(takes).mean():.3f}"
)
print("done")
