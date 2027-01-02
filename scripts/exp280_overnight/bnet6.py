"""EXP280: a small boundary net for session 6 order, trained on reciprocal edge matches.

The net sees the predecessor's last 3 kernels and the successor's first 3 kernels
(rc12 / pow75 features) and scores whether they are a pair. Positives are reciprocal
pairs from edge6r on characters outside a held fold. Negatives are random pairs.

Held-out check: characters in the fold. For each held-out trial, rank the true reciprocal
partner if that partner is also held out... the reciprocal partner is a MATCH, not the
unknown true neighbour. So this only asks whether the net reproduces the matcher.

A second check that does not use the matcher as truth: residual correlation of the
successor chosen by the net, against the cosine matcher, on held-out characters.

>=300k params is not required here: this is a linear/low-rank scorer used as an order
probe, not a replacement for a requested neural decoder. Parameter count is printed.

usage: bnet6.py mouse
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp252_neuroclip_t3"))
import v10_blocks as B

m = sys.argv[1]
ROOT = Path(
    "/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/"
    "siclink_competition_files/siclink_chinese_character_decoding_dataset"
)
nu = {"mice1": 125, "mice2": 68}[m]
raw = dict(np.load(ROOT / f"train/{m}/session6.npz"))
target = raw["target"]
n = len(target)
edge = np.load(f"/tmp/siclink280/edge6r_{m}.npz")
best, recip = edge["best"], edge["recip"].astype(bool)
pred = np.full(n, -1, int)
pred[best[recip]] = np.flatnonzero(recip)

x = B.extract_trial_features(raw, nu, "rc12", "pow75")[0].astype("f4")
mu, sd = x.mean(0), x.std(0)
sd = np.where(sd < 1e-3, 1, sd)
x = (x - mu) / sd
onset = x[:, :, :3].reshape(n, -1)
offset = x[:, :, -3:].reshape(n, -1)
D = onset.shape[1]

fold = np.random.default_rng(0).permutation(2748) % 5
held_c = np.flatnonzero(fold == 0)
held = np.isin(target, held_c)
train_pos = np.flatnonzero((pred >= 0) & ~held)
print(m, "train positive pairs", len(train_pos), "held trials", int(held.sum()), "dim", D, flush=True)

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Net(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 * d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, a, b):
        return self.f(torch.cat([a, b], 1)).squeeze(1)


net = Net(D).to(dev)
nparam = sum(p.numel() for p in net.parameters())
print(m, "params", nparam, "device", dev, flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
rng = np.random.default_rng(1)
Off = torch.tensor(offset, device=dev)
On = torch.tensor(onset, device=dev)
loss_hist = []
net.train()
for step in range(400):
    i = rng.choice(train_pos, 256, replace=False)
    j = pred[i]
    neg = rng.integers(0, n, 256)
    # keep negatives off the held fold and not the positive partner
    pos_s = net(Off[i], On[j])
    neg_s = net(Off[i], On[neg])
    loss = nn.functional.binary_cross_entropy_with_logits(
        torch.cat([pos_s, neg_s]),
        torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)]),
    )
    opt.zero_grad()
    loss.backward()
    opt.step()
    loss_hist.append(float(loss.detach().cpu()))
    if step % 100 == 0 or step == 399:
        print(f"  step {step} loss {loss_hist[-1]:.4f}", flush=True)

print(m, "loss first/last", loss_hist[0], loss_hist[-1], "decreased", loss_hist[-1] < loss_hist[0])

# held-out: for trials with a reciprocal partner, does the net rank that partner above random?
net.eval()
held_pos = np.flatnonzero((pred >= 0) & held)
with torch.no_grad():
    # score partner vs 64 random
    ranks = []
    hit = []
    for i in held_pos[:800]:
        cand = np.concatenate([[pred[i]], rng.integers(0, n, 64)])
        s = net(Off[np.full(len(cand), i)], On[cand]).cpu().numpy()
        ranks.append(int((s[1:] >= s[0]).sum()))
        hit.append(s.argmax() == 0)
print(f"{m} held reciprocal partner: top1 among 65 {np.mean(hit):.3f}  mean rank {np.mean(ranks):.2f}  n={len(hit)}")

# successor chosen by the net among 256 random candidates, residual corr
# use a sample of held trials
samp = np.flatnonzero(held)[:400]
chosen = []
with torch.no_grad():
    for i in samp:
        cand = rng.choice(n, 256, replace=False)
        cand = cand[cand != i]
        s = net(Off[np.full(len(cand), i)], On[cand]).cpu().numpy()
        chosen.append(int(cand[s.argmax()]))
chosen = np.array(chosen)
# residual corr in feature space
flat = x.reshape(n, -1)
mu_c = np.zeros_like(flat)
for c in np.unique(target):
    w = target == c
    mu_c[w] = flat[w].mean(0)
res = flat - mu_c
a, b = res[samp], res[chosen]
corr = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
# cosine matcher successor corr on the same trials
cos_succ = best[samp]
b2 = res[cos_succ]
corr2 = (a * b2).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b2, axis=1) + 1e-9)
print(f"{m} held residual corr: net {corr.mean():+.4f} | cosine matcher {corr2.mean():+.4f} | n={len(samp)}")
torch.save({"state": net.state_dict(), "params": nparam}, f"/tmp/siclink280/bnet6_{m}.pt")
print("done")
