"""EXP252: final Task 3 posteriors, held-out and test, with the published v10 images as one more source of evidence.

Stage 1: our decoders are fused with weights fit on held-out trials.
Stage 2: how much to trust a stranger's output images is learned on held-out trials from a stand-in for v10 (mkproxy.py) that is
         left out of our side there. The learned weights are then applied to the real v10 images on the test trials.
  python final2.py OUT --ours A+B+..  --test A+B'+..  --core A+..  --pics PROXYNAME
  --ours   experts for held-out weights       --test  the same experts' test versions (same order; default: mapped names)
  --core   experts independent of the stand-in, used only to learn the image weights
Writes post_{OUT}h_{mouse}_{j}.npy (held-out, core + stand-in images, cross-fit by session) and post_{OUT}_{mouse}_{j}.npy (test).
"""
import argparse, json
import numpy as np, torch
from nc import N, OUT
from fuse4 import M, expert, fit, sink, util, image_evidence, pics
from final import test_expert, v10_images, kind
a = argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('--ours', required=True); a.add_argument('--test', default=''); a.add_argument('--core', required=True); a.add_argument('--pics', required=True); a.add_argument('--no_v10', action='store_true'); a = a.parse_args()
mix = lambda w, L: torch.tensordot(w.float(), L, 1); stack = lambda names, m, f: [torch.stack(x) for x in zip(*[f(n, m) for n in names.split('+')])]; u = util(); ar = torch.arange(N); res = {}


def test_side(n, m):
    return expert(n[1:], m) if n.startswith('=') else test_expert(n, m)                    # '=' marks a name that is already a test file


def line(tag, m, ps):
    b = np.log2(N) + np.mean([float(torch.log2(p.diagonal().clamp_min(1e-12)).mean()) for p in ps]); o = np.mean([float(u[(p @ u.T).argmax(1), ar].mean()) for p in ps]); res.setdefault(tag, []).append((b, o)); print(m, f'{tag:28s} bits {b:.3f}  table OCF {o:.3f}', flush=True)


for m in M:
    O = stack(a.ours, m, expert); out = []
    for j in range(4): out.append(sink(mix(fit([O[i] for i in range(4) if i != j]), O[j])))
    line('ours, all experts', m, out); w = fit(O); C = stack(a.core, m, expert); I = [pics(a.pics, m, j) for j in range(4)]; out, plain = [], []
    for j in range(4):
        o = [i for i in range(4) if i != j]; wc = fit([C[i] for i in o]); S = [torch.cat([mix(wc, C[i])[None], I[i]]) for i in range(4)]; v = fit([S[i] for i in o]); plain.append(sink(S[j][0])); p = sink(mix(v, S[j])); out.append(p); np.save(OUT / f'post_{a.out}h_{m}_{j}.npy', p.numpy().astype('f2'))
    line('core', m, plain); line('core + stand-in images', m, out); wc = fit(C); S = [torch.cat([mix(wc, C[i])[None], I[i]]) for i in range(4)]; v = fit(S); print(m, 'weights ours', w.numpy().round(3).tolist(), '| core, images', v.numpy().round(3).tolist(), flush=True); del C, S, O
    T = stack(a.test or a.ours, m, test_side)
    for j in range(4):
        q = mix(w, T[j])
        if not a.no_v10: E = image_evidence(v10_images(m, j), ~kind(m, j)); q0 = sink(q); q = mix(v, torch.cat([q[None], E])); 
        p = sink(q); np.save(OUT / f'post_{a.out}_{m}_{j}.npy', p.numpy().astype('f2')); print(m, j, 'test mean max posterior', round(float(p.amax(1).mean()), 4), 'without v10' if a.no_v10 else f'(ours alone {float(q0.amax(1).mean()):.4f})', 'held-out', round(float(out[j].amax(1).mean()), 4), flush=True)
for k, x in res.items(): print(f'both mice  {k:28s} bits {np.mean(x, 0)[0]:.3f}  table OCF {np.mean(x, 0)[1]:.3f}')
