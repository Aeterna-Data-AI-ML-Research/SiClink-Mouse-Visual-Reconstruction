"""EXP256: vectors for the solver from the version 5 networks: 0-50 ms at full weight, 50-100 ms (own-character response removed) at a chosen
weight, plus the cleaned brain state. The product a.b is compressed to 400 dimensions without visible loss.
usage: vec5.py out_tag beta [seeds of net A, comma separated]"""
import sys
import numpy as np
import torch
from nce import OUT, dev
from nce5 import load5, vectors
from evoked import remove, mouse_tokens, states


def compress(a, b, k=400, extra=80, power=2):
    """rank-k version of a @ b.T, randomised singular value decomposition (the exact one took minutes; compress_exact keeps it for checks)"""
    f = lambda x: x.float().to(dev)
    A, B = f(a), f(b)
    g = torch.Generator().manual_seed(0)
    q = lambda x: torch.linalg.qr(x.cpu())[0].to(dev)
    Q = q(A @ (B.T @ torch.randn(len(b), k + extra, generator=g).to(dev)))
    for _ in range(power):
        Q = q(A @ (B.T @ q(B @ (A.T @ Q))))
    Z = (Q.T @ A) @ B.T  # [k + extra, trials]
    e, v = torch.linalg.eigh((Z @ Z.T).cpu().double())
    v = v[:, -k:].float().to(dev)
    total = sum(float((c @ B.T).square().sum()) for c in A.split(2048))  # squared size of the full product
    out = (Q @ v).cpu(), (Z.T @ v).cpu(), float(e[-k:].sum()) / total
    del A, B, Q, Z, v
    torch.mps.empty_cache()
    return out


def compress_exact(a, b, k=400):
    qa, ra = torch.linalg.qr(a.cpu().double())
    qb, rb = torch.linalg.qr(b.cpu().double())
    M = ra @ rb.T
    e, v = torch.linalg.eigh(M.T @ M)  # same as a singular value decomposition, but always converges
    v = v[:, -k:]
    return (qa @ (M @ v)).float(), (qb @ v).float(), float(e[-k:].sum() / e.sum())


def build(out, beta, tags=('A',), late='L', mice=('mice1', 'mice2')):
    for m in mice:
        R, T = mouse_tokens(m)
        Z = states(m, verbose=False)
        early = [[vectors(load5(t, m, r.U), r) for t in tags] for r in R]
        if beta > 0:
            nl = load5(late, m, R[0].U)
            lv = [vectors(nl, r) for r in R]
            sd = [x[1].std(0) for x in lv]
            lb = remove([x[1] for x in lv], T, f'{m} 50-100 ms')
        for j, r in enumerate(R):
            a = [x[0] / len(tags) for x in early[j]]
            b = [x[1] for x in early[j]]
            if beta > 0:
                a.append(beta * lv[j][0])
                b.append(lb[j] * sd[j])
            a, b, keep = compress(torch.cat(a, 1), torch.cat(b, 1))
            np.savez(OUT / f'tw{out}_{m}_{j+1}.npz', a=a.numpy(), b=b.numpy(), z=Z[j][0].cpu().numpy(), zr=Z[j][1].cpu().numpy(), label=r.label, kind=r.kind)
            print(out, m, j + 1, f'compressed, kept {keep:.5f}', flush=True)


if __name__ == '__main__':
    build(sys.argv[1], float(sys.argv[2]), sys.argv[3].split(',') if len(sys.argv) > 3 else ('A',))
