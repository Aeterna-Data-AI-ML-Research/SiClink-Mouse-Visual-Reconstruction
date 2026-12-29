"""EXP271, Dec 29: the gated Task 4 drawings. Per shape: drawing u (belief with the pair pool of font-cut halves, pairstates.py) where the gate is open, the drawing in use (t for mouse 1, s for mouse 2) where it is shut.
Gate (rule written before its numbers were read, see the report): open if the best pair picture fits the shape's recording better than the best old candidate by more than G nats (plain fit, pairstates_u_<mouse>.npz 'lead'); G = 0.
Shapes are drawn one by one, each from its own belief, so the mix is exactly what a drawing from the gated belief would give.      usage: gatemix.py [g=0] [mice=mice1,mice2]
writes runs/exp260_task4/final_<mouse>_v.npz (same layout as the other drawings; 'gate' = 1 where drawing u was taken)"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
arg = dict(g='0', mice='mice1,mice2'); arg.update(a.split('=') for a in sys.argv[1:]); G = float(arg['g'])
for m in arg['mice'].split(','):
    old = dict(np.load(R / f'runs/exp260_task4/final_{m}_{"t" if m == "mice1" else "s"}.npz')); new = np.load(R / f'runs/exp260_task4/final_{m}_u.npz'); p = np.load(f'/tmp/siclink262/pairstates_u_{m}.npz')
    assert np.array_equal(old['ids'], new['ids']) and len(p['lead']) == len(old['ids']) == 300
    op = p['lead'] > G; out = {k: np.where(op.reshape((-1,) + (1,) * (old[k].ndim - 1)), new[k], old[k]) if k != 'ids' else old[k] for k in old}
    ink = lambda x: float((x >= 128).mean())
    diff = (out['images'] != old['images']).reshape(300, -1).any(1); sure = (new['images'] != old['images']).reshape(300, -1).any(1)
    np.savez(R / f'runs/exp260_task4/final_{m}_v.npz', **out, gate=op.astype('u1'))
    print(f'{m}: gate open (lead > {G:g} nats) in {int(op.sum())} of 300 shapes; {int(diff.sum())} pictures differ from the drawing in use (drawing u alone would change {int(sure.sum())}); ink {ink(old["images"]):.3f} -> {ink(out["images"]):.3f}; '
          f'belief on pairs where open {p["rho"][op].mean():.2f}, where shut {p["rho"][~op].mean():.2f}')
