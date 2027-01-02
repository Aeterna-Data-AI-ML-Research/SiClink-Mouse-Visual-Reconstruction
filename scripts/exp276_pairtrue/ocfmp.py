"""EXP276: the official scorer (unchanged, processor) spread over a few processes; about 8 pictures a second per process on the Mac.   ocf(pred [n,64,64] uint8, ref [n,64,64] uint8, workers=4)"""
import sys
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
R = Path(__file__).resolve().parents[2]


def _one(a):
    sys.path.insert(0, str(R))
    import torch; torch.set_num_threads(1)
    from siclink.metrics import eval_ocf_uint8
    return np.asarray(eval_ocf_uint8(a[0], a[1], batch_size=16))


def ocf(pred, ref, workers=4):
    n = len(pred)
    if n == 0: return np.zeros(0)
    parts = [(pred[i:i + 64], ref[i:i + 64]) for i in range(0, n, 64)]
    if len(parts) == 1: return _one(parts[0])
    import multiprocessing as mp
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex: return np.concatenate(list(ex.map(_one, parts)))
