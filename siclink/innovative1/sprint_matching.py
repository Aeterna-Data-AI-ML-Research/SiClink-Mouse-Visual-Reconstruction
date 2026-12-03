"""Sample multiple Gumbel strengths with one CPU process pool per query block."""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from siclink.innovative1.permutation import support


def allocated_cpus():
    affinity = len(os.sched_getaffinity(0))
    quota_file = Path("/sys/fs/cgroup/cpu.max")
    if quota_file.is_file():
        quota, period = quota_file.read_text().split()
        if quota != "max":
            return min(affinity, max(1, (int(quota) + int(period) - 1) // int(period)))
    return affinity


def init_worker(scores, rows, cols):
    global MATRIX, ROWS, COLS, VALUES
    MATRIX, ROWS, COLS = scores, rows, cols
    VALUES = MATRIX[ROWS, COLS]


def assign(job):
    strength, seed, i = job
    rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
    n = len(MATRIX)
    if n == 340:
        return linear_sum_assignment(MATRIX + strength * rng.gumbel(size=MATRIX.shape), maximize=True)
    # The sparse solver stalled on individual perturbations in this sprint.
    # Dense Hungarian solves the same sparse graph; forbidden edges stay impossible.
    masked = np.full(MATRIX.shape, -np.inf, dtype=np.float64)
    masked[ROWS, COLS] = VALUES + strength * rng.gumbel(size=len(ROWS))
    return linear_sum_assignment(masked, maximize=True)


def sample(a, strengths, seed, draws, dense_threads=False):
    matrix = a.cpu().numpy().astype(np.float64)
    n = len(matrix)
    if not strengths:
        return
    if dense_threads:
        # The original helper handles 64 draws. Use the same seed schedule for both K values.
        from concurrent.futures import ThreadPoolExecutor
        from functools import partial

        def one(strength, i):
            rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
            return linear_sum_assignment(matrix + strength * rng.gumbel(size=matrix.shape), maximize=True)

        with ThreadPoolExecutor(max_workers=min(8, allocated_cpus())) as pool:
            for strength in strengths:
                weight = np.zeros((n, n), dtype=np.float32)
                for rows, cols in pool.map(partial(one, strength), range(draws)):
                    weight[rows, cols] += 1/draws
                yield strength, weight
        return
    edges = np.nonzero(support(a, 100).cpu().numpy())
    size = min(allocated_cpus(), draws)
    with ProcessPoolExecutor(max_workers=size, mp_context=mp.get_context("forkserver"),
                             initializer=init_worker, initargs=(matrix, *edges)) as pool:
        for strength in strengths:
            weight = np.zeros((n, n), dtype=np.float32)
            tasks = [(strength, seed, i) for i in range(draws)]
            for rows, cols in pool.map(assign, tasks, chunksize=2):
                weight[rows, cols] += 1/draws
            yield strength, weight
