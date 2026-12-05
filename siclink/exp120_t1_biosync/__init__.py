"""Soft 8-block biological synchronization for Task 1 (CPU, torch-free)."""

from siclink.exp120_t1_biosync.affinity import fit_rcca, project_rcca, within_affinity, cross_affinity
from siclink.exp120_t1_biosync.sync import sync_8block, rz, row_l2norm

__all__ = [
    "fit_rcca",
    "project_rcca",
    "within_affinity",
    "cross_affinity",
    "sync_8block",
    "rz",
    "row_l2norm",
]
