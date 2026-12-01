"""Temporal window specs for Exp28 (10 ms bins; sample_rate 30 kHz → //300)."""

from __future__ import annotations

# Notebook default: 40–250 ms in 6 windows
WINDOWS_BASELINE = [(4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25)]

# R1 mice2 early-latency proposal (approx on 10 ms grid)
WINDOWS_MICE2_EARLY = [
    (2, 4),   # 20–40 ms
    (3, 5),   # 30–50
    (5, 7),   # 50–70
    (7, 10),  # 70–100
    (9, 13),  # 90–130
    (13, 18), # 130–180
    (17, 25), # 170–250
]


def windows_for_mouse(mouse: str, lever: str = "baseline") -> list[tuple[int, int]]:
    if lever == "R1_mice2_early" and mouse == "mice2":
        return list(WINDOWS_MICE2_EARLY)
    return list(WINDOWS_BASELINE)
