"""EXP280: do session 6 windows show the short-trial cut used to chain Tasks 1-3?

Same gap measure as exp263_clock/tail.py, on session 6 train and Task 4 test.
A sharp pile of empty samples at the end near 79 would be an order cue.
No labels are used.

usage: tail6.py mouse
"""
import sys
from pathlib import Path

import numpy as np

m = sys.argv[1]
ROOT = Path(
    "/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/"
    "siclink_competition_files/siclink_chinese_character_decoding_dataset"
)


def gaps(path):
    z = np.load(path)
    tp, s = z["trial_ptr"], z["spike_samples"].astype("i8")
    n = len(tp) - 1
    cnt = np.diff(tp)
    ok = cnt > 0
    last = np.array([s[tp[i + 1] - 1] if cnt[i] else -1 for i in range(n)])
    first = np.array([s[tp[i]] if cnt[i] else -1 for i in range(n)])
    return n, cnt, ok, 7499 - last[ok], first[ok]


for split, path in (
    ("train", ROOT / f"train/{m}/session6.npz"),
    ("test", ROOT / f"test/task4/{m}/session6.npz"),
):
    n, cnt, ok, L, F = gaps(path)
    print(f"{m} session6 {split}: {n} trials, {cnt.mean():.0f} spikes a trial")
    for nm, x in (("gap before the end", L), ("gap after the start", F)):
        print(
            f"   {nm}: median {np.median(x):.0f}; share above 40 / 60 / 80 / 100 / 150: "
            + " / ".join(f"{np.mean(x > v):.3f}" for v in (40, 60, 80, 100, 150))
        )
    h = np.bincount(L[(L >= 60) & (L < 130)] - 60, minlength=70)
    print("      trials per sample of gap, 60 to 129: " + " ".join(str(int(v)) for v in h))
    # stored-order neighbours: do long end-gaps come in pairs?
    z = np.load(path)
    tp, s = z["trial_ptr"], z["spike_samples"].astype("i8")
    last = np.array([s[tp[i + 1] - 1] if tp[i + 1] > tp[i] else -1 for i in range(len(tp) - 1)])
    short = (7499 - last) >= 70
    pair = short[:-1] & short[1:]
    print(
        f"   stored-order short share {short.mean():.3f}; "
        f"P(next short | short) {short[1:][short[:-1]].mean():.3f}; "
        f"adjacent short pairs {int(pair.sum())}"
    )
print("done")
