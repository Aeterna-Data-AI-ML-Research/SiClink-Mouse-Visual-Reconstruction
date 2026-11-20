#!/usr/bin/env python3
"""Generate notebooks/01_eda_baseline.ipynb (competition-grade EDA)."""
from __future__ import annotations

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "01_eda_baseline.ipynb"

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": [],
}


def md(text: str) -> None:
    nb["cells"].append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [ln + "\n" for ln in text.split("\n")],
        }
    )


def code(text: str) -> None:
    lines = text.split("\n")
    src = [ln + "\n" for ln in lines[:-1]]
    if lines:
        src.append(lines[-1] + ("\n" if lines[-1] else ""))
    nb["cells"].append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": src,
        }
    )


md(
    """# 01 — Competition-grade EDA baseline (review only)

SiClink Mouse Visual Reconstruction BCI Challenge.

| Policy | Default |
|---|---|
| Data root | `data/demo_dataset` via `configs/paths.yaml` (`USE_OFFICIAL=False`) |
| Kaggle submit | **Blocked** (`ALLOW_KAGGLE_SUBMIT=False`) |
| Loader / metric | Official `load_dataset` + `src.ocf.score` only |
| Artifacts | Plots + printed stats only — **no** submission zips |

This notebook audits catalog balance, dataloader integrity, glyph vocabulary, V1 temporal dynamics, unit health / cross-session drift, and scientifically valid **within-mouse** OCF floors."""
)

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
md("## 0. Setup & canonical paths")

code(
    r'''from __future__ import annotations

import hashlib
import platform
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

warnings.filterwarnings("ignore", category=FutureWarning)

# --- Hard policy defaults (do not flip submit) --------------------------------
USE_OFFICIAL = False
ALLOW_KAGGLE_SUBMIT = False
BIN_MS = 1
SEED = 0
MAX_HASH_SCAN = None  # filled below
MAX_INTEGRITY_PER_TASK = None
MAX_PROBE_TRAIN = None

assert ALLOW_KAGGLE_SUBMIT is False, "Submissions are blocked in this notebook."
assert USE_OFFICIAL in (True, False)

rng = np.random.default_rng(SEED)

# --- Resolve repo root whether CWD is repo or notebooks/ ---------------------

def find_repo_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for cand in [start, *start.parents]:
        if (cand / "configs" / "paths.yaml").exists() and (cand / "AGENTS.md").exists():
            return cand
    raise FileNotFoundError(
        "Could not locate repo root (need configs/paths.yaml + AGENTS.md). "
        f"CWD={Path.cwd()}"
    )


REPO = find_repo_root()
PATHS = yaml.safe_load((REPO / "configs" / "paths.yaml").read_text(encoding="utf-8"))

DEMO = REPO / PATHS["data"]["demo"]
OFFICIAL = REPO / PATHS["data"]["official"]
PKG = REPO / PATHS["sources"]["participant_en"]
DATA = OFFICIAL if USE_OFFICIAL else DEMO

# Scale knobs for official vs demo
if USE_OFFICIAL:
    MAX_HASH_SCAN = 20_000
    MAX_INTEGRITY_PER_TASK = 200
    MAX_PROBE_TRAIN = 4000
    N_BANK_PER_MOUSE = 4000
    N_SHOW = 6
else:
    MAX_HASH_SCAN = None  # all
    MAX_INTEGRITY_PER_TASK = None  # all
    MAX_PROBE_TRAIN = None  # all
    N_BANK_PER_MOUSE = None  # all available
    N_SHOW = 6

assert (DATA / "catalog.json").exists(), f"Missing catalog.json at {DATA}"
assert (PKG / "src" / "dataloader.py").exists(), f"Missing dataloader at {PKG}"

sys.path.insert(0, str(PKG))

try:
    import torch
except ImportError as e:
    raise SystemExit(
        "Install deps in a venv first, e.g.\\n"
        "  python -m venv .venv && source .venv/bin/activate\\n"
        "  pip install -r requirements.txt\\n"
        f"Original error: {e}"
    ) from e

from src.dataloader import load_dataset
from src.ocf.score import score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("REPO           :", REPO)
print("DATA           :", DATA, "| USE_OFFICIAL =", USE_OFFICIAL)
print("PKG            :", PKG)
print("python         :", sys.version.split()[0], "|", platform.platform())
print("numpy          :", np.__version__)
print("torch          :", torch.__version__, "| device =", DEVICE)
print("BIN_MS         :", BIN_MS, "| SEED =", SEED)
print("ALLOW_SUBMIT   :", ALLOW_KAGGLE_SUBMIT)
print("MAX_PROBE_TRAIN:", MAX_PROBE_TRAIN, "| MAX_INTEGRITY_PER_TASK:", MAX_INTEGRITY_PER_TASK)
'''
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
md("### Shared helpers (modular, deterministic)")

code(
    r'''EXPECTED_TRIALS = {"train": 1, "task1": 20, "task2": 4, "task3": 1}
EXPECTED_UNITS = {"mice1": 134, "mice2": 78}


def glyph_hash(img: np.ndarray) -> str:
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    return hashlib.blake2b(arr.tobytes(), digest_size=8).hexdigest()


def eval_ocf(pred_uint8: np.ndarray, gt_uint8: np.ndarray, *, device: str = "cpu") -> np.ndarray:
    """Mirror official PNG path: pred/255 float in [0,1], ref binarized at 128."""
    pred = np.asarray(pred_uint8)
    gt = np.asarray(gt_uint8)
    if pred.ndim == 2:
        pred = pred[None]
        gt = gt[None]
    pred_f = pred.astype(np.float32) / 255.0
    ref_b = (gt >= 128).astype(np.uint8)
    return score(pred_f, ref_b, device=device)


def stratified_indices(labels: list[tuple], n_max: int | None, rng: np.random.Generator) -> np.ndarray:
    """Sample up to n_max indices stratified by discrete label tuples."""
    n = len(labels)
    idx_all = np.arange(n)
    if n_max is None or n <= n_max:
        return idx_all
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        buckets[lab].append(i)
    # proportional allocation with at least 1 per non-empty bucket when possible
    keys = list(buckets.keys())
    alloc = {k: max(1, int(round(n_max * len(buckets[k]) / n))) for k in keys}
    # fix sum
    while sum(alloc.values()) > n_max:
        k = max(alloc, key=alloc.get)
        if alloc[k] > 1:
            alloc[k] -= 1
        else:
            break
    while sum(alloc.values()) < n_max:
        k = max(keys, key=lambda kk: len(buckets[kk]) - alloc[kk])
        if alloc[k] < len(buckets[k]):
            alloc[k] += 1
        else:
            break
    chosen = []
    for k, m in alloc.items():
        pool = np.asarray(buckets[k])
        take = min(m, len(pool))
        chosen.append(rng.choice(pool, size=take, replace=False))
    out = np.concatenate(chosen) if chosen else idx_all[:n_max]
    return np.sort(out)


def mean_rate_vector(sample: dict) -> np.ndarray:
    """Mean spike probability over trials and time → (n_units,)."""
    trials = sample["trials"].astype(np.float32)
    return trials.mean(axis=(0, 2))


def windowed_rate_vector(sample: dict, n_windows: int = 5) -> np.ndarray:
    """Z-ready temporal features: (n_units * n_windows,) mean rates in equal windows."""
    trials = sample["trials"].astype(np.float32)  # (T,U,B)
    t_mean = trials.mean(axis=0)  # (U,B)
    u, b = t_mean.shape
    # trim to multiple of n_windows
    usable = (b // n_windows) * n_windows
    if usable == 0:
        return mean_rate_vector(sample)
    chunks = t_mean[:, :usable].reshape(u, n_windows, usable // n_windows).mean(axis=2)
    return chunks.reshape(-1)


def zscore_by_session(X: np.ndarray, sessions: list[str]) -> np.ndarray:
    """Per-session unit z-score along sample axis; columns = units (or features)."""
    X = X.astype(np.float32, copy=True)
    sess = np.asarray(sessions)
    for s in np.unique(sess):
        mask = sess == s
        block = X[mask]
        mu = block.mean(axis=0, keepdims=True)
        sd = block.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        X[mask] = (block - mu) / sd
    return X


def rebin_sum(trials_1ms: np.ndarray, bin_ms: int) -> np.ndarray:
    """Sum non-overlapping 1 ms bins → coarser bins. trials: (T,U,B)."""
    t, u, b = trials_1ms.shape
    usable = (b // bin_ms) * bin_ms
    x = trials_1ms[..., :usable].astype(np.float32)
    return x.reshape(t, u, usable // bin_ms, bin_ms).sum(axis=-1)


print("helpers ready")
'''
)

# ---------------------------------------------------------------------------
# 1. Catalog
# ---------------------------------------------------------------------------
md(
    """## 1. Catalog & task-balance audit

Group by `(split, task, mouse, session)`. Competition LB = **equal mean** of Task1/2/3 (not sample-count weighted)."""
)

code(
    r'''import json

catalog = json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))
print("meta:", {k: catalog.get(k) for k in ("window_ms", "stimulus_ms", "sample_rate_hz", "image_size", "time_rule")})
print("n_blocks:", len(catalog["blocks"]))

# Probe n_trials from first sample of each block via loader later; first use catalog only
rows = []
for b in catalog["blocks"]:
    rows.append({
        "split": b["split"],
        "task": b.get("task"),
        "mouse": b["mouse"],
        "session": b["session"],
        "blocks": 1,
        "samples": int(b["n_samples"]),
        "n_units": int(b["n_units"]),
        "path": b["path"],
    })

# Aggregate identical keys (should already be unique per mouse/session/task)
agg = {}
for r in rows:
    key = (r["split"], r["task"], r["mouse"], r["session"])
    if key not in agg:
        agg[key] = dict(r)
    else:
        agg[key]["blocks"] += 1
        agg[key]["samples"] += r["samples"]

print(f"\n{'split':7} {'task':7} {'mouse':7} {'session':9} {'blk':>3} {'samples':>8} {'units':>5}")
for key in sorted(agg.keys()):
    r = agg[key]
    print(f"{r['split']:7} {str(r['task']):7} {r['mouse']:7} {r['session']:9} {r['blocks']:3d} {r['samples']:8d} {r['n_units']:5d}")

# Session coverage
sessions_by = defaultdict(set)
for r in rows:
    sessions_by[(r["split"], r["task"])].add(r["session"])
print("\nSession coverage by (split, task):")
for k in sorted(sessions_by):
    print(f"  {k}: {sorted(sessions_by[k])}")

# Mouse balance within each test task
print("\nMouse sample fractions within each TEST task (LB = equal mean of task means):")
for task in ("task1", "task2", "task3"):
    by_mouse = defaultdict(int)
    total = 0
    for r in rows:
        if r["split"] == "test" and r["task"] == task:
            by_mouse[r["mouse"]] += r["samples"]
            total += r["samples"]
    if total == 0:
        print(f"  {task}: no blocks")
        continue
    parts = ", ".join(f"{m}={by_mouse[m]} ({100*by_mouse[m]/total:.1f}%)" for m in sorted(by_mouse))
    print(f"  {task}: N={total} | {parts}")
'''
)

# ---------------------------------------------------------------------------
# 2. Dataloader integrity
# ---------------------------------------------------------------------------
md(
    """## 2. Dataloader & test integrity audit

Stratified subset (all on demo; capped on official). Assert trial/unit/bin shapes, no test images, finite binary trials."""
)

code(
    r'''train_set = load_dataset(str(DATA), split="train", bin_ms=BIN_MS)
print(f"train samples: {len(train_set)}")

test_sets = {}
for task in ("task1", "task2", "task3"):
    try:
        test_sets[task] = load_dataset(str(DATA), split="test", task=task, bin_ms=BIN_MS)
        print(f"{task}: {len(test_sets[task])} samples")
    except Exception as e:
        print(f"{task}: UNAVAILABLE — {type(e).__name__}: {e}")


def audit_split(name: str, dset, *, expect_image: bool, expect_trials: int | None, n_max: int | None):
    if len(dset) == 0:
        print(f"{name}: empty")
        return
    labels = []
    for i in range(len(dset)):
        # lightweight metadata pass — load sample (needed for mouse/session)
        # For large official sets we only materialize the stratified subset below.
        labels.append(i)  # placeholder; rebuilt on subset
    # Build labels for stratification by scanning indices in chunks via actual loads of subset only
    # First pass: if small, label all; else random probe for labels then stratify
    if n_max is None or len(dset) <= n_max:
        idxs = np.arange(len(dset))
    else:
        # preliminary random sample 3x then stratify
        pre = rng.choice(len(dset), size=min(len(dset), max(n_max * 3, n_max)), replace=False)
        pre_labels = []
        for i in pre:
            s = dset[int(i)]
            pre_labels.append((s["mouse"], s["session"]))
        # map pre -> stratify among pre
        local = stratified_indices(pre_labels, n_max, rng)
        idxs = np.sort(pre[local])

    key_counter = defaultdict(int)
    shape_issues = []
    image_leaks = 0
    bad_trials = 0
    n_bins_expected = int(round(catalog["window_ms"] / BIN_MS))

    meta_keys = set()
    for i in idxs:
        s = dset[int(i)]
        meta_keys.update(s.keys())
        key_counter[(s["mouse"], s["session"], s["trials"].shape[0], s["n_units"])] += 1
        tr = s["trials"]
        exp_u = EXPECTED_UNITS.get(s["mouse"])
        exp_t = expect_trials
        if exp_u is not None and s["n_units"] != exp_u:
            shape_issues.append((s["sample_id"], f"n_units {s['n_units']}!={exp_u}"))
        if exp_t is not None and tr.shape[0] != exp_t:
            # demo/official should match; record but continue
            shape_issues.append((s["sample_id"], f"n_trials {tr.shape[0]}!={exp_t}"))
        if tr.shape[1] != s["n_units"] or tr.shape[2] != n_bins_expected:
            shape_issues.append((s["sample_id"], f"trials shape {tr.shape}"))
        if expect_image:
            if s.get("image") is None:
                shape_issues.append((s["sample_id"], "missing image"))
        else:
            if s.get("image") is not None:
                image_leaks += 1
        if tr.dtype.kind not in "bu" or tr.min() < 0 or tr.max() > 1:
            bad_trials += 1
        if not np.isfinite(tr.astype(np.float32)).all():
            bad_trials += 1

    print(f"\n=== {name} | audited {len(idxs)}/{len(dset)} ===")
    print("metadata keys:", sorted(meta_keys))
    print("note: character/stimulus ID beyond sample_id/target-index is NOT exposed on sample dict")
    print("(mouse, session, n_trials, n_units) counts:")
    for k, v in sorted(key_counter.items()):
        print(f"  {k}: {v}")
    print(f"shape_issues={len(shape_issues)} image_leaks={image_leaks} bad_trials={bad_trials}")
    if shape_issues[:5]:
        print("  examples:", shape_issues[:5])
    assert image_leaks == 0, f"{name}: test image leakage"
    assert bad_trials == 0, f"{name}: invalid trial tensors"


audit_split("train", train_set, expect_image=True, expect_trials=EXPECTED_TRIALS["train"], n_max=MAX_INTEGRITY_PER_TASK)
for task, ts in test_sets.items():
    audit_split(
        task,
        ts,
        expect_image=False,
        expect_trials=EXPECTED_TRIALS[task],
        n_max=MAX_INTEGRITY_PER_TASK,
    )
'''
)

# ---------------------------------------------------------------------------
# 3. Glyph panel + vocabulary
# ---------------------------------------------------------------------------
md(
    """## 3. Glyph panel + target / vocabulary audit

Pixel stats, mean/std glyph priors, and blake2b image hashes for repeat structure across mice/sessions."""
)

code(
    r'''def show_train_panel(dataset, n=N_SHOW, seed=SEED):
    local_rng = np.random.default_rng(seed)
    n = min(n, len(dataset))
    idxs = local_rng.choice(len(dataset), size=n, replace=False)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.8))
    if n == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for j, i in enumerate(idxs):
        sample = dataset[int(i)]
        rate = sample["trials"].mean(axis=0)
        axes[0, j].imshow(sample["image"], cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(f"{sample['sample_id']}\\n{sample['mouse']}/{sample['session']}", fontsize=8)
        axes[0, j].axis("off")
        axes[1, j].imshow(rate, aspect="auto", interpolation="nearest", cmap="magma")
        axes[1, j].set_xlabel("bin")
        axes[1, j].set_ylabel("unit" if j == 0 else "")
        if j:
            axes[1, j].set_yticks([])
    fig.suptitle("Train glyphs (top) vs mean spike presence (bottom)")
    fig.tight_layout()
    return fig

show_train_panel(train_set)
plt.show()
'''
)

code(
    r'''# --- Target & vocabulary audit ------------------------------------------------
n_scan = len(train_set) if MAX_HASH_SCAN is None else min(len(train_set), MAX_HASH_SCAN)
# Stratify scan indices by (mouse, session)
scan_labels = []
# For large sets, pre-sample indices then load; for small, all
if n_scan >= len(train_set):
    scan_idxs = np.arange(len(train_set))
else:
    # two-stage: random candidate pool then stratify
    cand = rng.choice(len(train_set), size=min(len(train_set), n_scan * 3), replace=False)
    labs = []
    for i in cand:
        s = train_set[int(i)]
        labs.append((s["mouse"], s["session"]))
    local = stratified_indices(labs, n_scan, rng)
    scan_idxs = np.sort(cand[local])

images = []
hashes = []
meta_rows = []
pixel_vals = None
fg_fracs = []

for i in scan_idxs:
    s = train_set[int(i)]
    img = np.asarray(s["image"], dtype=np.uint8)
    images.append(img)
    h = glyph_hash(img)
    hashes.append(h)
    meta_rows.append((s["mouse"], s["session"], h, s["sample_id"]))
    fg_fracs.append(float((img >= 128).mean()))
    if pixel_vals is None:
        pixel_vals = img.ravel()
    else:
        # reservoir-ish: keep unique value set via bincount accumulation
        pass

imgs = np.stack(images)
fg_fracs = np.asarray(fg_fracs)
uniq, counts = np.unique(imgs.ravel(), return_counts=True)
print("dtype:", imgs.dtype, "shape batch:", imgs.shape)
print("min/max:", int(imgs.min()), int(imgs.max()))
print("unique pixel intensities (value:count):")
for v, c in zip(uniq[:20], counts[:20]):
    print(f"  {int(v)}: {int(c)}")
if len(uniq) > 20:
    print(f"  ... ({len(uniq)} unique levels total)")
strict_binary = set(int(x) for x in uniq).issubset({0, 255})
print("strict binary {0,255}?:", strict_binary)
print(
    f"foreground frac ( >=128 ): mean={fg_fracs.mean():.4f} std={fg_fracs.std():.4f} "
    f"min={fg_fracs.min():.4f} max={fg_fracs.max():.4f}"
)

mean_glyph = imgs.mean(axis=0)
std_glyph = imgs.std(axis=0)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
axes[0].imshow(mean_glyph, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("pixel-wise mean glyph")
axes[0].axis("off")
axes[1].imshow(std_glyph, cmap="magma")
axes[1].set_title("pixel-wise std glyph")
axes[1].axis("off")
axes[2].hist(fg_fracs, bins=min(20, max(5, len(fg_fracs))), color="steelblue", edgecolor="white")
axes[2].set_title("fg fraction per sample")
axes[2].set_xlabel("fg frac")
fig.suptitle("Glyph prior / vocabulary scan")
fig.tight_layout()
plt.show()

# Hash vocabulary structure
from collections import Counter

hash_counts = Counter(hashes)
print(f"\nscanned samples: {len(hashes)} | unique glyphs (hash): {len(hash_counts)}")
print(f"repeats/glyph overall: mean={np.mean(list(hash_counts.values())):.2f} "
      f"max={max(hash_counts.values())} min={min(hash_counts.values())}")

# per (mouse, session)
by_ms = defaultdict(list)
for mouse, session, h, _sid in meta_rows:
    by_ms[(mouse, session)].append(h)
print("\nPer (mouse, session): n_samples, n_unique, mean repeats/glyph")
for k in sorted(by_ms):
    hh = by_ms[k]
    cc = Counter(hh)
    print(f"  {k}: n={len(hh)} unique={len(cc)} mean_rep={np.mean(list(cc.values())):.2f}")

# Cross-mouse / cross-session glyph sharing
hashes_by_mouse = defaultdict(set)
hashes_by_session = defaultdict(set)
for mouse, session, h, _sid in meta_rows:
    hashes_by_mouse[mouse].add(h)
    hashes_by_session[session].add(h)

mice = sorted(hashes_by_mouse)
if len(mice) >= 2:
    inter = set.intersection(*(hashes_by_mouse[m] for m in mice))
    print(f"\nGlyphs shared across mice {mice}: {len(inter)} / "
          f"union={len(set.union(*(hashes_by_mouse[m] for m in mice)))}")
else:
    print("\nOnly one mouse present in scan — skip cross-mouse overlap.")

sessions = sorted(hashes_by_session)
if len(sessions) >= 2:
    inter_s = set.intersection(*(hashes_by_session[s] for s in sessions))
    print(f"Glyphs shared across sessions {sessions}: {len(inter_s)} / "
          f"union={len(set.union(*(hashes_by_session[s] for s in sessions)))}")
else:
    print(f"Only one session in scan ({sessions}) — skip cross-session overlap.")

print(
    "\nTAKEAWAY: repeats of the same glyph hash enable multi-trial pseudo-Task1/2 "
    "validation. Character-grouped (hash-grouped) splits are mandatory — random "
    "sample splits leak Task1 by putting the same glyph in train and val."
)

# stash for baselines
VOCAB_META = meta_rows
VOCAB_IMGS = {h: img for (_m, _s, h, _id), img in zip(meta_rows, images)}
'''
)

# ---------------------------------------------------------------------------
# 4. PSTH + binning
# ---------------------------------------------------------------------------
md(
    """## 4. Population PSTHs (by mouse × session) & `BIN_MS` sensitivity

Stratified probe (all demo; up to 4000 official). Separate curves — do not collapse mice/sessions."""
)

code(
    r'''# Stratified train probe indices
if MAX_PROBE_TRAIN is None or len(train_set) <= MAX_PROBE_TRAIN:
    probe_idxs = np.arange(len(train_set))
else:
    cand = rng.choice(len(train_set), size=min(len(train_set), MAX_PROBE_TRAIN * 3), replace=False)
    labs = [(train_set[int(i)]["mouse"], train_set[int(i)]["session"]) for i in cand]
    # careful: loading 3x can be heavy; for official cand is 12k loads — acceptable for EDA
    local = stratified_indices(labs, MAX_PROBE_TRAIN, rng)
    probe_idxs = np.sort(cand[local])

print(f"PSTH probe size: {len(probe_idxs)}")

# Collect pop curves keyed by (mouse, session)
curves = defaultdict(list)  # (mouse,session) -> list of (B,)
unit_rate_acc = defaultdict(lambda: defaultdict(list))  # mouse -> session -> list of (U,) rates

for i in probe_idxs:
    s = train_set[int(i)]
    tr = s["trials"].astype(np.float32)
    pop = tr.mean(axis=(0, 1))  # (B,)
    curves[(s["mouse"], s["session"])].append(pop)
    unit_rate_acc[s["mouse"]][s["session"]].append(tr.mean(axis=(0, 2)))  # (U,)

# Plot PSTHs
keys = sorted(curves.keys())
n = len(keys)
ncols = min(3, max(1, n))
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows), squeeze=False)
for ax, key in zip(axes.ravel(), keys):
    arr = np.stack(curves[key])
    t = np.arange(arr.shape[1]) * BIN_MS
    mu, sd = arr.mean(0), arr.std(0)
    ax.plot(t, mu, color="C0")
    ax.fill_between(t, mu - sd, mu + sd, alpha=0.25, color="C0")
    # crude onset: first bin where mu exceeds baseline (first 20ms) + 2*sd_baseline
    base = mu[: max(1, 20 // max(BIN_MS, 1))]
    thr = base.mean() + 2 * (base.std() + 1e-9)
    onset_candidates = np.where(mu > thr)[0]
    onset = int(onset_candidates[0]) * BIN_MS if len(onset_candidates) else None
    ax.axvline(onset if onset is not None else 0, color="C3", ls="--", lw=1, alpha=0.8)
    ax.set_title(f"{key[0]}/{key[1]}  onset~{onset}ms", fontsize=9)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("P(spike)")
for ax in axes.ravel()[n:]:
    ax.axis("off")
fig.suptitle("Population PSTH by (mouse, session) — train probe")
fig.tight_layout()
plt.show()

# Temporal binning diagnostic on a small stratified subset
bin_list = (1, 5, 10, 25)
diag_n = min(len(probe_idxs), 64 if USE_OFFICIAL else len(probe_idxs))
diag_idxs = probe_idxs[:diag_n]
rows = []
for bin_ms in bin_list:
    spars = []
    var_unit = []
    for i in diag_idxs:
        s = train_set[int(i)]
        tr = s["trials"]
        reb = tr if bin_ms == 1 else rebin_sum(tr, bin_ms)
        # presence after rebin: any spike in window
        presence = (reb > 0).astype(np.float32)
        spars.append(1.0 - float(presence.mean()))
        # unit variance of mean rates across trials (if T>1) else across time
        rates = presence.mean(axis=2)  # (T,U)
        var_unit.append(float(rates.var()))
    rows.append((bin_ms, float(np.mean(spars)), float(np.mean(var_unit))))

print(f"{'bin_ms':>6} {'sparsity':>10} {'var(rate)':>10}")
for bin_ms, sp, vv in rows:
    print(f"{bin_ms:6d} {sp:10.4f} {vv:10.6f}")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label="sparsity (zero bins)")
ax.set_xlabel("bin_ms")
ax.set_ylabel("sparsity")
ax.set_title("Temporal binning diagnostic (presence after rebin)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()
'''
)

# ---------------------------------------------------------------------------
# 5 & 6 Unit health + drift + SNR
# ---------------------------------------------------------------------------
md(
    """## 5–6. Unit health, cross-session drift, multi-trial SNR

Aggregate unit rates across many samples (not a single 250 ms trial). Include train + test spike tensors only (no label leakage)."""
)

code(
    r'''# Aggregate unit mean rates per (mouse, session, source)
# Sources: train, task1, task2, task3

def collect_unit_rates(dset, n_max, tag):
    """Return dict session -> list of (U,) mean rates."""
    if dset is None or len(dset) == 0:
        return {}
    if n_max is None or len(dset) <= n_max:
        idxs = np.arange(len(dset))
    else:
        cand = rng.choice(len(dset), size=min(len(dset), n_max * 3), replace=False)
        labs = [(dset[int(i)]["mouse"], dset[int(i)]["session"]) for i in cand]
        local = stratified_indices(labs, n_max, rng)
        idxs = np.sort(cand[local])
    out = defaultdict(lambda: defaultdict(list))  # mouse -> session -> rates
    for i in idxs:
        s = dset[int(i)]
        rate = s["trials"].astype(np.float32).mean(axis=(0, 2))  # P(spike) per unit per bin avg
        # convert approx to Hz: P * (1000/BIN_MS) spikes/sec if binary Bernoulli per bin
        hz = rate * (1000.0 / BIN_MS)
        out[s["mouse"]][s["session"]].append(hz)
    print(f"{tag}: aggregated {len(idxs)} samples")
    return out


rate_maps = {
    "train": collect_unit_rates(train_set, MAX_PROBE_TRAIN, "train"),
}
for task, ts in test_sets.items():
    nmax = MAX_INTEGRITY_PER_TASK if USE_OFFICIAL else None
    # for unit health use same probe scale as train when possible
    rate_maps[task] = collect_unit_rates(ts, MAX_PROBE_TRAIN if task != "task2" else MAX_PROBE_TRAIN, task)


def session_mean_rates(mouse_map):
    """mouse_map: session -> list[(U,)] -> session -> (U,) mean"""
    return {sess: np.mean(np.stack(v), axis=0) for sess, v in mouse_map.items() if len(v)}


# Silent units + correlation matrices per mouse
for mouse in sorted(set(m for src in rate_maps.values() for m in src)):
    # merge sessions across sources (prefer train for s1-4, task2 for s5)
    merged = defaultdict(list)
    for src_name, src in rate_maps.items():
        if mouse not in src:
            continue
        for sess, lst in src[mouse].items():
            merged[sess].extend(lst)
    means = session_mean_rates(merged)
    if not means:
        continue
    print(f"\n=== Unit health: {mouse} ===")
    for sess in sorted(means):
        r = means[sess]
        silent = int((r == 0).sum())
        near = int((r < 0.1).sum())
        print(f"  {sess}: U={len(r)} silent(0Hz)={silent} near-dead(<0.1Hz)={near} "
              f"median={np.median(r):.3f}Hz mean={r.mean():.3f}Hz")

    sessions = sorted(means.keys())
    if len(sessions) >= 2:
        # align units by index (same mouse)
        U = min(len(means[s]) for s in sessions)
        mat = np.zeros((len(sessions), len(sessions)))
        vecs = [means[s][:U] for s in sessions]
        for a in range(len(sessions)):
            for b in range(len(sessions)):
                mat[a, b] = np.corrcoef(vecs[a], vecs[b])[0, 1]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        im = axes[0].imshow(mat, vmin=-1, vmax=1, cmap="coolwarm")
        axes[0].set_xticks(range(len(sessions)))
        axes[0].set_yticks(range(len(sessions)))
        axes[0].set_xticklabels(sessions, rotation=45, ha="right", fontsize=8)
        axes[0].set_yticklabels(sessions, fontsize=8)
        axes[0].set_title(f"{mouse}: session rate corr")
        fig.colorbar(im, ax=axes[0], fraction=0.046)
        # boxplot of unit rates by session
        axes[1].boxplot([means[s] for s in sessions], labels=sessions, showfliers=False)
        axes[1].set_ylabel("unit mean rate (Hz approx)")
        axes[1].set_title(f"{mouse}: rate distribution shift")
        axes[1].tick_params(axis="x", rotation=45)
        fig.tight_layout()
        plt.show()

        # Optional: effect of per-session z-scoring on session5 vs others
        if "session5" in means and any(s != "session5" for s in sessions):
            ref = [s for s in sessions if s != "session5"]
            ref_stack = np.stack([means[s][:U] for s in ref], axis=0)
            ref_mu, ref_sd = ref_stack.mean(0), ref_stack.std(0) + 1e-8
            s5 = means["session5"][:U]
            raw_corr = np.mean([np.corrcoef(s5, means[s][:U])[0, 1] for s in ref])
            s5z = (s5 - s5.mean()) / (s5.std() + 1e-8)
            refz = (ref_stack - ref_stack.mean(1, keepdims=True)) / (ref_stack.std(1, keepdims=True) + 1e-8)
            z_corr = np.mean([np.corrcoef(s5z, refz[i])[0, 1] for i in range(len(ref))])
            print(f"  Task2 drift check: mean corr(session5, s1-4) raw={raw_corr:.3f} | "
                  f"after per-vector z-score={z_corr:.3f}")

# Multi-trial SNR gain on task1 / task2
print("\n=== Multi-trial SNR (variance of unit rates) ===")
for task in ("task1", "task2"):
    ts = test_sets.get(task)
    if ts is None or len(ts) == 0:
        continue
    n_take = min(len(ts), 32 if USE_OFFICIAL else len(ts))
    idxs = rng.choice(len(ts), size=n_take, replace=False)
    single_vars = []
    mean_vars = []
    T_obs = []
    for i in idxs:
        s = ts[int(i)]
        tr = s["trials"].astype(np.float32)  # (T,U,B)
        T = tr.shape[0]
        T_obs.append(T)
        trial_rates = tr.mean(axis=2)  # (T,U)
        # variance across trials of each unit, then mean over units
        if T >= 2:
            single_vars.append(float(trial_rates.var(axis=0).mean()))
            # bootstrap-like: variance of cumulative mean — theoretical 1/T
            mu = trial_rates.mean(axis=0)
            # empirical var of single vs mean: compare mean across random single trial vs all-mean stability
            # Use leave-one-scale: var across trials of rates, vs var of (mean of T) estimated via split-half
            half = max(1, T // 2)
            m1 = trial_rates[:half].mean(0)
            m2 = trial_rates[half : half * 2].mean(0) if T >= 2 else m1
            mean_vars.append(float(((m1 - m2) ** 2).mean()))
        else:
            single_vars.append(float(trial_rates.var()))
            mean_vars.append(float(trial_rates.var()))
    Tmed = int(np.median(T_obs)) if T_obs else 0
    print(f"{task}: n={n_take} trials/sample≈{Tmed} | "
          f"mean unit-var across trials={np.mean(single_vars):.6f} | "
          f"split-half mean-var={np.mean(mean_vars):.6f} | "
          f"ratio single/half≈{(np.mean(single_vars)+1e-12)/(np.mean(mean_vars)+1e-12):.2f} "
          f"(expect order ~T if Poisson)")
'''
)

# ---------------------------------------------------------------------------
# 7. OCF floors + within-mouse NN
# ---------------------------------------------------------------------------
md(
    """## 7. OCF calibration floors & within-mouse neural NN baselines

`score(pred, ref)` expects **pred ∈ [0,1] float** and **ref ∈ {0,1}**.  
`eval_ocf` mirrors PNG path: `pred_uint8/255`, `gt_uint8 >= 128`.

**No cross-mouse padding** — unit *i* is not comparable across mice."""
)

code(
    r'''# Build per-mouse banks from train_set
mouse_ids = sorted({train_set[i]["mouse"] for i in range(min(len(train_set), 64))} | 
                   ({train_set[i]["mouse"] for i in rng.choice(len(train_set), size=min(32, len(train_set)), replace=False)}))
# robust: scan probe_idxs / all for mouse list
mouse_ids = sorted({train_set[int(i)]["mouse"] for i in (probe_idxs if len(probe_idxs) else range(len(train_set)))})
print("mice in train probe:", mouse_ids)


def build_mouse_bank(mouse: str, n_bank: int | None):
    # gather indices for this mouse
    # Prefer reusing probe_idxs then fill
    idxs = [int(i) for i in probe_idxs if train_set[int(i)]["mouse"] == mouse]
    if n_bank is not None and len(idxs) > n_bank:
        # stratify by session among idxs
        labs = [(train_set[i]["session"],) for i in idxs]
        local = stratified_indices(labs, n_bank, rng)
        idxs = list(np.asarray(idxs)[local])
    elif n_bank is not None and len(idxs) < n_bank and len(train_set) > len(idxs):
        # try add more from full set without loading all: random search
        need = n_bank - len(idxs)
        extra = []
        tries = 0
        seen = set(idxs)
        while len(extra) < need and tries < n_bank * 20:
            j = int(rng.integers(0, len(train_set)))
            tries += 1
            if j in seen:
                continue
            if train_set[j]["mouse"] == mouse:
                extra.append(j)
                seen.add(j)
        idxs.extend(extra)
    X_raw, X_win, sessions, imgs, hashes = [], [], [], [], []
    for i in idxs:
        s = train_set[i]
        if s.get("image") is None:
            continue
        X_raw.append(mean_rate_vector(s))
        X_win.append(windowed_rate_vector(s, n_windows=5))
        sessions.append(s["session"])
        imgs.append(np.asarray(s["image"], dtype=np.uint8))
        hashes.append(glyph_hash(s["image"]))
    if not X_raw:
        return None
    return {
        "X_raw": np.stack(X_raw),
        "X_win": np.stack(X_win),
        "sessions": sessions,
        "imgs": np.stack(imgs),
        "hashes": hashes,
        "idxs": idxs,
    }


banks = {}
for mouse in mouse_ids:
    banks[mouse] = build_mouse_bank(mouse, N_BANK_PER_MOUSE)
    b = banks[mouse]
    if b is None:
        print(mouse, ": empty bank")
    else:
        print(f"{mouse}: bank n={len(b['hashes'])} U={b['X_raw'].shape[1]} "
              f"sessions={sorted(set(b['sessions']))} unique_glyphs={len(set(b['hashes']))}")


def nn_predict(X_val, X_mem, imgs_mem):
    # chunked L2 for memory safety
    preds = []
    bs = 64
    for start in range(0, len(X_val), bs):
        xv = X_val[start : start + bs]
        d2 = ((xv[:, None, :] - X_mem[None, :, :]) ** 2).sum(-1)
        preds.append(imgs_mem[d2.argmin(1)])
    return np.concatenate(preds, axis=0)


def split_seen_unseen(hashes, imgs, frac_val=0.25):
    """Character-grouped split: hold out glyph hashes (Task1 proxy) vs keep seen (Task3 proxy).

    Returns
    -------
    unseen_idx, seen_val, mem_idx_unseen, seen_mem, unseen_h, seen_h
    """
    n = len(hashes)
    order = rng.permutation(n)
    uniq = list(dict.fromkeys([hashes[i] for i in order]))

    if len(uniq) == 1:
        # Demo edge: single glyph — no Task1-proxy; sample holdout for Task3-proxy only
        n_val = max(1, n // 4)
        seen_val = order[:n_val]
        seen_mem = order[n_val:]
        if len(seen_mem) == 0:
            seen_mem = order[max(0, n_val - 1) :]
            seen_val = order[: max(1, n_val - 1)] if n > 1 else order[:1]
            if len(seen_val) and seen_val[0] in set(seen_mem.tolist()):
                seen_val = order[:1]
                seen_mem = order[1:] if n > 1 else order[:1]
        return (
            np.array([], dtype=int),
            np.asarray(seen_val, dtype=int),
            np.asarray(seen_mem, dtype=int),
            np.asarray(seen_mem, dtype=int),
            set(),
            set(uniq),
        )

    n_unseen_h = max(1, int(round(len(uniq) * frac_val)))
    unseen_h = set(uniq[:n_unseen_h])
    seen_h = set(uniq[n_unseen_h:])
    if not seen_h:
        move = uniq[n_unseen_h - 1]
        unseen_h.remove(move)
        seen_h.add(move)

    unseen_idx = np.array([i for i, h in enumerate(hashes) if h in unseen_h], dtype=int)
    seen_idx_all = np.array([i for i, h in enumerate(hashes) if h in seen_h], dtype=int)
    mem_idx_unseen = seen_idx_all  # memory for Task1-proxy excludes unseen hashes

    if len(seen_idx_all) >= 2:
        perm = rng.permutation(len(seen_idx_all))
        n_sv = max(1, len(seen_idx_all) // 5)
        seen_val = seen_idx_all[perm[:n_sv]]
        seen_mem = seen_idx_all[perm[n_sv:]]
        if len(seen_mem) == 0:
            seen_mem = seen_idx_all[perm[n_sv - 1 :]]
            seen_val = seen_idx_all[perm[: n_sv - 1]] if n_sv > 1 else seen_idx_all[perm[:1]]
    else:
        seen_val = seen_idx_all[:0]
        seen_mem = seen_idx_all

    return unseen_idx, seen_val, mem_idx_unseen, seen_mem, unseen_h, seen_h


ocf_rows = []

for mouse, bank in banks.items():
    if bank is None or len(bank["hashes"]) < 2:
        print(f"{mouse}: skip baselines (need >=2 samples)")
        continue
    imgs = bank["imgs"]
    hashes = bank["hashes"]
    sessions = bank["sessions"]
    X_raw = bank["X_raw"]
    X_win = bank["X_win"]
    X_z = zscore_by_session(X_raw.copy(), sessions)
    X_win_z = zscore_by_session(X_win.copy(), sessions)

    # Trivial floors on a small eval slice (first min(16,n) as GT refs)
    n_ref = min(16, len(imgs))
    refs = imgs[:n_ref]
    black = np.zeros_like(refs)
    mean_img = imgs.mean(axis=0).astype(np.float32)
    mean_u8 = np.clip(mean_img, 0, 255).astype(np.uint8)
    mean_bin = ((mean_img >= 128) * 255).astype(np.uint8)
    shuf_idx = rng.permutation(len(imgs))[:n_ref]
    shuf = imgs[shuf_idx]

    floors = {
        "all_black": eval_ocf(black, refs, device="cpu"),
        "mean_gray": eval_ocf(np.stack([mean_u8] * n_ref), refs, device="cpu"),
        "mean_bin128": eval_ocf(np.stack([mean_bin] * n_ref), refs, device="cpu"),
        "random_glyph": eval_ocf(shuf, refs, device="cpu"),
    }
    print(f"\n=== {mouse} OCF trivial floors (n={n_ref}) ===")
    for k, v in floors.items():
        print(f"  {k:12s}: mean={float(v.mean()):5.2f}  std={float(v.std()):5.2f}")

    print(
        "  reading: black≈0 if refs have strokes; mean_gray tests blur/density bias; "
        "mean_bin tests thresholded prior; random_glyph shows false-positive contour matches."
    )

    unseen_idx, seen_val, mem_idx_unseen, seen_mem, unseen_h, seen_h = split_seen_unseen(hashes, imgs)

    feat_sets = {
        "raw_rate": (X_raw, X_raw),
        "session_z_rate": (X_z, X_z),
        "win5_z": (X_win_z, X_win_z),
    }

    print(f"=== {mouse} within-mouse NN (character-grouped) ===")
    mouse_macro = []
    for feat_name, (X_all, _) in feat_sets.items():
        # Unseen-glyph (Task1 retrieval ceiling): memory excludes unseen hashes entirely
        if len(unseen_idx) and len(mem_idx_unseen):
            pred_u = nn_predict(X_all[unseen_idx], X_all[mem_idx_unseen], imgs[mem_idx_unseen])
            ocf_u = eval_ocf(pred_u, imgs[unseen_idx], device="cpu")
            u_mean = float(ocf_u.mean())
        else:
            u_mean = float("nan")
        # Seen-glyph (Task3 proxy): memory is other samples (may share glyph)
        if len(seen_val) and len(seen_mem):
            pred_s = nn_predict(X_all[seen_val], X_all[seen_mem], imgs[seen_mem])
            ocf_s = eval_ocf(pred_s, imgs[seen_val], device="cpu")
            s_mean = float(ocf_s.mean())
        else:
            s_mean = float("nan")
        print(f"  {feat_name:14s} | Task1-proxy(unseen)={u_mean:6.2f} (n={len(unseen_idx)}) | "
              f"Task3-proxy(seen)={s_mean:6.2f} (n={len(seen_val)})")
        ocf_rows.append({
            "mouse": mouse,
            "feat": feat_name,
            "unseen": u_mean,
            "seen": s_mean,
        })
        if np.isfinite(u_mean) and np.isfinite(s_mean):
            mouse_macro.append(0.5 * (u_mean + s_mean))
        elif np.isfinite(s_mean):
            mouse_macro.append(s_mean)
        elif np.isfinite(u_mean):
            mouse_macro.append(u_mean)

    if mouse_macro:
        print(f"  mouse macro (avg of available proxies): {float(np.mean(mouse_macro)):.2f}")

# Unweighted macro across mice for best feat if available
if ocf_rows:
    print("\nUnweighted macro across mice (equal mouse weight):")
    for feat in sorted({r["feat"] for r in ocf_rows}):
        sub = [r for r in ocf_rows if r["feat"] == feat]
        u = np.nanmean([r["unseen"] for r in sub])
        s = np.nanmean([r["seen"] for r in sub])
        print(f"  {feat:14s} | unseen_macro={u:6.2f} | seen_macro={s:6.2f} | "
              f"equal_proxy_mean={np.nanmean([u, s]):6.2f}")
'''
)

# ---------------------------------------------------------------------------
# 8. Takeaways
# ---------------------------------------------------------------------------
md(
    """## 8. Data-driven modeling checklist → `02_local_val_protocol.ipynb`

Fill from the numbers above (demo smoke first; re-run with `USE_OFFICIAL=True` before trusting CV design).

### Validation blueprint (equal 1/3 + 1/3 + 1/3)
1. **Task1 proxy:** hold out **glyph hashes** never seen in train folds; allow multi-trial pooling when constructing pseudo-repeats from remaining sessions/mice if available.
2. **Task2 proxy:** hold out an entire **session** (especially behavior of a left-out day); evaluate seen glyphs with ≤4-trial pooling; apply **per-(mouse, session) unit z-score** if drift plots show session5 shift.
3. **Task3 proxy:** seen glyphs, **single trial**, no averaging.
4. Report `S1, S2, S3, S_final=(S1+S2+S3)/3` — never N-weighted.

### Representation
- Prefer **within-mouse** encoders (134 vs 78 units are not aligned).
- Start temporal binning near the PSTH peak window; compare `bin_ms ∈ {1,5,10,25}` using the sparsity/variance table.
- Trial-average Task1/2 inputs; keep a single-trial head/path for Task3.

### Loss / priors from OCF floors
- If `mean_bin128` ≫ `all_black` but ≪ good NN, density priors help but contours dominate.
- If `random_glyph` is non-trivial, OCF grants partial credit for plausible strokes — use edge/Dice/OCF-proxy losses, not MSE alone.
- Anti-aliased vs binary glyphs: match submission `uint8` PNG path via `eval_ocf`.

### Hard stops
- No cross-mouse Euclidean NN.
- No random sample splits that leak glyph identity into Task1 folds.
- No Kaggle upload from this notebook."""
)

code(
    r'''print("=" * 64)
print("EDA baseline complete")
print(f"DATA={DATA}")
print(f"USE_OFFICIAL={USE_OFFICIAL} | BIN_MS={BIN_MS} | SEED={SEED}")
print(f"ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT} (must stay False)")
print("Next: 02_local_val_protocol.ipynb with equal-task CV")
print("=" * 64)
assert ALLOW_KAGGLE_SUBMIT is False
'''
)

NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {NB_PATH} cells={len(nb['cells'])}")
