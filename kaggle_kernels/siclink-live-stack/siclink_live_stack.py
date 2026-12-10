# %% [markdown]
# # SiClink | Identify + Self-Train | LB 48.144
#
# Best confirmed public LB **48.14393** (`STACK = "exp192"`, the default; all 30,200 rows are on the public LB, no private split).
#
# This notebook rebuilds our team's current submission for the
# [SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge)
# and writes `submission.csv`, so the submit can be made from the notebook output instead of a file upload.
#
# **Credit.** The approach is built on the public notebook
# [SiClink | Identify, don't generate | LB 35.717](https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717)
# by [mufasasimon](https://www.kaggle.com/mufasasimon). It showed that the task is *identification* (a crisp copy of
# the right glyph scores 100 on OCF, a blurry average scores near 0). It also contributed the kernel ridge regression
# encoding model, the Poisson likelihood with reliability weights, and the 340 embedded Task-1 candidate glyphs.
# Our code ports it in `siclink/exp28_krr_assign` (bundled here), and EXP168's day model uses its `krr` and
# `reliability` functions directly. Please upvote the original. Full credits and licenses are at the end.
#
# ## Contents
# 1. Configuration
# 2. Locate inputs and verify the bundle
# 3. Set up the code closure
# 4. Task 2 decode per mouse (EXP121 -> EXP168 -> EXP182 -> EXP192)
# 5. Package, convert with the official adapter, verify against the logged package
# 6. Credits, licenses and compliance
#
# ## Summary
# | | |
# |---|---|
# | Output | `/kaggle/working/submission.csv`: `sample_id`, `prediction` (base64 64x64 mode-L PNG, white on black), 30,200 rows; `stack_report.json` |
# | Runtime | about 3 minutes on CPU (`exp192`: a few minutes more); no GPU, no internet |
# | Inputs | competition data (also supplies the official `convert_to_kaggle.py` adapter) + public dataset [`moranzavdi/siclink-identify-self-train-data`](https://www.kaggle.com/datasets/moranzavdi/siclink-identify-self-train-data) |
# | Default | `STACK = "exp192"` (best confirmed LB, 48.14393) |
#
# | `STACK` | What is rebuilt | Public LB |
# |---|---|---|
# | `exp121` | EXP121 package (T1/T3 + T2 LDA fusion) | 47.89296 |
# | `exp168` | + EXP168 T2 Poisson self-training on session5 | 47.97608 |
# | `exp182` | + EXP182 T2 LDA-template self-training on session5 | not submitted alone |
# | `exp192` | + EXP192 T2 test-time averaging over 5 response-window shifts | **48.14393** |
#
# ## Method in brief
# * **Tasks 1 and 3**: rasters come from the EXP121 package unchanged (EXP168 and EXP182 change Task 2 only).
# * **Task 2** (session 5, 2,748 trials per mouse, glyphs from the 2,748-picture training bank):
#   1. **EXP121**: fused log-likelihood `L_ship` over the bank from metric nets and an LDA view, decoded by
#      minimum-Bayes-risk (MBR) over an OCF utility matrix (`tau = 0.17`).
#   2. **EXP168**: transductive self-training. The most confident rows (rho = 0.4, unique glyphs) become
#      pseudo-labels; per-unit firing rates on session 5 are refit by kernel ridge regression (kappa = 4.0) with
#      cross-fitting, and their Poisson log-likelihood is added (alpha = 0.25). Two rounds.
#   3. **EXP182**: the same idea for the LDA templates (rho = 0.6, kappa = 1.0, alpha = 0.5).
#   4. **EXP192**: test-time averaging. The session-5 spike raster (25 bins of 10 ms) is shifted by -2, -1, 0, +1, +2
#      bins (zero fill); the target-day views (metric nets, LDA view, spike counts) are recomputed for each shift,
#      EXP168 + EXP182 run on each, and the five final log-likelihoods are averaged before the MBR decode. Source-day
#      parameters stay fixed. In 2-fold CV this added +0.38 Task-2 OCF over EXP182 (z 2.7, positive on every mouse).
#
# ## Reproducibility
# Two inputs are computed on our Mac and stored in the dataset, because they do not come out the same on Kaggle CPUs:
# * the **neural-net logits** (`L_ship`, `L_base`, LDA view `P`, `A`, `q`; for `exp192` also `L_ship` and `q` of
#   each shifted session-5 raster): MPS vs CPU flips 31 Task-2 rows;
# * the **pseudo-label sets**: a one-ulp float32 difference swaps one row at the rho cutoff. The notebook still
#   recomputes every set and reports how many match (`pseudo_sets_same_as_mac`), then uses the Mac's.
#
# Everything else (stimulus kernel, rate fits, solves, decodes, packaging, adapter) runs here. The last cell
# compares a sha256 over every decoded raster with the logged package; with `STRICT = True` a mismatch stops the run
# before `submission.csv` is written. CSV bytes differ from the Mac file only because the adapter re-encodes PNGs.
#
# ## 1. Configuration
# Environment variables override the defaults when the notebook is run outside Kaggle.

# %%
import os

STACK = os.environ.get("SICLINK_STACK", "exp192")      # exp121 | exp168 | exp182 | exp192 (see the table above)
STRICT = os.environ.get("SICLINK_STRICT", "1") == "1"  # stop if any raster differs from the Mac package
OUT_DIR = os.environ.get("SICLINK_OUT", "/kaggle/working")
INPUT_ROOTS = os.environ.get("SICLINK_INPUT", "/kaggle/input").split(":")
REPO = os.environ.get("SICLINK_REPO", "/tmp/siclink_repo")  # scratch copy of the bundled repo code
DIAG = os.environ.get("SICLINK_DIAG", "0") == "1"   # dump mice1 intermediates for a cross-platform parity check
assert STACK in ("exp121", "exp168", "exp182", "exp192")

# %% [markdown]
# ## 2. Locate inputs and verify the bundle
# Finds the competition data (the folder with `catalog.json`) and the dataset bundle (`MANIFEST.json`), then checks
# every bundle file against the sha256 recorded when it was built.

# %%
import base64
import csv
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

MAC_ROOT = "/Volumes/pics/kaggle/SiClink/Untitled"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def find_one(pattern, check=lambda p: True):
    hits = [p for r in INPUT_ROOTS for p in sorted(Path(r).rglob(pattern)) if check(p)]
    return hits[0] if hits else None


def find_bundle():
    man = find_one("MANIFEST.json", lambda p: "siclink_live_stack" in p.read_text()[:200])
    if man is not None:
        return man.parent
    tar = find_one("siclink_live_stack*.tar*")
    assert tar is not None, "dataset siclink-identify-self-train-data not attached"
    dst = Path("/tmp/siclink_bundle")
    if not (dst / "MANIFEST.json").exists():
        with tarfile.open(tar) as t:
            t.extractall(dst)
    hits = list(dst.rglob("MANIFEST.json"))
    assert len(hits) == 1
    return hits[0].parent


DATA = find_one("catalog.json", lambda p: (p.parent / "test/task2/mice1/session5.npz").exists()
                and (p.parent / "train/mice1/session4.npz").exists())
assert DATA is not None, "competition data not attached"
DATA = DATA.parent
BUNDLE = find_bundle()
MAN = json.loads((BUNDLE / "MANIFEST.json").read_text())
log(f"data: {DATA}\nbundle: {BUNDLE}")
bad = [f for f, h in MAN["files"].items() if hashlib.sha256((BUNDLE / f).read_bytes()).hexdigest() != h]
assert not bad, f"bundle files changed: {bad[:5]}"

# %% [markdown]
# ## 3. Set up the code closure
# The bundle carries the exact repo files the EXP168/EXP182 scripts import (traced from a full package run). They are
# copied to `REPO`, the team's absolute paths are pointed at that copy, and the competition data is linked as
# `data/official_dataset`, the path the code expects.

# %%
repo = Path(REPO)
if repo.exists():
    shutil.rmtree(repo)
shutil.copytree(BUNDLE / "code", repo)
for p in repo.rglob("*.py"):
    s = p.read_text()
    if MAC_ROOT in s:
        p.write_text(s.replace(MAC_ROOT, str(repo)))
(repo / "data").mkdir(exist_ok=True)
os.symlink(DATA, repo / "data/official_dataset")
os.environ["FOLD"] = "0"
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(repo))
os.chdir(repo)

import scripts.run_exp168_t2_self_train as e168  # noqa: E402
import scripts.run_exp182_t2_lda_self_train as e182  # noqa: E402
from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.exp32_promoted import prepare_stimuli  # noqa: E402
from siclink.exp121_core.common import MICE, SESSIONS, _block_counts, _catalog, load_train  # noqa: E402

# The official adapter ships with the competition files (Data tab), not with our dataset: copy it from there.
ADAPTER = find_one("convert_to_kaggle.py", lambda p: "kaggle_submission_adapter" in str(p) and BUNDLE not in p.parents)
assert ADAPTER is not None, "convert_to_kaggle.py not found in the competition input"
(repo / "sources/kaggle_submission_adapter").mkdir(parents=True, exist_ok=True)
shutil.copy(ADAPTER, repo / "sources/kaggle_submission_adapter/convert_to_kaggle.py")
log(f"adapter: {ADAPTER}")
sys.path.insert(0, str(repo / "sources/kaggle_submission_adapter"))
from convert_to_kaggle import convert  # noqa: E402

G = 2748
e168.G = G
TAU = float(MAN["tau"])
e168.TAU = TAU
REAL_PSEUDO = e168.pseudo


def load_task2(mouse):
    """Same as scripts/run_exp122_refit.load_task2."""
    root, blocks = _catalog()
    e = next(b for b in blocks if b.get("task") == "task2" and b["mouse"] == mouse and b["session"] == "session5")
    X, B, d = _block_counts(root / e["path"], int(e["n_units"]))
    assert len(d["group_ptr"]) == G + 1 and (np.diff(d["group_ptr"]) == 4).all()
    ids = np.asarray(d["sample_ids"]).astype(str)
    return X.reshape(G, 4, -1, 25), ids


class FrozenPseudo:
    """Stand-in for e168.pseudo: computes its own set (for the report) and returns the Mac's frozen set."""

    def __init__(self, z, real):
        self.sets = [(z[f"rows{i}"], z[f"labels{i}"]) for i in range(int(z["n"]))]
        self.real, self.i, self.same = real, 0, []

    def __call__(self, *a, **k):
        r, lab = self.real(*a, **k)
        fr, flab = self.sets[self.i]
        self.i += 1
        self.same.append(bool(np.array_equal(r, fr) and np.array_equal(lab, flab)))
        return fr, flab


def shift_bins(x, k):
    """EXP192 window shift of a (..., 25) spike raster by k bins with zero fill (scripts/run_exp192_t2_window_tta.py)."""
    x = x.astype(np.float32)
    if k == 0:
        return x
    out = np.zeros_like(x)
    if k > 0:
        out[..., k:] = x[..., :-k]
    else:
        out[..., :k] = x[..., -k:]
    return out


class FrozenCfg:
    """The three tensors of the EXP121 target-day Cfg that EXP182's LdaDay reads (P, A, Q.mean(1))."""

    def __init__(self, z):
        self.P, self.A, self.Q = z["P"], z["A"], z["q"][:, None, :]


# %% [markdown]
# ## 4. Task 2 decode per mouse
# For each mouse: check the EXP121 decode from the frozen logits (must equal the shipped ids), build session-5 and
# training spike counts from the raw competition data, run EXP168 self-training and, for `exp182`, EXP182 LDA
# self-training. The per-mouse report shows how many rows each stage changed and the agreement with the Mac.

# %%
pics = ((np.load(DATA / "train/pictures.npz")["images"] >= 128) * 255).astype("B")
U2 = np.asarray(np.load(BUNDLE / "frozen/utility_ffull.npy"), np.float32)
cand = np.unpackbits(np.frombuffer(__import__("zlib").decompress(base64.b64decode(
    (repo / "siclink/exp28_krr_assign/data/CAND_BITS.b64").read_text())), dtype="B")).reshape(340, 64, 64) * 255
kernel, _ = prepare_stimuli(pics, cand)
_, rho, kap, rounds, alpha = e168.parse_key(MAN["live_setting"])
arm, r182, k182, a182 = MAN["setting182"].split("_")
r182, k182, a182 = float(r182[3:]), float(k182[3:]), float(a182[1:])

pred, base_idx, report = {}, {}, dict(stack=STACK, tau=TAU, mice={})
for mouse in MICE:
    z = np.load(BUNDLE / f"frozen/t2_frozen_{mouse}.npz")
    L_ship, L_base = z["L_ship"], z["L_base"]
    xt, ids = load_task2(mouse)
    assert np.array_equal(ids, z["ids"].astype(str))
    p121 = (posterior(L_ship, TAU) @ U2.T).argmax(1)
    n121 = int((p121 != z["idx121"]).sum())
    assert n121 == 0, f"EXP121 decode differs on {n121} rows for {mouse}"
    p = p121
    rep = dict(exp121_parity=G)
    if STACK != "exp121":
        fz = np.load(BUNDLE / f"frozen/pseudo_{mouse}.npz")
        e168.pseudo = fp = FrozenPseudo(fz, REAL_PSEUDO)
        tr = [load_train(mouse, s) for s in SESSIONS]
        counts = [a[0].sum(-1).astype(np.float32) for a in tr] + [xt.sum(-1).astype(np.float32)]
        day = e168.Day(counts, [0, 1, 2, 3], 4, kernel)
        L168 = e168.selftrain_L(day, L_ship, L_base, U2, rho, kap, rounds, alpha)
        if DIAG and mouse == "mice1":
            Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(OUT_DIR) / "diag_mice1.npz", K=kernel["K_tt"], lam=kernel["lam"], r_src=day.r_src,
                                w=day.w, y=day.y, L168=L168, np_version=np.__version__)
        P0, p168 = e168.mbr(L168, U2)
        rep["exp168_changed_vs_exp121"] = int((p168 != p121).sum())
        p = p168
        if STACK in ("exp182", "exp192"):
            lday = e182.LdaDay(FrozenCfg(z), kernel)
            rows, labels = e168.pseudo(P0, p168, r182)
            L = L168 + a182 * add_evidence(L_base, lday.z_st(rows, labels, k182), None)
            _, p182 = e168.mbr(L, U2)
            rep["exp182_changed_vs_exp168"] = int((p182 != p168).sum())
            p = p182
        e168.pseudo = REAL_PSEUDO
        rep["pseudo_sets_same_as_mac"] = f"{sum(fp.same)}/{len(fp.same)}"
        rep["decode_same_as_mac"] = int((p == fz["p182" if STACK in ("exp182", "exp192") else "p168"]).sum())
        if STACK == "exp192":
            # EXP192: rerun EXP168 + EXP182 on each shifted session-5 raster and average the final log-likelihoods.
            tz = np.load(BUNDLE / f"frozen/tta192_{mouse}.npz")
            Ls, same = [], []
            for k in tz["shifts"].tolist():
                if k == 0:
                    Ls.append(L)                       # the EXP182 log-likelihood computed above
                    continue
                sets = {"n": rounds + 1, **{f"rows{i}": tz[f"rows_k{k}_{i}"] for i in range(rounds + 1)},
                        **{f"labels{i}": tz[f"labels_k{k}_{i}"] for i in range(rounds + 1)}}
                e168.pseudo = fpk = FrozenPseudo(sets, REAL_PSEUDO)
                ck = [a[0].sum(-1).astype(np.float32) for a in tr] + [shift_bins(xt, k).sum(-1).astype(np.float32)]
                Lk = e168.selftrain_L(e168.Day(ck, [0, 1, 2, 3], 4, kernel), tz[f"L_ship_k{k}"], L_base, U2,
                                      rho, kap, rounds, alpha)
                Pk, pk = e168.mbr(Lk, U2)
                rk, lk = e168.pseudo(Pk, pk, r182)
                cfg = FrozenCfg(dict(P=z["P"], A=z["A"], q=tz[f"q_k{k}"]))
                Ls.append(Lk + a182 * add_evidence(L_base, e182.LdaDay(cfg, kernel).z_st(rk, lk, k182), None))
                e168.pseudo = REAL_PSEUDO
                same += fpk.same
            _, p192 = e168.mbr(np.mean(Ls, 0).astype(np.float32), U2)
            rep["exp192_changed_vs_exp182"] = int((p192 != p).sum())
            rep["exp192_pseudo_sets_same_as_mac"] = f"{sum(same)}/{len(same)}"
            rep["exp192_decode_same_as_mac"] = int((p192 == tz["p192"]).sum())
            p = p192
    report["mice"][mouse] = rep
    log(f"{mouse}: {rep}")
    for sid, a, b in zip(ids, p, p121):
        pred[sid], base_idx[sid] = int(a), int(b)
assert len(pred) == 2 * G

# %% [markdown]
# ## 5. Package and verify
# Copy the EXP121 PNG package, replace the Task-2 rasters whose glyph changed, convert with the official
# `convert_to_kaggle.py` adapter, check every row (30,200 unique ids, binary 64x64 rasters, Task 2 equal to the decode),
# then compare the pixel sha256 with the logged package and write `submission.csv`.

# %%


def png(img):
    b = io.BytesIO()
    Image.fromarray(img).save(b, "PNG")
    return b.getvalue()


def raster(b):
    with Image.open(io.BytesIO(b)) as im:
        assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64)
        return np.asarray(im).copy()


work = Path("/tmp/siclink_pkg")
shutil.rmtree(work, ignore_errors=True)  # the adapter refuses to overwrite an old CSV zip
work.mkdir(parents=True)
n_rep = 0
with zipfile.ZipFile(BUNDLE / "base/exp121_png.zip.bin") as old, \
        zipfile.ZipFile(work / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zz:
    for name in old.namelist():
        sid = Path(name).stem
        b = old.read(name)
        if sid in pred:
            assert np.array_equal(raster(b), pics[base_idx[sid]]), f"base raster != EXP121 T2 id for {sid}"
            if pred[sid] != base_idx[sid]:
                b = png(pics[pred[sid]])
                n_rep += 1
        zz.writestr(name, b)
assert convert(work / "submission.zip", work / "kaggle_submission.zip") == 30200
with zipfile.ZipFile(work / "kaggle_submission.zip") as z:
    csv_bytes = z.read("submission.csv")
rows = list(csv.DictReader(io.TextIOWrapper(io.BytesIO(csv_bytes))))
assert len(rows) == 30200 and len({r["sample_id"] for r in rows}) == 30200
h = hashlib.sha256()   # pixel digest: the adapter re-encodes PNGs with the local Pillow/zlib, so compare pixels
for r in rows:
    a = raster(base64.b64decode(r["prediction"], validate=True))
    assert np.all((a == 0) | (a == 255))
    if r["sample_id"] in pred:
        assert np.array_equal(a, pics[pred[r["sample_id"]]])
    h.update(r["sample_id"].encode() + b"\0" + a.tobytes())

got = h.hexdigest()
want = MAN["stacks"][STACK]["expected_pixel_sha256"]
report.update(t2_rasters_replaced_vs_exp121=n_rep, pixel_sha256=got, expected_pixel_sha256=want,
              matches_package=got == want, csv_sha256=hashlib.sha256(csv_bytes).hexdigest(),
              mac_csv_sha256=MAN["stacks"][STACK]["mac_csv_sha256"], runtime_s=round(time.time() - T0, 1))
log(json.dumps(report, indent=1))
out = Path(OUT_DIR)
out.mkdir(parents=True, exist_ok=True)
(out / "stack_report.json").write_text(json.dumps(report, indent=1))
if STRICT:
    assert got == want, f"{STACK} rasters differ from the Mac package (pixel sha {got[:12]} vs {want[:12]}); no submission.csv"
(out / "submission.csv").write_bytes(csv_bytes)
log(f"wrote {out / 'submission.csv'} ({len(csv_bytes) / 1e6:.1f} MB, {STACK}, matches package: {got == want})")

# %% [markdown]
# ## 6. Credits, licenses and compliance
#
# **Original notebook.** [SiClink | Identify, don't generate | LB 35.717](https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717)
# by [mufasasimon](https://www.kaggle.com/mufasasimon) (public, Apache 2.0 as Kaggle notebooks are by default). We use:
# * the identification framing and the 340 embedded Task-1 candidate glyphs (`siclink/exp28_krr_assign/data/CAND_BITS.b64`);
# * kernel ridge regression over glyph features with an RBF kernel, Poisson likelihood with held-out reliability
#   weights, and cross-day gain correction (`siclink/exp28_krr_assign/features.py`, used by EXP168's day model);
# * the one-to-one assignment and decoding ideas behind our earlier stacks.
#
# **Assets inherited through that notebook**, as documented there:
# * Task-1 candidate bitmaps rendered from Noto Sans CJK SC Regular (SIL Open Font License 1.1);
# * the character list from table-of-general-standard-chinese-characters (MIT License).
#
# **Competition materials.** Data loader format, OCF metric and the `convert_to_kaggle.py` submission adapter come from
# the official participant package. Competition data is used under the competition rules (non-commercial / academic).
#
# **Our work.** EXP100-EXP121 native stacks, EXP122 metric nets and LDA fusion, EXP168 and EXP182 self-training,
# EXP192 test-time window averaging.
#
# **Compliance.** No internet; no external data or models beyond those listed above, all publicly available. The
# private dataset holds our own code and model outputs and is shared only within the team.

