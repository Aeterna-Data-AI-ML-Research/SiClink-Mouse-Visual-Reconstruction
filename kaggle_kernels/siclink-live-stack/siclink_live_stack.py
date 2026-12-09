# %% [markdown]
# # SiClink live stack: EXP121 -> EXP168 -> EXP182 (T2 self-training)
#
# Rebuilds the team's live submission on Kaggle CPU and writes `/kaggle/working/submission.csv`
# (`sample_id`, `prediction` = base64 64x64 mode-L PNG, 30,200 rows) for a notebook-output submit.
#
# * **T1 / T3**: frozen rasters from the EXP121 package (identical in EXP121, EXP168 and EXP182).
# * **T2**: decoded here from frozen neural logits (EXP121 metric nets, replayed on the team Mac by
#   `scripts/export_kaggle_live_stack.py`), then EXP168 Poisson self-training on session5 and, for
#   `STACK="exp182"`, EXP182 LDA-template self-training. Raw spikes come from the competition data.
# * The self-training picks pseudo-labels by a confidence cutoff, which is chaotic across CPUs (one float32 ulp
#   swaps a row at the cutoff and flips a mice1 decode). The notebook recomputes every pseudo set, reports how many
#   match, and uses the Mac's sets (`frozen/pseudo_{mouse}.npz`) so the solves and decodes it runs give the logged package.
# * Every decoded raster is checked against the package built on the Mac (pixel sha256 in `MANIFEST.json`; CSV bytes
#   differ only because the adapter re-encodes PNGs with Kaggle's Pillow/zlib). With `STRICT=True` a mismatch stops
#   the run, so a submitted output is always pixel-identical to the logged package.
#
# Inputs: this competition + private dataset `siclink-live-stack` (code closure, frozen logits, base package).

# %%
import os

STACK = os.environ.get("SICLINK_STACK", "exp182")      # exp121 | exp168 | exp182
STRICT = os.environ.get("SICLINK_STRICT", "1") == "1"  # stop if any raster differs from the Mac package
OUT_DIR = os.environ.get("SICLINK_OUT", "/kaggle/working")
INPUT_ROOTS = os.environ.get("SICLINK_INPUT", "/kaggle/input").split(":")
REPO = os.environ.get("SICLINK_REPO", "/tmp/siclink_repo")
DIAG = os.environ.get("SICLINK_DIAG", "0") == "1"   # dump mice1 intermediates for a cross-platform parity check
assert STACK in ("exp121", "exp168", "exp182")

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
    assert tar is not None, "dataset siclink-live-stack not attached"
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
# Lay out the repo code closure under `REPO`, point the team's absolute paths at it, and link the competition data
# as `data/official_dataset`.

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


class FrozenCfg:
    """The three tensors of the EXP121 target-day Cfg that EXP182's LdaDay reads (P, A, Q.mean(1))."""

    def __init__(self, z):
        self.P, self.A, self.Q = z["P"], z["A"], z["q"][:, None, :]


# %% [markdown]
# ## T2 decode per mouse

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
        if STACK == "exp182":
            lday = e182.LdaDay(FrozenCfg(z), kernel)
            rows, labels = e168.pseudo(P0, p168, r182)
            L = L168 + a182 * add_evidence(L_base, lday.z_st(rows, labels, k182), None)
            _, p182 = e168.mbr(L, U2)
            rep["exp182_changed_vs_exp168"] = int((p182 != p168).sum())
            p = p182
        e168.pseudo = REAL_PSEUDO
        rep["pseudo_sets_same_as_mac"] = f"{sum(fp.same)}/{len(fp.same)}"
        rep["decode_same_as_mac"] = int((p == fz["p182" if STACK == "exp182" else "p168"]).sum())
    report["mice"][mouse] = rep
    log(f"{mouse}: {rep}")
    for sid, a, b in zip(ids, p, p121):
        pred[sid], base_idx[sid] = int(a), int(b)
assert len(pred) == 2 * G

# %% [markdown]
# ## Package: base PNG zip with T2 rasters replaced -> official adapter -> `submission.csv`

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
work.mkdir(parents=True, exist_ok=True)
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
