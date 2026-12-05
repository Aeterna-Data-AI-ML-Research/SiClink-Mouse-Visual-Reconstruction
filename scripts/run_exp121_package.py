#!/usr/bin/env python3
"""EXP121 Stage-3 conditional package → submissions/exp121_candidate/kaggle_submission.zip  (LOCAL ONLY, NEVER UPLOADED).

Task 2 rows come from the EXP122 refit; Task 1 / Task 3 rows are copied verbatim (byte-identical CSV rows) from
submissions/exp100_safe_floor. Runs the 14-check verifier, the full 30,200-PNG diff, Gate-15 anchor proximity
(exact OCF of new vs shipped Task-2 predictions) and Gate-16 distribution checks. Crashes loudly on any failure."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
sys.path.insert(0, "/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir("/Volumes/pics/kaggle/SiClink/Untitled")

import numpy as np
from PIL import Image

from siclink.exp121_core.common import MASTER, MICE, ROOT, RUNS, clean, exact_png, log
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
VARIANT = os.environ.get("VARIANT", "")
GATE = json.loads((RUNS / f"exp122_t2_crossday/STAGE3_T2{VARIANT}.json").read_text())
REFIT = json.loads((RUNS / "exp122_t2_crossday/REPORT_refit.json").read_text())
assert REFIT["variant"] == VARIANT and REFIT["lock"] == GATE["refit_lock"], "refit was produced under a different gate/lock"
assert GATE["package_allowed"] is True, f"multi-fold gate did NOT clear — packaging forbidden: {GATE['gate']}"
PARENT = ROOT / "submissions/exp100_safe_floor"
DEST = ROOT / "submissions/exp121_candidate"
PARENT_SHA = "47bb9e10b94862c266969282b972cf879f3231372a9940d89b2f04b9f7724f73"
VROOT = ROOT / ".cache_tmp/exp100_safe/verifier_root"
sys.path.insert(0, str(ROOT / "sources/kaggle_submission_adapter"))
from convert_to_kaggle import convert  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def blob(img):
    b = io.BytesIO()
    Image.fromarray(img).save(b, "PNG")
    return b.getvalue()


def image(b):
    with Image.open(io.BytesIO(b)) as im:
        assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64)
        a = np.asarray(im).copy()
    assert np.all((a == 0) | (a == 255))
    return a


def rows(z):
    with zipfile.ZipFile(z) as f:
        return list(csv.DictReader(io.TextIOWrapper(f.open("submission.csv"))))


def main():
    assert sha(PARENT / "kaggle_submission.zip") == PARENT_SHA
    parent_sha_before = {p.name: sha(p) for p in sorted(PARENT.iterdir()) if p.is_file()}
    DEST.mkdir(parents=True, exist_ok=True)
    pix = ((np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"] >= 128) * 255).astype("B")
    new, old_idx, new_idx, mouse_of = {}, {}, {}, {}
    for mi, m in enumerate(MICE):
        z = np.load(ROOT / f".cache_tmp/exp122_refit/t2_{m}.npz")
        assert len(np.unique(z["ids"])) == 2748
        for sid, i, j in zip(z["ids"].astype(str), z["idx"], z["idx_shipped"]):
            assert sid not in new_idx and sid.startswith("test_task2_pic")
            new_idx[sid], old_idx[sid], mouse_of[sid] = int(i), int(j), m
    assert len(new_idx) == 5496
    # ── PNG zip: copy parent entries; replace ONLY the Task-2 rasters whose decoded glyph changed ──
    part = DEST / "submission.zip.partial"
    n_rep = 0
    with zipfile.ZipFile(PARENT / "submission.zip") as old, zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as zz:
        for name in old.namelist():
            sid = Path(name).stem
            b = old.read(name)
            if sid in new_idx:
                assert np.array_equal(image(b), pix[old_idx[sid]]), f"parent raster != shipped refit id for {sid}"
                if new_idx[sid] != old_idx[sid]:
                    b = blob(pix[new_idx[sid]])
                    n_rep += 1
            zz.writestr(name, b)
    os.replace(part, DEST / "submission.zip")
    pending = DEST / "kaggle_submission.partial.zip"
    if pending.exists():
        pending.unlink()
    assert convert(DEST / "submission.zip", pending) == 30200
    original, adapted = rows(PARENT / "kaggle_submission.zip"), rows(pending)
    key = lambda v: hashlib.sha256(image(base64.b64decode(v, validate=True)).tobytes()).digest()
    canonical = {}
    for r in original:
        canonical.setdefault(key(r["prediction"]), r["prediction"])
    with zipfile.ZipFile(DEST / "manifest.partial.zip", "w", zipfile.ZIP_DEFLATED) as z:
        with z.open("submission.csv", "w") as stream, io.TextIOWrapper(stream, newline="") as h:
            w = csv.DictWriter(h, fieldnames=["sample_id", "prediction"])
            w.writeheader()
            for o, n in zip(original, adapted):
                sid = o["sample_id"]
                assert sid == n["sample_id"]
                if sid not in new_idx or new_idx[sid] == old_idx[sid]:
                    w.writerow(o)  # verbatim shipped row
                else:
                    n["prediction"] = canonical.get(key(n["prediction"]), n["prediction"])
                    w.writerow(n)
    os.replace(DEST / "manifest.partial.zip", DEST / "kaggle_submission.zip")
    pending.unlink()
    log(f"package written: {n_rep} Task-2 rasters replaced")
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
    g = GATE["gate"]
    (DEST / "README.md").write_text(
        "# EXP121 candidate (LOCAL REVIEW ONLY — NOT UPLOADED)\n\n"
        "`ALLOW_KAGGLE_SUBMIT = False`. Parent: `submissions/exp100_safe_floor` (LB 47.66162).\n\n"
        "- Task 1 / Task 3: CSV rows byte-identical to the parent.\n"
        f"- Task 2: T2_1 locked logits + EXP122{VARIANT} cross-day residual-boosted metric encoder (γ1={GATE['refit_lock']['gamma']}, "
        f"γ2(LDA)={GATE['refit_lock'].get('gamma2', 0.0)}, τ={GATE['refit_lock']['tau']}, epochs={GATE['refit_lock']['epoch']}), "
        "refit on sessions 1–4, target = unlabeled session 5.\n"
        f"- 4-fold leave-one-day-out exact-PNG CV: {g['shipped_CV']:.3f} → {g['new_verified_CV']:.3f} (Δ {g['delta_CV']:+.3f}, "
        f"glyph-grouped z {g['z_grouped_pooled']:.2f}, {g['folds_positive']}/4 folds positive).\n\n"
        f"git_sha (HEAD at build time; the sprint code is uncommitted working-tree code): {git_sha}\n\n"
        "## Reproduce\n\n`scripts/run_exp122_t2_crossday.py` (FOLD=0..3) → `scripts/run_exp122_stage3_gate.py` → "
        "`scripts/run_exp122_refit.py` → `scripts/run_exp121_package.py`"
        + (" (with `scripts/run_exp122b_lda_fusion.py` FOLD=0..3 and `VARIANT=B`).\n" if VARIANT == "B" else ".\n"))
    # ── 14-check verifier (byte-identical copy of scripts/verify_kaggle_package.py under a scoped root) ──
    verifier = VROOT / "scripts/verify_kaggle_package.py"
    assert sha(verifier) == sha(ROOT / "scripts/verify_kaggle_package.py")
    venv = dict(os.environ, PYTHONPATH=f"{ROOT / '.cache_tmp/exp100_safe/official'}:{ROOT}")  # same env as the shipped exp100 package run
    vp = subprocess.run([sys.executable, "-B", str(verifier), "--dir", str(DEST)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=venv)
    (RUNS / "exp121_master/verifier.log").write_text(vp.stdout)
    vr = json.loads((DEST / "verification_report.json").read_text())
    assert vp.returncode == 0 and vr["pass_count"] == 14 and vr["fail_count"] == 0, vp.stdout[-3000:]
    # ── decode all 30,200 PNGs and diff against the safe floor ──
    after = rows(DEST / "kaggle_submission.zip")
    assert len(after) == len(original) == 30200 and [r["sample_id"] for r in after] == [r["sample_id"] for r in original]
    diff = {f"task{t}": dict(rows=0, changed=0, csv_row_identical=0) for t in (1, 2, 3)}
    n_black = n_white = 0
    for a, b in zip(original, after):
        sid = a["sample_id"]
        t = f"task{sid[9]}"
        ia, ib = image(base64.b64decode(a["prediction"], validate=True)), image(base64.b64decode(b["prediction"], validate=True))
        n_black += int(ib.max() == 0)
        n_white += int(ib.min() == 255)
        diff[t]["rows"] += 1
        diff[t]["csv_row_identical"] += int(a == b)
        ch = not np.array_equal(ia, ib)
        diff[t]["changed"] += int(ch)
        if t != "task2":
            assert a == b, f"untouched task row differs: {sid}"
        else:
            assert np.array_equal(ib, pix[new_idx[sid]]) and ch == (new_idx[sid] != old_idx[sid])
    assert diff["task1"] == dict(rows=2720, changed=0, csv_row_identical=2720)
    assert diff["task3"] == dict(rows=21984, changed=0, csv_row_identical=21984)
    assert diff["task2"]["rows"] == 5496 and n_black == 0 and n_white == 0
    # ── Gate-15: anchor proximity (REAL exact PNG OCF of new prediction vs shipped prediction, Task-2 rows) ──
    memo = ExactPairOCFMemo(MASTER / "memo_package_t2.npz")
    g15, g16 = {}, {}
    for m in MICE:
        sids = [s for s in new_idx if mouse_of[s] == m]
        a = np.array([new_idx[s] for s in sids])
        b = np.array([old_idx[s] for s in sids])
        sc = exact_png(a, b, pix, memo)
        assert np.allclose(sc[a == b], 100.0)
        g15[m] = dict(mean_exact_OCF_new_vs_shipped=float(sc.mean()), flip_pct=float((a != b).mean() * 100),
                      mean_OCF_on_flipped=float(sc[a != b].mean()) if (a != b).any() else None)
        g16[m] = dict(unique_new=int(len(np.unique(a))), unique_shipped=int(len(np.unique(b))),
                      max_freq_new=int(np.bincount(a).max()), max_freq_shipped=int(np.bincount(b).max()))
    g15_mean = float(np.mean([g15[m]["mean_exact_OCF_new_vs_shipped"] for m in MICE]))
    g16_pass = bool(all(g16[m]["unique_new"] >= 0.9 * g16[m]["unique_shipped"] and
                        g16[m]["max_freq_new"] <= max(2 * g16[m]["max_freq_shipped"], 12) for m in MICE))
    assert g15_mean >= 65.0, f"Gate-15 anchor proximity FAILED: {g15}"
    assert g16_pass, f"Gate-16 distribution FAILED: {g16}"
    # ── banned-import grep over all new sprint code + parent archive untouched ──
    new_code = [*sorted((ROOT / "siclink/exp121_core").glob("*.py")), *sorted((ROOT / "scripts").glob("run_exp121_*.py")),
                *sorted((ROOT / "scripts").glob("run_exp122*.py")), *sorted((ROOT / "scripts").glob("run_exp123_*.py"))]
    new_code = [p for p in new_code if not p.name.startswith("._")]  # skip macOS AppleDouble sidecars
    banned = ("exp99_gm", "exp100_sttwin5", "STTwinV5", "poisson_ll")
    me = Path(__file__).resolve()
    hits = {str(p.relative_to(ROOT)): [w for w in banned if w in p.read_text()] for p in new_code if p.resolve() != me}
    hits = {k: v for k, v in hits.items() if v}
    assert not hits, f"banned identifiers found in new code: {hits}"
    assert {p.name: sha(p) for p in sorted(PARENT.iterdir()) if p.is_file()} == parent_sha_before, "parent archive was modified!"
    rep = dict(ALLOW_KAGGLE_SUBMIT=False, uploaded=False, path=str((DEST / "kaggle_submission.zip").relative_to(ROOT)),
               sha256=sha(DEST / "kaggle_submission.zip"), zip_MB=(DEST / "kaggle_submission.zip").stat().st_size / 1e6,
               parent="submissions/exp100_safe_floor/kaggle_submission.zip", parent_sha256=PARENT_SHA,
               verifier=dict(pass_count=vr["pass_count"], fail_count=vr["fail_count"]), diff_vs_safe_floor=diff,
               all_black=n_black, all_white=n_white, gate15=dict(per_mouse=g15, mean=g15_mean, threshold=65.0, passed=True),
               gate16=dict(per_mouse=g16, passed=g16_pass, rule="unique_new >= 0.9*unique_shipped and max_freq_new <= max(2*max_freq_shipped, 12)"),
               banned_grep=dict(files=len(new_code) - 1, hits=0, words=banned), refit_lock=GATE["refit_lock"], variant=VARIANT, gate_file=f"runs/exp122_t2_crossday/STAGE3_T2{VARIANT}.json", decision="HOLD — awaiting user approval; NOT uploaded")
    (RUNS / "exp121_master/PACKAGE_VERIFY.json").write_text(json.dumps(clean(rep), indent=1))
    print(json.dumps(clean(rep), indent=1))


if __name__ == "__main__":
    main()
