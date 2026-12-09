"""EXP182 test refit + package: T2 LDA-template self-training on session5, on top of the live EXP168 package.

Per mouse:
  1. Replay the live EXP121 T2 fused logits from cached nets (run_exp168_package.live_fused) and assert parity with
     the cached refit ids; then apply the EXP168 setting (st_rho0.4_kap4.0_r2_a0.25) and assert the decode equals the
     live EXP168 package rasters (submissions/exp168_t2_selftrain) on all 2,748 rows.
  2. Self-train the 10U LDA templates on session5 (sources = sessions 1-4) with the CV-confirmed fixed setting
     (env SETTING, default st_rho0.6_kap1.0_a0.5) and decode. Tag: TRANSDUCTIVE.
  3. Copy the EXP168 package, replace only Task-2 rasters whose glyph changed, convert with the official adapter and
     verify the CSV. NEVER uploads anything.

Usage (siclink-bci venv): python scripts/run_exp182_package.py
"""
import csv
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
LIVE_SETTING = "st_rho0.4_kap4.0_r2_a0.25"
os.environ["SETTING"] = LIVE_SETTING                       # consumed by run_exp168_package at import
SETTING = os.environ.get("SETTING182", "st_rho0.6_kap1.0_a0.5")

import base64  # noqa: E402

import numpy as np  # noqa: E402

import scripts.run_exp168_package as pkg  # noqa: E402
import scripts.run_exp182_t2_lda_self_train as e182  # noqa: E402
from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402

e168 = pkg.e168
G = pkg.G
assert e168.G == G == 2748
PARENT = ROOT / "submissions/exp168_t2_selftrain"
DEST = ROOT / "submissions/exp182_t2_lda_selftrain"

_captured = {}


class _CapCfg(pkg.r.Cfg):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _captured["ct"] = self


pkg.r.Cfg = _CapCfg   # live_fused builds the target-day Cfg through pkg.r.Cfg; keep a handle on it


def main():
    arm, rho, kap, a = SETTING.split("_")
    assert arm == "st"
    rho, kap, a = float(rho[3:]), float(kap[3:]), float(a[1:])
    lock = pkg.r.GATE["refit_lock"]
    tau = float(lock["tau"])
    e168.TAU = tau
    pics = ((np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"] >= 128) * 255).astype("B")
    U2 = np.asarray(np.load(pkg.RUNS / "exp40_expected_utility/utility_ffull.npy"), np.float32)
    H = pkg.r.tens(np.load(pkg.r.CACHE / "kernel_full.npz")["H"])
    cand = np.unpackbits(np.frombuffer(pkg.zlib.decompress(base64.b64decode(
        Path("siclink/exp28_krr_assign/data/CAND_BITS.b64").read_text())), dtype="B")).reshape(340, 64, 64) * 255
    kernel, _ = pkg.prepare_stimuli(pics, cand)
    ink = pics.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = pkg.r.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))

    with zipfile.ZipFile(PARENT / "submission.zip") as z:
        parent_png = {Path(n).stem: z.read(n) for n in z.namelist()}

    rep = dict(experiment="EXP182_PACKAGE", tag="TRANSDUCTIVE", setting=SETTING, live_setting=LIVE_SETTING, tau=tau,
               ALLOW_KAGGLE_SUBMIT=False, uploaded=False, mice={})
    new_idx, old_idx = {}, {}
    for mouse in pkg.MICE:
        tr = [pkg.load_train(mouse, s) for s in pkg.SESSIONS]
        xt, bt, ids = pkg.r.load_task2(mouse)
        live = np.load(pkg.r.CACHE / f"t2_{mouse}.npz")
        _captured.clear()
        L_ship, L_base = pkg.live_fused(mouse, tr, xt, bt, ids, U2, H, ink, lock)
        ct = _captured["ct"]
        assert int(((posterior(L_ship, tau) @ U2.T).argmax(1) != live["idx"]).sum()) == 0, f"EXP121 replay {mouse}"
        counts = [x[0].sum(-1).astype(np.float32) for x in tr] + [xt.sum(-1).astype(np.float32)]
        L_live = e168.selftrain_L(e168.Day(counts, [0, 1, 2, 3], 4, kernel), L_ship, L_base, U2,
                                  *e168.parse_key(LIVE_SETTING)[1:])
        P0, p_live = e168.mbr(L_live, U2)
        bad = sum(not np.array_equal(pkg.image(parent_png[sid]), pics[i]) for sid, i in zip(ids, p_live))
        assert bad == 0, f"EXP168 live package parity failed for {mouse}: {bad} rows"
        pkg.log(f"{mouse}: EXP168 live T2 parity 2748/2748")
        lday = e182.LdaDay(ct, kernel)
        np.testing.assert_allclose(lday.z_ship, ct.lz().cpu().double().numpy(), atol=5e-3)
        rows, labels = e168.pseudo(P0, p_live, rho)
        L = L_live + a * add_evidence(L_base, lday.z_st(rows, labels, kap), None)
        _, p_new = e168.mbr(L, U2)
        rep["mice"][mouse] = dict(changed=int((p_new != p_live).sum()), pseudo_rows=int(len(rows)),
                                  unique_new=int(len(np.unique(p_new))), unique_live=int(len(np.unique(p_live))),
                                  fast_utility_new_vs_live=float(U2[p_new, p_live].mean()))
        pkg.log(f"{mouse}: {rep['mice'][mouse]}")
        for sid, x, y in zip(ids, p_new, p_live):
            new_idx[sid], old_idx[sid] = int(x), int(y)
    assert len(new_idx) == 5496

    DEST.mkdir(parents=True, exist_ok=True)
    n_rep = 0
    part = DEST / "submission.zip.partial"
    with zipfile.ZipFile(PARENT / "submission.zip") as old, zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as zz:
        for name in old.namelist():
            sid = Path(name).stem
            b = old.read(name)
            if sid in new_idx and new_idx[sid] != old_idx[sid]:
                b = pkg.blob(pics[new_idx[sid]])
                n_rep += 1
            zz.writestr(name, b)
    os.replace(part, DEST / "submission.zip")
    out = DEST / "kaggle_submission.zip"
    assert pkg.convert(DEST / "submission.zip", out) == 30200
    with zipfile.ZipFile(out) as f:
        rows_csv = list(csv.DictReader(io.TextIOWrapper(f.open("submission.csv"))))
    assert len(rows_csv) == 30200 and len({x["sample_id"] for x in rows_csv}) == 30200
    n_other_diff = 0
    for x in rows_csv:
        img = pkg.image(base64.b64decode(x["prediction"], validate=True))
        sid = x["sample_id"]
        if sid in new_idx:
            assert np.array_equal(img, pics[new_idx[sid]])
        else:
            n_other_diff += not np.array_equal(img, pkg.image(parent_png[sid]))
    assert n_other_diff == 0, f"{n_other_diff} T1/T3 rows differ from EXP168"
    rep.update(t2_rasters_replaced=n_rep, t1_t3_identical_to_exp168=True,
               sha256=hashlib.sha256(out.read_bytes()).hexdigest(), decision="HOLD for the submission log; NOT uploaded")
    (DEST / "REPORT.json").write_text(json.dumps(pkg.clean(rep), indent=1))
    pkg.log(f"package written: {n_rep} Task-2 rasters replaced; sha256 {rep['sha256']}")


if __name__ == "__main__":
    main()
