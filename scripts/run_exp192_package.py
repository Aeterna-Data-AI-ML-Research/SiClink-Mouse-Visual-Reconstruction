"""EXP192 test package: EXP182 + 5-shift target-day window TTA on Task 2 (session5), on top of the EXP182 package.

Per mouse:
  1. Replay the live EXP121 T2 fused logits (run_exp168_package.live_fused) and assert the EXP121 refit ids;
     EXP168 setting -> assert the decode equals the EXP168 package rasters (2,748/2,748).
  2. EXP182 (st_rho0.6_kap1.0_a0.5) -> assert the decode equals the EXP182 package rasters (2,748/2,748).
  3. EXP192 TTA: for shifts k in -2..2 of the session5 raster (zero fill; same transform as
     scripts/run_exp192_t2_window_tta.py), rebuild the views that CV rebuilt (X10 -> Cfg -> metric ZO +
     LDA lz; Poisson counts; LDA self-training q) while L_base (Matcher/locked) and the session5 unit
     weights stay from the unshifted raster (frozen in CV too). EXP182 logits are averaged over the 5
     variants, then the shipped MBR decode. Asserts: k=0 variant == step 2 logits/decode.
  4. Copy the EXP182 package, replace only Task-2 rasters whose glyph changed, convert with the official
     adapter, verify all 30,200 rows (T1/T3 byte-identical to EXP182). NEVER uploads anything.
Tag: TRANSDUCTIVE. Usage (siclink-bci venv): python scripts/run_exp192_package.py
"""
import base64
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
os.environ.setdefault("FOLD", "0")                         # exp192 module import only (transform())

import numpy as np  # noqa: E402
import torch  # noqa: E402

import scripts.run_exp168_package as pkg  # noqa: E402
import scripts.run_exp182_t2_lda_self_train as e182  # noqa: E402
from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp192_t2_window_tta import transform  # noqa: E402
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead  # noqa: E402

e168 = pkg.e168
r = pkg.r
G = pkg.G
assert e168.G == G == 2748
RHO, KAP, ALPHA = 0.6, 1.0, 0.5
SHIFTS = (-2, -1, 0, 1, 2)
PARENT = ROOT / "submissions/exp182_t2_lda_selftrain"
GRAND = ROOT / "submissions/exp168_t2_selftrain"
DEST = ROOT / "submissions/exp192_t2_window_tta"


def fused_variant(mouse, tr, xt0, xt, bt, ids, H, ink, lock):
    """live_fused with the session5 raster replaced by `xt` for the X10/Cfg/metric/LDA views only."""
    raws0 = [a[0].astype(np.float32) for a in tr] + [xt0.astype(np.float32)]
    uw = [unit_w_dead(split_half_reliability(x), 0.25) for x in raws0]       # frozen (unshifted)
    xs = [r.neural_features(v, uw[4]) for v in raws0[:4]]
    net0 = r.Matcher([v.shape[-1] for v in xs])
    net0.load_state_dict(torch.load(r.SAFE / f"t2_{mouse}_matcher.pt", map_location="cpu", weights_only=True))
    net0.eval()
    emb = lambda v: r.embed(net0, v, v.mean((0, 1)), np.maximum(v.std((0, 1)), 0.12))  # noqa: E731
    gal = np.mean([emb(v) for v in xs], 0)
    gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-7)
    LB = add_evidence(np.load(r.SAFE / f"t2_{mouse}_locked.npy"), emb(r.neural_features(raws0[4], uw[4])) @ gal.T,
                      0.15).astype("f")                                     # frozen L_base (unshifted)
    raws = raws0[:4] + [xt.astype(np.float32)]
    X = r.x10_generic(raws, [a[1].astype(np.float32) for a in tr] + [bt.astype(np.float32)], 4)
    X = [x.reshape(G, 4, -1) for x in X]
    sd = [x.std((0, 1)) for x in X]
    refsd = np.mean(sd[:4], 0)
    X = [r.tens((x / np.maximum(s, 1e-6) * refsd).astype(np.float32)) for x, s in zip(X, sd)]
    Uu = X[0].shape[-1] // 10
    ct = r.Cfg(X, uw[4], 4, [0, 1, 2, 3], [0, 1, 2, 3], H)
    S = []
    for seed in r.SEEDS:
        net = pkg.Metric(Uu, p_unit=r.HP["p_unit"], gain_sd=r.HP["gain_sd"], width=r.HP["width"],
                         p_res=r.HP["p_res"]).to(pkg.DEV)
        net.load_state_dict(torch.load(r.CACHE / f"net_{mouse}_s{seed}.pt", map_location="cpu", weights_only=False)["state"])
        net.eval()
        S.append(r.r122.resid(net, ct, ink))
    Z = r.zrow(torch.stack(S).mean(0)).cpu().numpy()
    fused = add_evidence(LB, Z, float(lock["gamma"]))
    g2 = float(lock.get("gamma2", 0.0))
    if g2:
        fused = fused + g2 * add_evidence(LB, ct.lz().cpu().numpy(), None)
    return fused.astype(np.float32), LB, ct



def main():
    lock = r.GATE["refit_lock"]
    tau = float(lock["tau"])
    e168.TAU = tau
    pics = ((np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"] >= 128) * 255).astype("B")
    U2 = np.asarray(np.load(pkg.RUNS / "exp40_expected_utility/utility_ffull.npy"), np.float32)
    H = r.tens(np.load(r.CACHE / "kernel_full.npz")["H"])
    cand = np.unpackbits(np.frombuffer(pkg.zlib.decompress(base64.b64decode(
        Path("siclink/exp28_krr_assign/data/CAND_BITS.b64").read_text())), dtype="B")).reshape(340, 64, 64) * 255
    kernel, _ = pkg.prepare_stimuli(pics, cand)
    ink = pics.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = r.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))

    with zipfile.ZipFile(PARENT / "submission.zip") as z:
        parent_png = {Path(n).stem: z.read(n) for n in z.namelist()}
    with zipfile.ZipFile(GRAND / "submission.zip") as z:
        grand_png = {Path(n).stem: z.read(n) for n in z.namelist()}

    rep = dict(experiment="EXP192_PACKAGE", tag="TRANSDUCTIVE", base="EXP182 st_rho0.6_kap1.0_a0.5",
               tta=dict(kind="shift", shifts=SHIFTS), tau=tau, ALLOW_KAGGLE_SUBMIT=False, uploaded=False, mice={})
    new_idx, old_idx = {}, {}
    for mouse in pkg.MICE:
        tr = [pkg.load_train(mouse, s) for s in pkg.SESSIONS]
        xt, bt, ids = r.load_task2(mouse)
        live = np.load(r.CACHE / f"t2_{mouse}.npz")
        L_ship0, L_base = pkg.live_fused(mouse, tr, xt, bt, ids, U2, H, ink, lock)
        assert int(((posterior(L_ship0, tau) @ U2.T).argmax(1) != live["idx"]).sum()) == 0, f"EXP121 replay {mouse}"
        Ls, p182 = {}, None
        for k in SHIFTS:
            xk = transform(xt, "shift", k)
            L_ship, Lb, ct = fused_variant(mouse, tr, xt, xk, bt, ids, H, ink, lock)
            if k == 0:
                np.testing.assert_allclose(L_ship, L_ship0, atol=1e-4)
                np.testing.assert_array_equal(Lb, L_base)
            counts = [x[0].sum(-1).astype(np.float32) for x in tr] + [xk.sum(-1).astype(np.float32)]
            L_live = e168.selftrain_L(e168.Day(counts, [0, 1, 2, 3], 4, kernel), L_ship, L_base, U2,
                                      *e168.parse_key(LIVE_SETTING)[1:])
            P0, p_live = e168.mbr(L_live, U2)
            if k == 0:
                bad = sum(not np.array_equal(pkg.image(grand_png[sid]), pics[i]) for sid, i in zip(ids, p_live))
                assert bad == 0, f"EXP168 package parity failed for {mouse}: {bad} rows"
            lday = e182.LdaDay(ct, kernel)
            rows, labels = e168.pseudo(P0, p_live, RHO)
            Ls[k] = L_live + ALPHA * add_evidence(L_base, lday.z_st(rows, labels, KAP), None)
            if k == 0:
                _, p182 = e168.mbr(Ls[0], U2)
                bad = sum(not np.array_equal(pkg.image(parent_png[sid]), pics[i]) for sid, i in zip(ids, p182))
                assert bad == 0, f"EXP182 package parity failed for {mouse}: {bad} rows"
                pkg.log(f"{mouse}: EXP168 + EXP182 package parity 2748/2748")
        single = {f"{k:+d}": int((e168.mbr(Ls[k], U2)[1] != p182).sum()) for k in SHIFTS}   # after k=0 is known
        pkg.log(f"{mouse}: single-variant rows changed vs EXP182 {single}")
        _, p_new = e168.mbr(np.mean([Ls[k] for k in SHIFTS], 0).astype(np.float32), U2)
        rep["mice"][mouse] = dict(changed_vs_exp182=int((p_new != p182).sum()), single_variant_changed=single,
                                  unique_new=int(len(np.unique(p_new))), unique_182=int(len(np.unique(p182))),
                                  fast_utility_new_vs_182=float(U2[p_new, p182].mean()))
        pkg.log(f"{mouse}: {rep['mice'][mouse]}")
        for sid, x, y in zip(ids, p_new, p182):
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
    assert n_other_diff == 0, f"{n_other_diff} T1/T3 rows differ from EXP182"
    rep.update(t2_rasters_replaced=n_rep, t1_t3_identical_to_exp182=True,
               sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
               png_zip_sha256=hashlib.sha256((DEST / "submission.zip").read_bytes()).hexdigest(),
               decision="HOLD for the submission log; NOT uploaded")
    (DEST / "REPORT.json").write_text(json.dumps(pkg.clean(rep), indent=1))
    pkg.log(f"package written: {n_rep} Task-2 rasters replaced; sha256 {rep['sha256']}")


if __name__ == "__main__":
    main()
