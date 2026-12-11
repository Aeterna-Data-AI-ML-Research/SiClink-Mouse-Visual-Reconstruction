"""Build the private Kaggle dataset bundle for the `siclink-live-stack` notebook (Mac only, never uploads).

The notebook replays the live T2 stack on Kaggle CPU from frozen neural logits:
  EXP121 base package (T1/T3 + T2 ids)  ->  EXP168 T2 Poisson self-training  ->  EXP182 T2 LDA self-training.

Why frozen logits: the EXP121 T2 metric nets run on MPS here. Replaying them on CPU keeps the EXP121 decode
(argmax parity 2748/2748) but shifts the logits enough that EXP168 self-training flips 31 mice1 rows. So this script
replays the nets on this Mac exactly as scripts/run_exp182_package.py does (parity-checked against the EXP121 ids and
the EXP168 package rasters), and freezes per mouse: L_ship, L_base (2748x2748 f32) and the LDA view (P, A, q).
Everything after that (self-training, decode, packaging, adapter CSV) runs in the notebook.

Output: .cache_tmp/kaggle_live_stack/bundle/  (gitignored; contains competition-derived data, Kaggle-private only)
  MANIFEST.json   settings, tau, expected sha256 of submission.csv per stack, file hashes
  code/           repo-relative import closure of the EXP168/EXP182 scripts + lock JSONs (the official adapter is read from the competition input)
  frozen/         t2_frozen_{mouse}.npz, pseudo_{mouse}.npz, utility_ffull.npy
  base/           exp121_png.zip.bin (EXP121 PNG package; .bin so Kaggle does not auto-extract it)

Usage (siclink-bci venv): python scripts/export_kaggle_live_stack.py
       STAGE=pseudo ...   re-freeze pseudo sets + manifest from an existing bundle (numpy only, no nets)
       STAGE=exp192 ...   add the EXP192 TTA logits/pseudo sets to an existing bundle (+ manifest)
       STAGE=manifest ... rewrite MANIFEST.json only
"""
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402

import scripts.run_exp182_package as m  # noqa: E402  (sets SETTING for run_exp168_package)

pkg, e168, e182 = m.pkg, m.e168, m.e182
OUT = ROOT / ".cache_tmp/kaggle_live_stack/bundle"
LIVE_SETTING = m.LIVE_SETTING                      # st_rho0.4_kap4.0_r2_a0.25 (EXP168, LB 47.97608)
SETTING182 = m.SETTING                             # st_rho0.6_kap1.0_a0.5 (EXP182)
PACKAGES = dict(exp121=ROOT / "submissions/exp121_candidate", exp168=ROOT / "submissions/exp168_t2_selftrain",
                exp182=ROOT / "submissions/exp182_t2_lda_selftrain", exp192=ROOT / "submissions/exp192_t2_window_tta")
SHIFTS192 = (-2, -1, 0, 1, 2)                      # EXP192 target-day window TTA (scripts/run_exp192_package.py)

# Import closure of the notebook path, traced with sys.addaudithook on a full EXP182 package run.
CODE = """
configs/paths.yaml
runs/exp122_t2_crossday/REPORT_B_f0.json
runs/exp122_t2_crossday/REPORT_refit.json
runs/exp122_t2_crossday/STAGE3_T2B.json
scripts/__init__.py
scripts/exp32_day_mixture.py
scripts/exp32_expected_ocf.py
scripts/exp32_gaussian.py
scripts/exp32_glyph_banks.py
scripts/exp32_latency.py
scripts/exp32_promoted.py
scripts/exp32_radicals.py
scripts/exp32_session_transport.py
scripts/exp32_template_stack.py
scripts/exp39_spatial_evidence.py
scripts/exp40_portable.py
scripts/exp40_visual_features.py
scripts/exp50_temporal_filters.py
scripts/exp76_match.py
scripts/run_exp122_refit.py
scripts/run_exp122_t2_crossday.py
scripts/run_exp122b_lda_fusion.py
scripts/run_exp151_t2_ridge_identifier.py
scripts/run_exp152_t2_identifiers.py
scripts/run_exp168_package.py
scripts/run_exp168_t2_self_train.py
scripts/run_exp182_package.py
scripts/run_exp182_t2_lda_self_train.py
scripts/run_exp29_gain39_timing.py
scripts/run_exp32_overnight.py
siclink/__init__.py
siclink/exp112_aligned9u_twin/__init__.py
siclink/exp112_aligned9u_twin/features.py
siclink/exp121_core/__init__.py
siclink/exp121_core/common.py
siclink/exp121_core/metric.py
siclink/exp28_krr_assign/__init__.py
siclink/exp28_krr_assign/assets.py
siclink/exp28_krr_assign/baseline.py
siclink/exp28_krr_assign/cv_harness.py
siclink/exp28_krr_assign/data/CAND_BITS.b64
siclink/exp28_krr_assign/features.py
siclink/exp28_krr_assign/stage2b_common.py
siclink/exp28_krr_assign/vision_features.py
siclink/exp95_s1/__init__.py
siclink/exp95_s1/hooks.py
siclink/exp95a_core/__init__.py
siclink/exp95a_core/locked.py
siclink/exp97_guns/__init__.py
siclink/exp97_guns/part_b.py
siclink/features.py
siclink/metrics.py
siclink/ocf_bank.py
siclink/paired_gate.py
siclink/paths.py
siclink/validation.py
""".split()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def csv_sha(pkg_dir):
    with zipfile.ZipFile(pkg_dir / "kaggle_submission.zip") as z:
        return hashlib.sha256(z.read("submission.csv")).hexdigest()


def pixel_sha(pkg_dir):
    """sha256 over (sample_id, decoded 64x64 raster) in CSV order. The adapter re-encodes every PNG with the local
    Pillow/zlib, so CSV bytes differ between this Mac and Kaggle even when every pixel is identical."""
    import base64
    with zipfile.ZipFile(pkg_dir / "kaggle_submission.zip") as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("submission.csv"))))
    h = hashlib.sha256()
    for r in rows:
        h.update(r["sample_id"].encode() + b"\0" + pkg.image(base64.b64decode(r["prediction"])).tobytes())
    return h.hexdigest()


def freeze_logits():
    """Stage A (MPS): replay the EXP121 T2 nets, check EXP121/EXP168 parity, write frozen/t2_frozen_{mouse}.npz."""
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("code", "frozen", "base"):
        (OUT / sub).mkdir(parents=True)
    for rel in CODE:
        src = ROOT / rel
        if not src.exists() and rel.endswith("__init__.py"):
            continue
        dst = OUT / "code" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    (OUT / "code/AGENTS.md").write_text("SiClink live-stack bundle (repo-root marker for siclink.paths.find_repo_root).\n")

    lock = pkg.r.GATE["refit_lock"]
    tau = float(lock["tau"])
    e168.TAU = tau
    pics, U2, kernel = common_inputs()
    H = pkg.r.tens(np.load(pkg.r.CACHE / "kernel_full.npz")["H"])
    ink = pics.reshape(2748, 16, 4, 16, 4).mean((2, 4)).reshape(2748, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = pkg.r.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    for mouse in pkg.MICE:
        tr = [pkg.load_train(mouse, s) for s in pkg.SESSIONS]
        xt, bt, ids = pkg.r.load_task2(mouse)
        live = np.load(pkg.r.CACHE / f"t2_{mouse}.npz")
        m._captured.clear()
        L_ship, L_base = pkg.live_fused(mouse, tr, xt, bt, ids, U2, H, ink, lock)
        ct = m._captured["ct"]
        idx121 = live["idx"].astype(np.int64)
        assert int(((m.posterior(L_ship, tau) @ U2.T).argmax(1) != idx121).sum()) == 0, f"EXP121 replay {mouse}"
        np.savez(OUT / f"frozen/t2_frozen_{mouse}.npz", L_ship=L_ship.astype(np.float32), L_base=L_base.astype(np.float32),
                 P=e182.np_(ct.P), A=e182.np_(ct.A), q=e182.np_(ct.Q.mean(1)), ids=ids, idx121=idx121)
        pkg.log(f"{mouse}: frozen logits written (EXP121 parity 2748/2748)")
    shutil.copyfile(pkg.RUNS / "exp40_expected_utility/utility_ffull.npy", OUT / "frozen/utility_ffull.npy")
    shutil.copyfile(PACKAGES["exp121"] / "submission.zip", OUT / "base/exp121_png.zip.bin")


def common_inputs():
    import base64
    pics = ((np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"] >= 128) * 255).astype("B")
    U2 = np.asarray(np.load(pkg.RUNS / "exp40_expected_utility/utility_ffull.npy"), np.float32)
    cand = np.unpackbits(np.frombuffer(pkg.zlib.decompress(base64.b64decode(
        Path("siclink/exp28_krr_assign/data/CAND_BITS.b64").read_text())), dtype="B")).reshape(340, 64, 64) * 255
    kernel, _ = pkg.prepare_stimuli(pics, cand)
    return pics, U2, kernel


class FrozenCfg:
    def __init__(self, z):
        self.P, self.A, self.Q = z["P"], z["A"], z["q"][:, None, :]


def freeze_pseudo():
    """Stage B (numpy only, from the frozen logits): record the pseudo-label sets of every self-training round.

    The self-training is chaotic in the pseudo-set boundary: on Kaggle x86 the float32 posterior differs from this Mac
    in the last ulp, one row near the rho cutoff swaps, the cross-fit halves shift and 1 mice1 decode flips. Freezing
    the (rows, labels) sets the Mac chose lets the notebook redo every solve and decode itself and still match the
    logged packages. Also checks the FrozenCfg (numpy P/A/q) path reproduces EXP168 and EXP182 exactly.
    """
    tau = float(pkg.r.GATE["refit_lock"]["tau"])
    e168.TAU = tau
    pics, U2, kernel = common_inputs()
    pngs = {}
    for k in ("exp168", "exp182"):
        with zipfile.ZipFile(PACKAGES[k] / "submission.zip") as z:
            pngs[k] = {Path(n).stem: z.read(n) for n in z.namelist()}
    _, rho, kap, rounds, alpha = e168.parse_key(LIVE_SETTING)
    _, r182, k182, a182 = SETTING182.split("_")
    r182, k182, a182 = float(r182[3:]), float(k182[3:]), float(a182[1:])
    real_pseudo = e168.pseudo
    for mouse in pkg.MICE:
        z = np.load(OUT / f"frozen/t2_frozen_{mouse}.npz")
        L_ship, L_base, ids = z["L_ship"], z["L_base"], z["ids"].astype(str)
        tr = [pkg.load_train(mouse, s) for s in pkg.SESSIONS]
        xt, _, ids2 = pkg.r.load_task2(mouse)
        assert np.array_equal(ids, ids2)
        counts = [x[0].sum(-1).astype(np.float32) for x in tr] + [xt.sum(-1).astype(np.float32)]
        sets = []

        def rec(*a, **k):
            r, lab = real_pseudo(*a, **k)
            sets.append((r, lab))
            return r, lab

        e168.pseudo = rec
        try:
            L168 = e168.selftrain_L(e168.Day(counts, [0, 1, 2, 3], 4, kernel), L_ship, L_base, U2, rho, kap, rounds, alpha)
            P0, p168 = e168.mbr(L168, U2)
            rows, labels = e168.pseudo(P0, p168, r182)
        finally:
            e168.pseudo = real_pseudo
        L182 = L168 + a182 * m.add_evidence(L_base, e182.LdaDay(FrozenCfg(z), kernel).z_st(rows, labels, k182), None)
        _, p182 = e168.mbr(L182, U2)
        for k, p in (("exp168", p168), ("exp182", p182)):
            bad = sum(not np.array_equal(pkg.image(pngs[k][s]), pics[i]) for s, i in zip(ids, p))
            assert bad == 0, f"{k} parity {mouse}: {bad}"
        assert len(sets) == rounds + 1
        np.savez(OUT / f"frozen/pseudo_{mouse}.npz", n=len(sets), **{f"rows{i}": r for i, (r, _) in enumerate(sets)},
                 **{f"labels{i}": lab for i, (_, lab) in enumerate(sets)}, p168=p168, p182=p182)
        pkg.log(f"{mouse}: pseudo sets frozen ({[len(r) for r, _ in sets]}); EXP168 + EXP182 parity 2748/2748")


def freeze_exp192():
    """Stage C (MPS for the nets): EXP192 5-shift TTA. Per mouse and shift k != 0 freeze the session5 L_ship_k and the
    LDA q_k (P, A and L_base do not depend on the session5 raster; asserted), then replay the numpy path with frozen
    logits and record every pseudo-label set; the averaged decode must equal the EXP192 package rasters."""
    import scripts.run_exp192_package as p192
    lock = pkg.r.GATE["refit_lock"]
    tau = float(lock["tau"])
    e168.TAU = tau
    pics, U2, kernel = common_inputs()
    H = pkg.r.tens(np.load(pkg.r.CACHE / "kernel_full.npz")["H"])
    ink = pics.reshape(2748, 16, 4, 16, 4).mean((2, 4)).reshape(2748, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = pkg.r.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    with zipfile.ZipFile(PACKAGES["exp192"] / "submission.zip") as zz:
        png192 = {Path(n).stem: zz.read(n) for n in zz.namelist()}
    _, rho, kap, rounds, alpha = e168.parse_key(LIVE_SETTING)
    _, r182, k182, a182 = SETTING182.split("_")
    r182, k182, a182 = float(r182[3:]), float(k182[3:]), float(a182[1:])
    real_pseudo = e168.pseudo
    for mouse in pkg.MICE:
        z = np.load(OUT / f"frozen/t2_frozen_{mouse}.npz")
        tr = [pkg.load_train(mouse, s) for s in pkg.SESSIONS]
        xt, bt, ids = pkg.r.load_task2(mouse)
        assert np.array_equal(ids, z["ids"].astype(str))
        frozen = {}
        for k in SHIFTS192:
            if k == 0:
                frozen[k] = (z["L_ship"], z["q"])
                continue
            L_ship, L_base, ct = p192.fused_variant(mouse, tr, xt, p192.transform(xt, "shift", k), bt, ids, H, ink, lock)
            np.testing.assert_array_equal(L_base, z["L_base"])
            np.testing.assert_allclose(e182.np_(ct.P), z["P"], atol=1e-6)
            np.testing.assert_allclose(e182.np_(ct.A), z["A"], atol=1e-6)
            frozen[k] = (L_ship.astype(np.float32), e182.np_(ct.Q.mean(1)))
        sets, Ls = {}, []
        for k in SHIFTS192:
            xk = p192.transform(xt, "shift", k)
            counts = [x[0].sum(-1).astype(np.float32) for x in tr] + [xk.sum(-1).astype(np.float32)]
            rec = []

            def recp(*a, **kw):
                r_, lab = real_pseudo(*a, **kw)
                rec.append((r_, lab))
                return r_, lab

            e168.pseudo = recp
            try:
                L168 = e168.selftrain_L(e168.Day(counts, [0, 1, 2, 3], 4, kernel), frozen[k][0], z["L_base"], U2,
                                        rho, kap, rounds, alpha)
                P0, p168 = e168.mbr(L168, U2)
                rows, labels = e168.pseudo(P0, p168, r182)
            finally:
                e168.pseudo = real_pseudo
            cfg = FrozenCfg(dict(P=z["P"], A=z["A"], q=frozen[k][1]))
            Ls.append(L168 + a182 * m.add_evidence(z["L_base"], e182.LdaDay(cfg, kernel).z_st(rows, labels, k182), None))
            assert len(rec) == rounds + 1
            sets[k] = rec
        _, p192v = e168.mbr(np.mean(Ls, 0).astype(np.float32), U2)
        bad = sum(not np.array_equal(pkg.image(png192[s]), pics[i]) for s, i in zip(ids, p192v))
        assert bad == 0, f"exp192 parity {mouse}: {bad}"
        np.savez(OUT / f"frozen/tta192_{mouse}.npz", shifts=np.array(SHIFTS192),
                 **{f"L_ship_k{k}": frozen[k][0] for k in SHIFTS192 if k != 0},
                 **{f"q_k{k}": frozen[k][1] for k in SHIFTS192 if k != 0},
                 **{f"rows_k{k}_{i}": r_ for k in SHIFTS192 for i, (r_, _) in enumerate(sets[k])},
                 **{f"labels_k{k}_{i}": lab for k in SHIFTS192 for i, (_, lab) in enumerate(sets[k])}, p192=p192v)
        pkg.log(f"{mouse}: EXP192 TTA frozen (shifts {SHIFTS192}); averaged decode parity 2748/2748")


def write_manifest():
    tau = float(pkg.r.GATE["refit_lock"]["tau"])
    for p in OUT.rglob("._*"):                     # exFAT AppleDouble sidecars
        p.unlink()
    files = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob("*"))
             if p.is_file() and not p.name.startswith("._") and p.name != "MANIFEST.json"}
    manifest = dict(
        siclink_live_stack=1, tau=tau, live_setting=LIVE_SETTING, setting182=SETTING182,
        pseudo_sets="frozen/pseudo_{mouse}.npz: rows/labels of EXP168 round 1, round 2, EXP182 (Mac decisions)",
        stacks=dict(
            exp121=dict(lb=47.89296, expected_pixel_sha256=pixel_sha(PACKAGES["exp121"]),
                        mac_csv_sha256=csv_sha(PACKAGES["exp121"])),
            exp168=dict(lb=47.97608, kaggle_ref=59588329, expected_pixel_sha256=pixel_sha(PACKAGES["exp168"]),
                        mac_csv_sha256=csv_sha(PACKAGES["exp168"]),
                        package_zip_sha256=sha(PACKAGES["exp168"] / "kaggle_submission.zip")),
            exp182=dict(lb=None, expected_pixel_sha256=pixel_sha(PACKAGES["exp182"]),
                        mac_csv_sha256=csv_sha(PACKAGES["exp182"]),
                        package_zip_sha256=sha(PACKAGES["exp182"] / "kaggle_submission.zip")),
            exp192=dict(lb=48.14393, kaggle_ref=59626124, shifts=list(SHIFTS192), expected_pixel_sha256=pixel_sha(PACKAGES["exp192"]),
                        mac_csv_sha256=csv_sha(PACKAGES["exp192"]),
                        package_zip_sha256=sha(PACKAGES["exp192"] / "kaggle_submission.zip"))),
        files=files)
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    pkg.log(f"bundle written to {OUT} ({sum((OUT / f).stat().st_size for f in files) / 1e6:.1f} MB, {len(files)} files)")


def main():
    stage = os.environ.get("STAGE", "all")       # all | pseudo (numpy only, reuse frozen logits) | exp192 | manifest
    if stage == "all":
        freeze_logits()
    if stage in ("all", "pseudo"):
        freeze_pseudo()
    if stage in ("all", "exp192"):
        freeze_exp192()
    write_manifest()


if __name__ == "__main__":
    main()
