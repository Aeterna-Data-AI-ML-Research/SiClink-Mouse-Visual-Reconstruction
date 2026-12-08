"""EXP168 test refit + package: T2 self-training on session5 on top of the live EXP121 package.

Runs only after EXP168 has a non-negative result on every fold read (fold 0 and fold 1). Steps per mouse:
  1. Rebuild the live T2 fused logits exactly as scripts/run_exp122_refit.py did (cached refit nets only, no training)
     and assert the decode reproduces .cache_tmp/exp122_refit/t2_{mouse}.npz idx (the live T2 ids) with 0 mismatches.
  2. Self-train the Poisson view rates on session5 with sources = sessions 1-4 (all 2,748 glyphs) and the SETTING
     selected in CV (env SETTING, e.g. st_rho0.4_kap1.0_r2_a0.25). Tag: TRANSDUCTIVE.
  3. Copy the live package (submissions/exp121_candidate), replace only Task-2 rasters whose glyph changed, convert
     with the official adapter, and verify the CSV. NEVER uploads anything.

Usage: SETTING=st_rho0.4_kap1.0_r2_a0.25 python scripts/run_exp168_package.py
"""
import base64
import csv
import hashlib
import io
import json
import os
import sys
import zipfile
import zlib
from pathlib import Path

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("FOLD", "0")
REFIT_REP = json.loads((ROOT / "runs/exp122_t2_crossday/REPORT_refit.json").read_text())
os.environ["VARIANT"] = REFIT_REP["variant"]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import scripts.run_exp122_refit as r  # noqa: E402
import scripts.run_exp168_t2_self_train as e168  # noqa: E402
from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.exp32_promoted import prepare_stimuli  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, SESSIONS, clean, load_train, log  # noqa: E402
from siclink.exp121_core.metric import DEV, Metric  # noqa: E402
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False
G = 2748
e168.G = G
SETTING = os.environ["SETTING"]
KEY = e168.parse_key(SETTING)
assert KEY[0] == "st"
PARENT = ROOT / "submissions/exp121_candidate"
DEST = ROOT / "submissions/exp168_t2_selftrain"
sys.path.insert(0, str(ROOT / "sources/kaggle_submission_adapter"))
from convert_to_kaggle import convert  # noqa: E402


def image(b):
    with Image.open(io.BytesIO(b)) as im:
        assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64)
        a = np.asarray(im).copy()
    assert np.all((a == 0) | (a == 255))
    return a


def blob(img):
    b = io.BytesIO()
    Image.fromarray(img).save(b, "PNG")
    return b.getvalue()


def live_fused(mouse, tr, xt, bt, ids, U2, H, ink, lock):
    """Exact replay of run_exp122_refit.main for one mouse, from cached nets."""
    ship = np.load(r.SAFE / f"t2_{mouse}.npz")
    assert np.array_equal(ids, ship["ids"].astype(str))
    raws = [a[0].astype(np.float32) for a in tr] + [xt.astype(np.float32)]
    uw = [unit_w_dead(split_half_reliability(x), 0.25) for x in raws]
    assert np.allclose(uw[4], ship["uw"])
    xs = [r.neural_features(v, uw[4]) for v in raws[:4]]
    net0 = r.Matcher([v.shape[-1] for v in xs])
    net0.load_state_dict(torch.load(r.SAFE / f"t2_{mouse}_matcher.pt", map_location="cpu", weights_only=True))
    net0.eval()
    emb = lambda v: r.embed(net0, v, v.mean((0, 1)), np.maximum(v.std((0, 1)), 0.12))  # noqa: E731
    gal = np.mean([emb(v) for v in xs], 0)
    gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-7)
    LB = add_evidence(np.load(r.SAFE / f"t2_{mouse}_locked.npy"), emb(r.neural_features(raws[4], uw[4])) @ gal.T, 0.15).astype("f")
    X = r.x10_generic(raws, [a[1].astype(np.float32) for a in tr] + [bt.astype(np.float32)], 4)
    X = [x.reshape(G, 4, -1) for x in X]
    sd = [x.std((0, 1)) for x in X]
    refsd = np.mean(sd[:4], 0)
    X = [r.tens((x / np.maximum(s, 1e-6) * refsd).astype(np.float32)) for x, s in zip(X, sd)]
    Uu = X[0].shape[-1] // 10
    ct = r.Cfg(X, uw[4], 4, [0, 1, 2, 3], [0, 1, 2, 3], H)
    S = []
    for seed in r.SEEDS:
        ck = r.CACHE / f"net_{mouse}_s{seed}.pt"
        assert ck.exists(), f"missing cached refit net {ck} (this script never trains)"
        net = Metric(Uu, p_unit=r.HP["p_unit"], gain_sd=r.HP["gain_sd"], width=r.HP["width"], p_res=r.HP["p_res"]).to(DEV)
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["state"])
        net.eval()
        S.append(r.r122.resid(net, ct, ink))
    Z = r.zrow(torch.stack(S).mean(0)).cpu().numpy()
    fused = add_evidence(LB, Z, float(lock["gamma"]))
    g2 = float(lock.get("gamma2", 0.0))
    if g2:
        fused = fused + g2 * add_evidence(LB, ct.lz().cpu().numpy(), None)
    return fused.astype(np.float32), LB


def main():
    lock = r.GATE["refit_lock"]
    assert REFIT_REP["lock"] == lock
    tau = float(lock["tau"])
    e168.TAU = tau  # mbr() inside the self-training uses the live refit temperature
    pics = ((np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"] >= 128) * 255).astype("B")
    U2 = np.asarray(np.load(RUNS / "exp40_expected_utility/utility_ffull.npy"), np.float32)
    H = r.tens(np.load(r.CACHE / "kernel_full.npz")["H"])
    cand = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(
        Path("siclink/exp28_krr_assign/data/CAND_BITS.b64").read_text())), dtype="B")).reshape(340, 64, 64) * 255
    kernel, _ = prepare_stimuli(pics, cand)
    assert kernel["K_tt"].shape == (G, G) and "lam" in kernel and "HA" in kernel
    ink = pics.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = r.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    rep = dict(experiment="EXP168_PACKAGE", tag="TRANSDUCTIVE", setting=SETTING, tau=tau, lock=lock,
               ALLOW_KAGGLE_SUBMIT=False, uploaded=False, mice={})
    new_idx, old_idx = {}, {}
    for mouse in MICE:
        tr = [load_train(mouse, s) for s in SESSIONS]
        xt, bt, ids = r.load_task2(mouse)
        live = np.load(r.CACHE / f"t2_{mouse}.npz")
        assert np.array_equal(live["ids"].astype(str), ids)
        L_ship, L_base = live_fused(mouse, tr, xt, bt, ids, U2, H, ink, lock)
        p_ship = (posterior(L_ship, tau) @ U2.T).argmax(1)
        bad = int((p_ship != live["idx"]).sum())
        assert bad == 0, f"live T2 replay differs for {mouse}: {bad} rows"
        log(f"{mouse}: live T2 replay parity 2748/2748")
        counts = [a[0].sum(-1).astype(np.float32) for a in tr] + [xt.sum(-1).astype(np.float32)]
        day = e168.Day(counts, [0, 1, 2, 3], 4, kernel)
        _, rho, kappa, rounds, alpha = KEY
        L = e168.selftrain_L(day, L_ship, L_base, U2, rho, kappa, rounds, alpha)
        p_new = (posterior(L, tau) @ U2.T).argmax(1)
        rep["mice"][mouse] = dict(changed=int((p_new != p_ship).sum()), unique_new=int(len(np.unique(p_new))),
                                  unique_live=int(len(np.unique(p_ship))),
                                  fast_utility_new_vs_live=float(U2[p_new, p_ship].mean()))
        log(f"{mouse}: {rep['mice'][mouse]}")
        for sid, a, b in zip(ids, p_new, p_ship):
            new_idx[sid], old_idx[sid] = int(a), int(b)
    assert len(new_idx) == 5496
    DEST.mkdir(parents=True, exist_ok=True)
    n_rep = 0
    part = DEST / "submission.zip.partial"
    with zipfile.ZipFile(PARENT / "submission.zip") as old, zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as zz:
        for name in old.namelist():
            sid = Path(name).stem
            b = old.read(name)
            if sid in new_idx:
                assert np.array_equal(image(b), pics[old_idx[sid]]), f"live raster != live T2 id for {sid}"
                if new_idx[sid] != old_idx[sid]:
                    b = blob(pics[new_idx[sid]])
                    n_rep += 1
            zz.writestr(name, b)
    os.replace(part, DEST / "submission.zip")
    out = DEST / "kaggle_submission.zip"
    assert convert(DEST / "submission.zip", out) == 30200
    with zipfile.ZipFile(out) as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f.open("submission.csv"))))
    assert len(rows) == 30200 and len({x["sample_id"] for x in rows}) == 30200
    n_t2_diff = 0
    for x in rows:
        if x["sample_id"] in new_idx:
            a = image(base64.b64decode(x["prediction"], validate=True))
            assert np.array_equal(a, pics[new_idx[x["sample_id"]]])
            n_t2_diff += new_idx[x["sample_id"]] != old_idx[x["sample_id"]]
    rep.update(t2_rasters_replaced=n_rep, verified_t2_rows=5496, sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
               decision="HOLD for the submission log; NOT uploaded")
    (DEST / "REPORT.json").write_text(json.dumps(clean(rep), indent=1))
    (RUNS / "exp168_t2_self_train").mkdir(parents=True, exist_ok=True)
    (RUNS / "exp168_t2_self_train/REPORT_package.json").write_text(json.dumps(clean(rep), indent=1))
    log(f"package written: {n_rep} Task-2 rasters replaced; sha256 {rep['sha256']}")


if __name__ == "__main__":
    main()
