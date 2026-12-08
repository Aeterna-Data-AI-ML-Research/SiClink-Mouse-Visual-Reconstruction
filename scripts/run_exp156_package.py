#!/usr/bin/env python3
"""EXP156 one-change A/B package: live exp121_candidate with ONLY the Task-2 decode swapped.

Shipped T2 decode (exp122 refit lock): pred = argmax_c sum_g P[q,g] U[c,g], P = posterior(fused, 0.17).
EXP156 decode: P = posterior(fused, 0.24); support S_q = top-20 of P[q]; renormalise; candidates in S_q.

The fused test logits are rebuilt from the CACHED exp122 refit nets (no training) and must reproduce
the shipped Task-2 ids exactly before the new decode is applied. Task 1 / Task 3 CSV rows are copied
verbatim from submissions/exp121_candidate (live LB 47.89296). Writes submissions/exp156_t2_decode/.
Upload is a separate, manual kaggle CLI step.
"""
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
os.environ.setdefault("VARIANT", "B")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
from PIL import Image

import scripts.run_exp122_refit as rf
from scripts.run_exp156_t2_decoder_select import decode
from siclink.exp121_core.common import MICE, RUNS, SESSIONS, load_train, log
from siclink.exp121_core.metric import DEV, Metric
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead

PARENT = ROOT / "submissions/exp121_candidate"
PARENT_SHA = "6ebc8607c31f940c010b9eb340279649ea2d1a16a9b841fbebebea50c6a8f7a4"
DEST = ROOT / "submissions/exp156_t2_decode"
TAU_NEW, MODE_NEW = 0.24, 20
G = rf.G
sys.path.insert(0, str(ROOT / "sources/kaggle_submission_adapter"))
from convert_to_kaggle import convert  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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


def rows(z):
    with zipfile.ZipFile(z) as f:
        return list(csv.DictReader(io.TextIOWrapper(f.open("submission.csv"))))


def fused_logits(mouse, lock, U2, H, ink):
    """Rebuild the exp122 refit fused test logits from cached nets (mirrors run_exp122_refit.main)."""
    tens, zrow, Cfg, HP = rf.tens, rf.zrow, rf.Cfg, rf.HP
    tr = [load_train(mouse, s) for s in SESSIONS]
    xt, bt, ids = rf.load_task2(mouse)
    ship = np.load(rf.SAFE / f"t2_{mouse}.npz")
    assert np.array_equal(ids, ship["ids"].astype(str))
    raws = [a[0].astype(np.float32) for a in tr] + [xt.astype(np.float32)]
    uw = [unit_w_dead(split_half_reliability(r), 0.25) for r in raws]
    xs = [rf.neural_features(v, uw[4]) for v in raws[:4]]
    net0 = rf.Matcher([v.shape[-1] for v in xs])
    net0.load_state_dict(torch.load(rf.SAFE / f"t2_{mouse}_matcher.pt", map_location="cpu", weights_only=True))
    net0.eval()
    emb = lambda v: rf.embed(net0, v, v.mean((0, 1)), np.maximum(v.std((0, 1)), 0.12))
    gal = np.mean([emb(v) for v in xs], 0)
    gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-7)
    LB = rf.add_evidence(np.load(rf.SAFE / f"t2_{mouse}_locked.npy"), emb(rf.neural_features(raws[4], uw[4])) @ gal.T, 0.15).astype("f")
    X = rf.x10_generic(raws, [a[1].astype(np.float32) for a in tr] + [bt.astype(np.float32)], 4)
    X = [x.reshape(G, 4, -1) for x in X]
    sd = [x.std((0, 1)) for x in X]
    refsd = np.mean(sd[:4], 0)
    X = [tens((x / np.maximum(s, 1e-6) * refsd).astype(np.float32)) for x, s in zip(X, sd)]
    Uu = X[0].shape[-1] // 10
    ct = Cfg(X, uw[4], 4, [0, 1, 2, 3], [0, 1, 2, 3], H)
    S = []
    for seed in rf.SEEDS:
        blob_ = torch.load(rf.CACHE / f"net_{mouse}_s{seed}.pt", map_location="cpu", weights_only=False)
        net = Metric(Uu, p_unit=HP["p_unit"], gain_sd=HP["gain_sd"], width=HP["width"], p_res=HP["p_res"]).to(DEV)
        net.load_state_dict(blob_["state"])
        net.eval()
        S.append(rf.r122.resid(net, ct, ink))
    Z = zrow(torch.stack(S).mean(0)).cpu().numpy()
    Zl = ct.lz().cpu().numpy()
    fused = rf.add_evidence(LB, Z, float(lock["gamma"]))
    g2 = float(lock.get("gamma2", 0.0))
    if g2:
        fused = fused + g2 * rf.add_evidence(LB, Zl, None)
    fused = fused.astype(np.float32)
    cached = np.load(rf.CACHE / f"t2_{mouse}.npz")
    assert np.array_equal(cached["ids"].astype(str), ids)
    return fused, ids, cached["idx"]


def main():
    assert sha(PARENT / "kaggle_submission.zip") == PARENT_SHA
    lock = json.loads((RUNS / "exp122_t2_crossday/REPORT_refit.json").read_text())["lock"]
    assert float(lock["tau"]) == 0.17
    pix = ((np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"] >= 128) * 255).astype("B")
    U2 = np.asarray(np.load(RUNS / "exp40_expected_utility/utility_ffull.npy"), np.float32)
    H = rf.tens(np.load(rf.CACHE / "kernel_full.npz")["H"])
    ink = pix.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = rf.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    new_idx, old_idx, stats = {}, {}, {}
    for mouse in MICE:
        fused, ids, shipped = fused_logits(mouse, lock, U2, H, ink)
        ref = decode(fused, float(lock["tau"]), "all", U2)
        n_bad = int((ref != shipped).sum())
        assert n_bad == 0, f"{mouse}: rebuilt fused logits do not reproduce shipped T2 ids ({n_bad} rows)"
        log(f"{mouse}: shipped T2 decode reproduced 2748/2748")
        pred = decode(fused, TAU_NEW, MODE_NEW, U2)
        stats[mouse] = dict(changed=int((pred != shipped).sum()),
                            fast_utility_new_vs_shipped=float(U2[pred, shipped].mean()),
                            unique_new=int(len(np.unique(pred))), unique_shipped=int(len(np.unique(shipped))))
        log(f"{mouse}: {stats[mouse]}")
        for sid, i, j in zip(ids, pred, shipped):
            new_idx[sid], old_idx[sid] = int(i), int(j)
    assert len(new_idx) == 5496
    DEST.mkdir(parents=True, exist_ok=True)
    part = DEST / "submission.zip.partial"
    with zipfile.ZipFile(PARENT / "submission.zip") as old, zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as zz:
        for name in old.namelist():
            sid = Path(name).stem
            b = old.read(name)
            if sid in new_idx:
                assert np.array_equal(image(b), pix[old_idx[sid]]), f"parent raster != shipped id for {sid}"
                if new_idx[sid] != old_idx[sid]:
                    b = blob(pix[new_idx[sid]])
            zz.writestr(name, b)
    os.replace(part, DEST / "submission.zip")
    pending = DEST / "kaggle_submission.partial.zip"
    if pending.exists():
        pending.unlink()
    assert convert(DEST / "submission.zip", pending) == 30200
    original, adapted = rows(PARENT / "kaggle_submission.zip"), rows(pending)
    with zipfile.ZipFile(DEST / "manifest.partial.zip", "w", zipfile.ZIP_DEFLATED) as z:
        with z.open("submission.csv", "w") as stream, io.TextIOWrapper(stream, newline="") as h:
            w = csv.DictWriter(h, fieldnames=["sample_id", "prediction"])
            w.writeheader()
            for o, n in zip(original, adapted):
                assert o["sample_id"] == n["sample_id"]
                sid = o["sample_id"]
                w.writerow(o if (sid not in new_idx or new_idx[sid] == old_idx[sid]) else n)
    os.replace(DEST / "manifest.partial.zip", DEST / "kaggle_submission.zip")
    pending.unlink()
    # ── verify: 30,200 rows, T1/T3 byte-identical rows, T2 rows decode to the intended glyph ──
    after = rows(DEST / "kaggle_submission.zip")
    assert len(after) == 30200 and [r["sample_id"] for r in after] == [r["sample_id"] for r in original]
    diff = {f"task{t}": dict(rows=0, changed=0, csv_row_identical=0) for t in (1, 2, 3)}
    for a, b in zip(original, after):
        sid = a["sample_id"]
        t = f"task{sid[9]}"
        diff[t]["rows"] += 1
        diff[t]["csv_row_identical"] += int(a == b)
        ia, ib = image(base64.b64decode(a["prediction"], validate=True)), image(base64.b64decode(b["prediction"], validate=True))
        ch = not np.array_equal(ia, ib)
        diff[t]["changed"] += int(ch)
        if t != "task2":
            assert a == b, sid
        else:
            assert np.array_equal(ib, pix[new_idx[sid]]) and ch == (new_idx[sid] != old_idx[sid])
            assert ib.max() == 255 and ib.min() == 0
    assert diff["task1"] == dict(rows=2720, changed=0, csv_row_identical=2720)
    assert diff["task3"] == dict(rows=21984, changed=0, csv_row_identical=21984)
    assert diff["task2"]["rows"] == 5496
    assert diff["task2"]["changed"] == sum(s["changed"] for s in stats.values())
    vp = subprocess.run([sys.executable, "-B", "scripts/verify_kaggle_package.py", "--dir", str(DEST)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (DEST / "verifier.log").write_text(vp.stdout)
    vr = json.loads((DEST / "verification_report.json").read_text()) if (DEST / "verification_report.json").exists() else {}
    rep = dict(parent="submissions/exp121_candidate", parent_sha256=PARENT_SHA,
               change="T2 decode: tau 0.17 MBR-all -> tau 0.24 top-20 restricted MBR (exp156)",
               sha256=sha(DEST / "kaggle_submission.zip"), diff_vs_parent=diff, t2_stats=stats,
               verifier=dict(returncode=vp.returncode, pass_count=vr.get("pass_count"), fail_count=vr.get("fail_count")))
    (DEST / "PACKAGE_VERIFY.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
