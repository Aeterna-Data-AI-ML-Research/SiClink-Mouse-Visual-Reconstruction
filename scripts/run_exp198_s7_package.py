"""Refit EXP198 s7 locally and build a verified Task-2-only Kaggle package."""
import base64
import csv
import hashlib
import io
import json
import os
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts import run_exp192_package as exp192
from scripts.run_exp122b_lda_fusion import fuse_np
from siclink.exp121_core.metric import neighbour_targets
from siclink.paths import ALLOW_KAGGLE_SUBMIT

ROOT = exp192.ROOT
CACHE = ROOT / ".cache_tmp" / f"exp198_s7_refit_{exp192.pkg.DEV.type}"
DEST = ROOT / "submissions/exp198_s7"
FALLBACK = exp192.DEST
FALLBACK_SHA = "3ff0dd10fa446aea86c8013c5f34e0181dc2342cea14d8cc20a8a6144e824083"
G = exp192.G
SESSIONS = list(range(4))
SHIFTS = exp192.SHIFTS
pkg, r, e168, e182 = exp192.pkg, exp192.r, exp192.e168, exp192.e182


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def views(tr, target, bt):
    raws = [item[0].astype(np.float32) for item in tr] + [target.astype(np.float32)]
    bursts = [item[1].astype(np.float32) for item in tr] + [bt.astype(np.float32)]
    x = [a.reshape(G, 4, -1) for a in r.x10_generic(raws, bursts, 4)]
    sd = [a.std((0, 1)) for a in x]
    ref = np.mean(sd[:4], 0)
    return [r.tens((a / np.maximum(s, 1e-6) * ref).astype(np.float32)) for a, s in zip(x, sd)]


def refit(mouse, x, uw, H, ink, utility, lock):
    width = x[0].shape[-1] // 10
    configs = [r.Cfg(x, uw[d], d, [s for s in SESSIONS if s != d], SESSIONS, H) for d in SESSIONS]
    assert len(configs) == 4 and all(c.target in SESSIONS and 4 not in c.sources for c in configs)
    nets, training = [], {}
    for seed in range(7):
        path = (r.CACHE if seed < 5 else CACHE) / f"net_{mouse}_s{seed}.pt"
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=False)
            net = pkg.Metric(width, p_unit=r.HP["p_unit"], gain_sd=r.HP["gain_sd"], width=r.HP["width"],
                             p_res=r.HP["p_res"]).to(pkg.DEV)
            net.load_state_dict(state["state"])
            history = state["hist"]
        else:
            assert seed in (5, 6)
            epoch = int(lock["epoch"][mouse])
            net, history, _ = r.r122.train(configs, width, seed, epoch, ink, neighbour_targets(utility))
            assert len(history) == epoch and history[-1] < history[0]
            tmp = path.with_suffix(".partial")
            torch.save(dict(state=net.state_dict(), hist=history), tmp)
            tmp.replace(path)
        assert len(history) == int(lock["epoch"][mouse]) and history[-1] < history[0]
        assert sum(p.numel() for p in net.parameters()) >= 300_000
        nets.append(net.eval())
        training[str(seed)] = [float(loss) for loss in history]
        pkg.log(f"{mouse} seed {seed}: loss {history[0]:.3f} → {history[-1]:.3f}")
    return nets, training


def decode_mouse(mouse, pictures, utility, H, ink, kernel, lock, baseline):
    path = CACHE / f"{mouse}.npz"
    if path.exists():
        with np.load(path) as cached:
            return cached["ids"], cached["old"], cached["new"], json.loads(str(cached["report"]))
    tr = [pkg.load_train(mouse, s) for s in pkg.SESSIONS]
    xt, bt, ids = r.load_task2(mouse)
    raws = [item[0].astype(np.float32) for item in tr] + [xt.astype(np.float32)]
    uw = [exp192.unit_w_dead(exp192.split_half_reliability(x), .25) for x in raws]
    original, base = pkg.live_fused(mouse, tr, xt, bt, ids, utility, H, ink, lock)
    with np.load(r.CACHE / f"t2_{mouse}.npz") as shipped:
        np.testing.assert_array_equal((exp192.posterior(original, lock["tau"]) @ utility.T).argmax(1), shipped["idx"])
    x0 = views(tr, xt, bt)
    nets, training = refit(mouse, x0, uw, H, ink, utility, lock)
    counts_train = [item[0].sum(-1).astype(np.float32) for item in tr]
    shifted = {5: [], 7: []}
    for k in SHIFTS:
        checkpoint = CACHE / f"{mouse}_shift_{k:+d}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as z:
                for n in shifted:
                    shifted[n].append(z[f"s{n}"])
            continue
        xk = exp192.transform(xt, "shift", k)
        ct = r.Cfg(x0 if k == 0 else views(tr, xk, bt), uw[4], 4, SESSIONS, SESSIONS, H)
        votes = torch.stack([r.r122.resid(net, ct, ink) for net in nets])
        lda = ct.lz().cpu().numpy()
        day = e168.Day(counts_train + [xk.sum(-1).astype(np.float32)], SESSIONS, 4, kernel)
        lda_day = e182.LdaDay(ct, kernel)
        arrays = {}
        for n in shifted:
            zo = r.zrow(votes[:n].mean(0)).cpu().numpy()
            fused = fuse_np(base, zo, lda, float(lock["gamma"]), float(lock.get("gamma2", 0.)))
            if k == 0 and n == 5:
                np.testing.assert_allclose(fused, original, atol=1e-4)
            live = e168.selftrain_L(day, fused, base, utility, *e168.parse_key(exp192.LIVE_SETTING)[1:])
            probability, pred = e168.mbr(live, utility)
            rows, labels = e168.pseudo(probability, pred, exp192.RHO)
            logits = live + exp192.ALPHA * exp192.add_evidence(base, lda_day.z_st(rows, labels, exp192.KAP), None)
            assert logits.shape == (G, G) and np.isfinite(logits).all()
            shifted[n].append(logits)
            arrays[f"s{n}"] = logits
        atomic_npz(checkpoint, **arrays)
        pkg.log(f"{mouse} shift {k:+d} checkpointed")
    old, new = [e168.mbr(np.mean(shifted[n], 0).astype(np.float32), utility)[1] for n in (5, 7)]
    assert len(ids) == len(old) == len(new) == G
    assert all(np.array_equal(pkg.image(baseline[sid]), pictures[i]) for sid, i in zip(ids, old)), mouse
    stats = dict(training=training, exp192_parity=G, changed=int((old != new).sum()),
                 unique_exp192=len(np.unique(old)), unique_s7=len(np.unique(new)),
                 largest_s7_frequency=int(np.bincount(new).max()))
    atomic_npz(path, ids=ids, old=old, new=new, report=np.asarray(json.dumps(stats)))
    pkg.log(f"{mouse}: EXP192 replay matches {G}/{G}; {stats['changed']} s7 flips")
    return ids, old, new, stats


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def kaggle_rows(path):
    with zipfile.ZipFile(path) as arc:
        assert arc.namelist() == ["submission.csv"] and arc.testzip() is None
        reader = csv.DictReader(io.TextIOWrapper(arc.open("submission.csv"), encoding="utf-8"))
        assert reader.fieldnames == ["sample_id", "prediction"]
        return [(row["sample_id"], row["prediction"]) for row in reader]


def official_ids():
    raw = ROOT / "data/raw/siclink-mouse-visual-reconstruction-bci-challenge.zip"
    with zipfile.ZipFile(raw) as arc:
        sample, = [n for n in arc.namelist() if Path(n).name == "sample_submission.csv"]
        return {row["sample_id"] for row in csv.DictReader(io.TextIOWrapper(arc.open(sample), encoding="utf-8-sig"))}


def package(baseline, preds, changed, pictures):
    part = DEST / "submission.zip.partial"
    with zipfile.ZipFile(FALLBACK / "submission.zip") as old, zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as new:
        for name in old.namelist():
            sid = Path(name).stem
            image = pkg.blob(pictures[preds[sid]]) if sid in changed else baseline[sid]
            new.writestr(name, image)
    png_zip = DEST / "submission.zip"
    part.replace(png_zip)
    out = DEST / "kaggle_submission.zip"
    out_part = out.with_suffix(".partial")
    out_part.unlink(missing_ok=True)
    assert pkg.convert(png_zip, out_part) == 30200
    out_part.replace(out)
    original = dict(kaggle_rows(FALLBACK / "kaggle_submission.zip"))
    rows = kaggle_rows(out)
    assert len(rows) == len(original) == 30200
    assert {sid for sid, _ in rows} == official_ids() == set(original)
    counts, flips = Counter(), Counter()
    with zipfile.ZipFile(png_zip) as arc:
        assert len(arc.namelist()) == 30200 and arc.testzip() is None
        for sid, payload in rows:
            _, task, picture = sid.split("_")
            assert task in ("task1", "task2", "task3") and picture.startswith("pic") and picture[3:].isdigit()
            counts[task] += 1
            flips[task] += payload != original[sid]
            png = base64.b64decode(payload, validate=True)
            decoded = pkg.image(png)
            np.testing.assert_array_equal(decoded, pkg.image(arc.read(f"{task}/{sid}.png")))
            assert decoded.min() == 0 and decoded.max() == 255
            if task == "task2":
                np.testing.assert_array_equal(decoded, pictures[preds[sid]])
            else:
                assert payload == original[sid]
    assert counts == {"task1": 2720, "task2": 5496, "task3": 21984}
    assert flips == {"task1": 0, "task2": len(changed), "task3": 0}
    assert sha(FALLBACK / "kaggle_submission.zip") == FALLBACK_SHA
    return dict(rows=sum(counts.values()), task_counts=dict(counts), flips_vs_exp192=dict(flips),
                sha256=sha(out), png_zip_sha256=sha(png_zip), exact_sample_id_parity=True,
                full_png_csv_pixel_parity=True, exp192_fallback_sha256=FALLBACK_SHA)


def demo():
    with np.load(ROOT / "data/demo_dataset/train/pictures.npz") as demo:
        picture = ((demo["images"][0] >= 128) * 255).astype(np.uint8)
    np.testing.assert_array_equal(pkg.image(pkg.blob(picture)), picture)
    raw = np.zeros((1, 4, 2, 25), dtype=np.float32)
    raw[..., 4] = 1
    np.testing.assert_array_equal(exp192.transform(raw, "shift", 0), raw)
    assert exp192.transform(raw, "shift", 1).sum() == raw.sum()


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    assert os.environ.get("EXP198_REFIT_ONCE") == "1", "EXP198 refit exception is scoped to this run"
    torch.set_num_threads(4)
    demo()
    CACHE.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    assert sha(FALLBACK / "kaggle_submission.zip") == FALLBACK_SHA
    lock = r.GATE["refit_lock"]
    assert pkg.REFIT_REP["lock"] == lock
    e168.TAU = float(lock["tau"])
    with np.load(ROOT / "data/official_dataset/train/pictures.npz") as source:
        pictures = ((source["images"] >= 128) * 255).astype("B")
    utility = np.asarray(np.load(pkg.RUNS / "exp40_expected_utility/utility_ffull.npy"), np.float32)
    with np.load(r.CACHE / "kernel_full.npz") as z:
        H = r.tens(z["H"])
    cand = np.unpackbits(np.frombuffer(pkg.zlib.decompress(base64.b64decode(
        (ROOT / "siclink/exp28_krr_assign/data/CAND_BITS.b64").read_text())), dtype="B")).reshape(340, 64, 64) * 255
    kernel, _ = pkg.prepare_stimuli(pictures, cand)
    ink = pictures.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = r.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    with zipfile.ZipFile(FALLBACK / "submission.zip") as arc:
        baseline = {Path(name).stem: arc.read(name) for name in arc.namelist()}
    preds, changed, stats = {}, set(), {}
    for mouse in pkg.MICE:
        ids, old, new, info = decode_mouse(mouse, pictures, utility, H, ink, kernel, lock, baseline)
        stats[mouse] = info
        assert len(ids) == len(old) == len(new) == G
        preds.update((sid, int(idx)) for sid, idx in zip(ids, new))
        changed.update(ids[old != new])
    assert len(preds) == 5496 and changed
    report = dict(experiment="EXP198_s7", tag="TRANSDUCTIVE", seeds=list(range(7)), shifts=list(SHIFTS),
                  validation_exception_authorized=True, lock=lock, mice=stats, uploaded=False)
    report.update(package(baseline, preds, changed, pictures))
    path = DEST / "REPORT.json"
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    pkg.log(f"Verified EXP198 s7: {len(changed)} Task 2 flips, SHA-256 {report['sha256']}")


if __name__ == "__main__":
    main()
