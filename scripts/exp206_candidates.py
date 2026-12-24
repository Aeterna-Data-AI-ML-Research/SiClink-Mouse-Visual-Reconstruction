"""Unlabeled Task 1 bank comparison and full-bank missing-candidate controls."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scripts import run_exp85_refit2748 as r
from scripts.audit_bowen_t1 import RARE, render_chunk
from scripts.exp40_portable import pair_utility_matrix
from siclink.exp99_t1_cal.audit import atomic, posterior, hi_res
from siclink.metrics import eval_ocf_uint8
from siclink.paths import load_paths, ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
paths = load_paths()
out = paths.runs / "exp206_215"
cache = paths.root / ".cache_tmp/exp206_215"
font = paths.root / ".cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf"
original = json.loads((r.EXP79 / "LOCK.json").read_text())["candidate_characters"]
audit = json.loads((paths.runs / "bowen_calibrated/task1_audit.json").read_text())
replaced = [i for i, c in enumerate(original) if c in audit["candidates"]["shipped_only"]]
corrected = list(original)
for ix, char in zip(replaced, RARE, strict=True):
    corrected[ix] = char
assert len(set(corrected)) == 340 and len(replaced) == 40
mice = ("mice1", "mice2")


def score_pairs(pair):
    return eval_ocf_uint8(*pair)


def score(pred, truth):
    from multiprocessing import get_context
    pred = pred.reshape(-1, 64, 64)
    truth = truth.reshape(-1, 64, 64)
    exact = np.full(len(pred), 100., dtype="f")
    miss = np.flatnonzero((pred != (truth >= 128) * 255).any((1, 2)))
    if len(miss):
        pairs = np.concatenate([pred[miss], truth[miss]],axis=1)
        unique, inverse = np.unique(pairs.reshape(len(pairs),-1),axis=0,return_inverse=True)
        unique = unique.reshape(-1,2,64,64)
        jobs = [(b[:,0],b[:,1]) for b in np.array_split(unique,(len(unique)+15)//16)]
        with get_context("spawn").Pool(5) as pool:
            exact[miss] = np.concatenate(pool.map(score_pairs,jobs,chunksize=1))[inverse.ravel()]
    return exact


def decisions(logits, utility):
    return np.stack([(posterior(block, (.16, .12)[i // 4]) @ utility.T).argmax(1)
                     for i, block in enumerate(logits)])


def public():
    root = paths.official
    backup = cache / "bag"
    backup.mkdir(exist_ok=True)
    for i in range(5):
        member = backup / f"fold{i}.pt"
        if not member.exists():
            member.symlink_to((r.CACHE_V4 / f"fold{i}.pt.bak_vol").resolve(strict=True))
    r.CACHE_V4 = backup
    models, _ = r.load_v4_models(dict(mice1=134, mice2=78), dict.fromkeys(mice, 4))
    rel = dict(np.load(r.CACHE_S1 / "rel_v4_power05.npz"))
    forest = dict(np.load(paths.runs / "exp40_expected_utility/forest_ffull.npz"))
    correction = dict(np.load(paths.runs / "exp43_matrix_completion/correction_ffull.npz"))
    select = json.loads(r.S1_REPORT.read_text())["selects"]["iso"]
    alpha = {m: select[m]["alpha"] for m in mice}
    meta = r.task1_block_order(root)
    saved = np.load(paths.root / ".cache_tmp/exp100_safe/t1.npz")
    result = {}
    for name, chars in (("corrected",corrected), ("original",original)):
        codes = list(map(ord, chars))
        gallery = r.published(codes)
        hires = hi_res(codes)
        assert len(set(map(bytes, hires))) == 340
        g16 = r.build_glyph16(hires, torch.device("cpu"))
        picks = []
        for label, sl in (("full",None), ("a",slice(0,10)), ("b",slice(10,20))):
            path = cache / f"{name}_{label}.npz"
            if not path.exists():
                pub = r._compute_public_task1_logits(root, gallery, forest, correction,
                                                      cache / f"L79_{name}_{label}.npz", sl)
                l79 = pub["logits"]
                l84 = r.twin_public_L84(models, g16, root, meta, rel, sl or slice(0,20), torch.device("cpu"))
                fused = r.fuse_iso(l79, r.scale_L84_per_block_dc(l84, l79), alpha, pub["msi"])
                pred = decisions(fused, pub["util"])
                np.testing.assert_array_equal(pub["sample_ids"].astype(str), saved["ids"].astype(str))
                tmp = path.with_suffix(".partial.npz")
                np.savez(tmp, pred=pred, logits=fused, ids=pub["sample_ids"].astype(str), util=pub["util"])
                tmp.replace(path)
            picks.append(np.load(path)["pred"])
            print(name, label, "done", flush=True)
        full, a, b = picks
        ocf = score(hires[a], hires[b]).reshape(2, -1)
        result[name] = dict(half_id=(a == b).reshape(2,-1).mean(1).tolist(),
                            half_ocf=ocf.mean(1).tolist(), unique=[len(np.unique(x)) for x in full.reshape(2,-1)],
                            picks_in_40=int(np.isin(full, replaced).sum()),
                            identity_changes_vs_exp192=int((np.array(list(chars))[full] != np.array(list(original))[saved["idx"]]).sum()))
    result["model"] = "EXP84 v4 five-model bag with rel_v4_power05; fixed across both banks"
    result["protocol"] = "Unlabeled TRANSDUCTIVE independent 10v10 and full R20. Split agreement is diagnostic."
    atomic(out / "public206.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    demo = np.load(paths.demo / "train/pictures.npz")["images"]
    assert score(np.uint8(demo[:1] >= 128)*255, demo[:1])[0] == 100
    public()
