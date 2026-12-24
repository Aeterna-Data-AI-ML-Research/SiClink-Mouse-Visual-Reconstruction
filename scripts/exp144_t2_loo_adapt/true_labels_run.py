"""Oracle-label diagnostic on the exact inner rows selected by EXP144."""
import hashlib
import json
import time

import numpy as np

from scripts.exp144_t2_loo_adapt import zero_identity_run as zi
from scripts.exp32_expected_ocf import posterior
from siclink.exp95_s1.hooks import build_locked_logits_s1
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z

EXP = zi.original
OUT = zi.OUT / "true_labels"


def score_adapted(prep, p, config, mapper=zi.direct_banks):
    fit, days, q, y, proto, kernel, hooks = prep
    hashes = [hashlib.sha256(a.tobytes()+b.tobytes()+c.tobytes()).digest() for a,b,c in zip(q,y,p)]
    order = np.argsort(np.asarray(hashes, dtype="S32"), kind="stable")
    inverse = np.argsort(order)
    rows, pseudo, weights = EXP.anchors(p[order], config)
    exact_labels = order[rows]
    out, leverage = {}, {}
    for name, labels in (("pseudo",pseudo),("true",exact_labels)):
        mapped_q,mapped_y,mx = mapper(q[order],y[order],proto,rows,labels,weights,config)
        logits = build_locked_logits_s1(fit,days,mapped_q.reshape(*mapped_q.shape[:2],-1),mapped_y,kernel,hooks)
        out[name] = posterior(logits, config.tau)[inverse]
        leverage[name] = mx
    return out, exact_labels, pseudo, leverage


def write(report):
    path = OUT/"REPORT.json"
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def summary(scores, mask):
    observed = {k:float(v[mask].mean(dtype=np.float64)) for k,v in scores.items()}
    comparison = {}
    for k,ref in (("pseudo","base"),("true","pseudo"),("true","base")):
        comparison[k+"_vs_"+ref] = paired_sample_bootstrap_z(scores[k][mask],scores[ref][mask],seed=1442)
    gap = observed["base"]-observed["pseudo"]
    return dict(rows=int(mask.sum()),exact_ocf=observed,paired=comparison,
                pseudo_deficit_recovered_fraction=(observed["true"]-observed["pseudo"])/gap if gap > 0 else None)


def main():
    assert EXP.ALLOW_KAGGLE_SUBMIT is False
    start = time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    old = json.loads((zi.OUT/"REPORT.json").read_text())
    locked = old["inner_locked"]
    assert old["outer_read"] is False and locked["iteration"]==1
    cfg = EXP.Config(**locked["config"])
    split = EXP.load_fold_ids(0)
    s1,s2,s3 = split.train_sessions
    assert [s1,s2,s3,split.heldout_session]==[f"session{j}" for j in range(1,5)]
    ids = split.seen
    assert len(ids)==len(np.unique(ids))==2408
    ix = np.arange(len(ids))
    report = dict(
        ALLOW_KAGGLE_SUBMIT=False, outer_read=False, stage="inner_only", locked=locked, mice={},
        protocol="One iteration with the prior zero-identity config. Identical anchor rows and weights. Replace only anchor target identities with ground truth from inner s3 for the oracle. Exact per-anchor deletion in both maps. Both adapted arms decode at the frozen adapted tau; T2_1 decodes with its own frozen tau. Score official PNG parity on all s3 rows. Non-anchor scores use rows that did not supply oracle labels. No use of session4 artifacts or arrays.",
    )
    U = np.load(EXP.PATHS.runs/"exp40_expected_utility/utility_f0.npy")
    images = np.load(EXP.PATHS.official/"train/pictures.npz")["images"]
    pix = (images>=128).astype("B")*255
    with np.load(EXP.PATHS.root/".cache_tmp/exp96_native/kernel_t2_f0.npz",allow_pickle=True) as z:
        kernel = dict(z)
    local_pairs = OUT/"pairs.npz"
    # Fold-0 Task 3 also uses sessions 1–3. Its memo contains image pairs only.
    memo = ExactPairOCFMemo(local_pairs if local_pairs.exists() else EXP.PATHS.runs/"exp70_union_reranker/pairs_f0.npz")
    memo.path = local_pairs
    all_scores = []
    all_masks = []
    for mouse in EXP.MICE:
        base_logits = np.load(EXP.MASTER/f"t2_inner_f0_{mouse}_v2.npy")
        p0 = posterior(base_logits, EXP.TAU_BASE)
        prep = EXP.prepare(mouse,[EXP.load_only(mouse,s,ids)[:,:3] for s in (s1,s2)],EXP.load_only(mouse,s3,ids),kernel)
        posteriors, anchors, pseudo, leverage = score_adapted(prep,p0,cfg)
        posteriors["base"] = p0
        selected = np.zeros(len(ids), dtype=bool)
        selected[anchors] = True
        predictions = {k:(p @ U.T).argmax(1) for k,p in posteriors.items()}
        utilities = {k:float(U[v,ix].mean()) for k,v in predictions.items()}
        np.testing.assert_allclose(utilities["pseudo"],locked["mice"][mouse]["utility_f0"],atol=1e-4,rtol=0)
        np.testing.assert_allclose(utilities["base"],old["inner_base"][mouse]["utility_f0"],atol=1e-4,rtol=0)
        print(mouse,"utility parity",utilities,flush=True)
        scores = {k:eval_ocf_closed_bank(ids[v],ids,pix,memo,n_workers=4) for k,v in predictions.items()}
        assert all(len(s)==2408 for s in scores.values())
        all_scores.append(scores)
        all_masks.append(selected)
        report["mice"][mouse] = dict(
            anchors=len(anchors), pseudo_anchor_precision=float((anchors==pseudo).mean()), leverage=leverage,
            utility=utilities, all=summary(scores,np.ones(len(ids),dtype=bool)), non_anchors=summary(scores,~selected),
            anchors_only=summary(scores,selected),
        )
        np.savez_compressed(OUT/f"{mouse}.npz", anchors=selected, pseudo_label=pseudo, anchor_rows=anchors,
                            **{f"pred_{k}":ids[v] for k,v in predictions.items()},
                            **{f"score_{k}":v for k,v in scores.items()})
        write(report)
        print(mouse,report["mice"][mouse]["all"],flush=True)
    per_glyph = {k:np.stack([s[k] for s in all_scores]).mean(0) for k in all_scores[0]}
    report["pooled"] = summary(per_glyph,np.ones(len(ids),dtype=bool))
    report["pooled"]["rows"] = len(ids)*len(EXP.MICE)
    report["pooled"]["bootstrap_clusters"] = len(ids)
    report["non_anchor_pooled_means"] = {
        k: float(np.concatenate([s[k][~mask] for s,mask in zip(all_scores,all_masks)]).mean(dtype=np.float64))
        for k in all_scores[0]
    }
    report["stage"] = "complete"
    report["wall_s"] = time.monotonic()-start
    write(report)


if __name__ == "__main__":
    main()
