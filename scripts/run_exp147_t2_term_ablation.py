"""EXP147 — T2 primary-evidence term ablation (Sol/Astra post-run consult step 4, fold 0).

Decomposition (fit R^2 = 0.99991 per mouse, see runs/exp147_t2_term_ablation/REPORT.json):
    L_base ~= view + w_time * time + w_match * match + const
Arms (per mouse, fold 0, locked anchor tau = 0.17, shipped MBR utility, exact PNG-parity OCF):
    full       : L_base                 (preflight: must reproduce cached T2_1 anchor preds exactly)
    no_time    : L_base - w_time*time
    no_match   : L_base - w_match*match
    view_only  : L_base - w_time*time - w_match*match
Pass rule (Codex post-run): a term is worth pursuing only if removing it improves BOTH the mean
truth-minus-rival margin AND the exact OCF by >= +0.30 on the OCF. Otherwise that ablation line stops.
Note: this is a diagnostic on the T2_1 anchor, not the shipped EXP122B boosted-LDA stack.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.exp32_expected_ocf import posterior  # noqa: E402
from siclink.exp121_core.common import MASTER, RUNS, exact_png, fold_ctx, make_memo, util_t2  # noqa: E402

FOLD = 0
TAU = 0.17
OUT = RUNS / "exp147_t2_term_ablation"
PASS_OCF = 0.30


def fit_weights(z):
    y = z["L_base"].astype(np.float64).ravel()
    X = np.stack([z["l_view"].ravel(), z["l_time"].ravel(), z["match"].ravel(), np.ones(y.size)], 1)
    w, *_ = np.linalg.lstsq(X[::7], y[::7], rcond=None)
    r2 = 1 - ((y - X @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return w, float(r2)


def margin(L):
    """truth = diagonal (query i vs template i). Returns per-row truth minus best rival."""
    d = np.diag(L).astype(np.float64)
    off = L.astype(np.float64).copy()
    np.fill_diagonal(off, -np.inf)
    return d - off.max(1)


def main():
    U2 = util_t2(FOLD)
    ctx = fold_ctx(FOLD)
    ids, pix = ctx["ids"], ctx["pix"]
    memo = make_memo(f"t2_f{FOLD}_exp147", [MASTER / f"memo_t2_f{FOLD}_run2.npz"])
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"fold": FOLD, "tau": TAU, "mice": {}}
    for mouse in ("mice1", "mice2"):
        z = np.load(MASTER / f"t2_f{FOLD}_{mouse}.npz")
        w, r2 = fit_weights(z)
        wt, wm = w[1], w[2]
        LB = z["L_base"].astype(np.float32)
        time_t, match_t = z["l_time"].astype(np.float32), z["match"].astype(np.float32)
        view_t = z["l_view"].astype(np.float32)
        arms = {
            "full": LB,
            "no_time": LB - wt * time_t,
            "no_match": LB - wm * match_t,
            "view_only": LB - wt * time_t - wm * match_t,
        }
        ref = np.load(ROOT / f".cache_tmp/exp122b_lda_fusion/f{FOLD}/pred_T2_1_anchor_alpha0_{mouse}.npy")
        m_report = {"fit": dict(w_view=float(w[0]), w_time=float(wt), w_match=float(wm), const=float(w[3]), r2=r2)}
        res = {}
        for name, L in arms.items():
            pred = (posterior(L, TAU) @ U2.T).argmax(1)
            if name == "full":
                mism = int((pred != ref).sum())
                m_report["preflight_mismatches"] = mism
                assert mism == 0, f"preflight failed for {mouse}: {mism} mismatches"
            ocf = exact_png(ids[pred], ids, pix, memo)
            res[name] = dict(ocf=float(ocf.mean()), margin=float(margin(L).mean()),
                             top1=float((L.argmax(1) == np.arange(len(L))).mean() * 100),
                             pred_top1=float((pred == np.arange(len(L))).mean() * 100))
        base = res["full"]
        for name in ("no_time", "no_match", "view_only"):
            res[name]["d_ocf"] = res[name]["ocf"] - base["ocf"]
            res[name]["d_margin"] = res[name]["margin"] - base["margin"]
            res[name]["passes"] = bool(res[name]["d_ocf"] >= PASS_OCF and res[name]["d_margin"] > 0)
        m_report["arms"] = res
        report["mice"][mouse] = m_report
        print(mouse, json.dumps(m_report, indent=1), flush=True)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2))
    any_pass = any(a["passes"] for m in report["mice"].values() for k, a in m["arms"].items() if k != "full")
    report["any_arm_passes"] = bool(any_pass)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2))
    print("ANY_PASS", any_pass, flush=True)


if __name__ == "__main__":
    main()
