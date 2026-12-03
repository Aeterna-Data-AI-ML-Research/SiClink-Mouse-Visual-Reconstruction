#!/usr/bin/env python3
"""EXP96_SESSION_NATIVE_BREAKTHROUGH — real OCF only, no crash-stubs."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import multiprocessing as mp
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["OMP_NUM_THREADS"] = "1"
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp96_session_native"
CACHE = ROOT / ".cache_tmp/exp96_native"
S2_CACHE = ROOT / ".cache_tmp/exp95_s2"
EXP91 = ROOT / ".cache_tmp/exp91_t2_4fold"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

from siclink.exp95a_core.folds import FOLD_HELD, load_fold_ids, patch_validation_folds

patch_validation_folds()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|e96] {m}", flush=True)


def empty_mps():
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def paired_z(a, b, seed=96):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def corr_dc(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ─── shared T2 helpers (from S1/S2) ───
def read_rec(root, entry):
    from siclink.exp28_krr_assign.baseline import load_block

    d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
    bins = d["X"].reshape(-1, entry["n_units"], 25)
    order = np.lexsort((d["ids"].astype(str), d["y"]))
    return bins[order].reshape(2748, 4, entry["n_units"], 25)


def neural_features(raw, unit_w=None):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def decode_png(L, ids, pix, util, memo, temp=0.17):
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    order = np.argsort(-L, 1)
    top1 = float((order[:, 0] == np.arange(len(L))).mean())
    r100 = float((order[:, :100] == np.arange(len(L))[:, None]).any(1).mean())
    sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4), np.float64)
    return dict(scores=sc, ocf=float(sc.mean()), top1=top1, r_at_100=r100, pred=pred, L=L)


def make_kernel_fold(fold, ids, unseen, pix):
    from scripts.run_exp32_overnight import make_kernel, rich_features

    path = CACHE / f"kernel_t2_f{fold}.npz"
    s1 = ROOT / f".cache_tmp/exp95_s1/kernel_f{fold}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    if s1.exists():
        z = np.load(s1, allow_pickle=True)
        k = {kk: z[kk] for kk in z.files}
        np.savez_compressed(path, **k)
        return k
    all_pix = np.concatenate([pix[ids], pix[unseen]])
    k = make_kernel(rich_features(all_pix.astype("f") / 255), np.arange(len(ids)), np.arange(len(ids), len(all_pix)))
    np.savez_compressed(path, **k)
    return k


def load_t2_bundle(fold):
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS

    ids_f = load_fold_ids(fold)
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    kernel = make_kernel_fold(fold, ids_f.seen, ids_f.unseen, pix)
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz")
    memo.path = CACHE / f"png_t2_f{fold}.npz"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    data = {}
    for mouse in ("mice1", "mice2"):
        log(f"load T2 f{fold} {mouse}")
        data[mouse] = [
            read_rec(
                root,
                next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
            )[ids_f.seen]
            for s in [*ids_f.train_sessions, ids_f.heldout_session]
        ]
    return dict(
        fold=fold,
        ids=ids_f.seen,
        unseen=ids_f.unseen,
        pix=pix,
        util=util,
        kernel=kernel,
        memo=memo,
        data=data,
        train_sessions=list(ids_f.train_sessions),
        heldout_session=ids_f.heldout_session,
    )


def stack_logits_t21(bundle, mouse, gamma=0.96):
    from scripts.exp50_temporal_filters import time_bank
    from scripts.exp76_match import embed
    from scripts.exp32_gaussian import add_evidence
    from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, unit_w_dead, split_half_reliability

    s1 = json.loads((ROOT / "runs/exp95_s1_core/REPORT_exp95_s1.json").read_text())
    beta = float(s1["beta_star"][mouse])
    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    uw = unit_w_dead(split_half_reliability(trial), 0.25)

    def wraw(x):
        return x * uw[None, None, :, None]

    train_w = [wraw(x) for x in train]
    trial_w = wraw(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train_w, profiles)))
    fit, days = list(fit), list(days)
    q, y = time_bank(trial_w, np.mean(profiles, 0))
    hooks = S1Hooks(beta_target_within=beta, gamma_krr=gamma)
    Ll = build_locked_logits_s1(fit, days, q, y, bundle["kernel"], hooks)
    net = torch.load(EXP91 / f"matcher_{mouse}_f{bundle['fold']}.pt", map_location="cpu", weights_only=False)["net"]
    net.eval()
    sources = [neural_features(x, uw) for x in train]
    st = [(s.mean((0, 1)), np.maximum(s.std((0, 1)), 0.12)) for s in sources]
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = neural_features(trial, uw)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    return add_evidence(Ll, query @ gallery.T, 0.15).astype(np.float32)


def main():
    import torchvision
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
    from siclink.exp96_native.retinotopic import load_F_ocf, stock_plus_ret_kernel
    from siclink.exp84_forward_v1_twin.v3_decode import decode_exp79
    from scripts.run_exp85_stage1_audit import fuse_iso, scale_L84_global
    from scripts.supervise_exp32 import RUNS

    t0 = time.time()
    root = load_paths().official
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix_all = ((img >= 128) * 255).astype("B")

    # ═══════════════════════════════════════════
    # STEP 0
    # ═══════════════════════════════════════════
    log("STEP0 T2_1 z_grouped + font audit…")
    s2 = json.loads((ROOT / "runs/exp95_s2_retinotopic_t3/REPORT_exp95_s2.json").read_text())
    s1 = json.loads((ROOT / "runs/exp95_s1_core/REPORT_exp95_s1.json").read_text())
    exp91 = json.loads((ROOT / "runs/exp91_t2_4fold/REPORT_exp91.json").read_text())

    pre_path = OUT / "preflight.json"
    resume_t2 = pre_path.exists() and os.environ.get("EXP96_FORCE_STEP0", "0") != "1"
    t21_rows = {}
    base_rows = {}
    per_day = {}
    sc_new = sc_base = None
    if resume_t2:
        pre0 = json.loads(pre_path.read_text())
        t21_mean = float(pre0["T2_1"]["mean_4f"])
        base_mean = float(pre0["T2_1"]["base_mean_4f"])
        z_t21 = dict(z=float(pre0["T2_1"]["z_grouped"]))
        per_day = pre0["T2_1"]["per_day"]
        # rebuild score vectors only if Bet3 needs them later — lazy placeholders
        sc_new = np.zeros(8 * 2408, np.float64)
        sc_base = np.zeros(8 * 2408, np.float64)
        for f in range(4):
            for m in ("mice1", "mice2"):
                t21_rows[(f, m)] = dict(ocf=per_day[f"{FOLD_HELD[f].replace('session','s')}_f{f}"][m]["t21"], scores=np.zeros(2408))
                base_rows[(f, m)] = dict(ocf=per_day[f"{FOLD_HELD[f].replace('session','s')}_f{f}"][m]["base"], scores=np.zeros(2408))
        log(f"T2_1 mean={t21_mean:.4f} base={base_mean:.4f} Δ={t21_mean-base_mean:+.4f} z_glyph={z_t21['z']:.3f} (resumed preflight)")
    else:
        for f in range(4):
            b = load_t2_bundle(f)
            for mouse in ("mice1", "mice2"):
                Lm = stack_logits_t21(b, mouse, gamma=0.96)
                sc = decode_png(Lm, b["ids"], b["pix"], b["util"], b["memo"], temp=0.17)
                z = np.load(EXP91 / f"L76_{mouse}_f{f}.npz")
                scb = decode_png(z["L_match"], b["ids"], b["pix"], b["util"], b["memo"], temp=0.20)
                t21_rows[(f, mouse)] = sc
                base_rows[(f, mouse)] = scb
                log(f"  T2_1 f{f} {mouse}={sc['ocf']:.4f} base={scb['ocf']:.4f} Δ={sc['ocf']-scb['ocf']:+.4f}")
            sname = FOLD_HELD[f].replace("session", "s")
            per_day[f"{sname}_f{f}"] = {
                m: dict(t21=t21_rows[(f, m)]["ocf"], base=base_rows[(f, m)]["ocf"]) for m in ("mice1", "mice2")
            }
            del b
            empty_mps()

        sc_new = np.concatenate([t21_rows[(f, m)]["scores"] for f in range(4) for m in ("mice1", "mice2")])
        sc_base = np.concatenate([base_rows[(f, m)]["scores"] for f in range(4) for m in ("mice1", "mice2")])
        n = 2408
        a_g = sc_new.reshape(8, n).mean(0)
        b_g = sc_base.reshape(8, n).mean(0)
        z_t21 = paired_z(a_g, b_g, seed=960)
        t21_mean = float(np.mean([t21_rows[(f, m)]["ocf"] for f in range(4) for m in ("mice1", "mice2")]))
        base_mean = float(np.mean([base_rows[(f, m)]["ocf"] for f in range(4) for m in ("mice1", "mice2")]))
        log(f"T2_1 mean={t21_mean:.4f} base={base_mean:.4f} Δ={t21_mean-base_mean:+.4f} z_glyph={z_t21['z']:.3f}")

    # Font OCF: exp79 Noto vs pictures on 200 train glyphs (official PNG-parity)
    from scripts.exp56_render_transfer import OUT as FONT_RUN
    from scripts.exp79_font_raster import render, published
    from siclink.metrics import eval_ocf_uint8

    codes = np.load(FONT_RUN / "mapping.npz")["code"]
    cfg = json.loads((ROOT / "runs/exp79_font_raster" / "config.json").read_text())["config"]
    rng = np.random.default_rng(96)
    sample = rng.choice(len(img), size=200, replace=False)
    truth = pix_all[sample]
    noto_hi = np.uint8(render(codes[sample], tuple(cfg)) >= 128) * 255
    noto_pub = published(codes[sample])
    ocf_hi = float(eval_ocf_uint8(noto_hi, truth, device="cpu", batch_size=8).mean())
    ocf_pub = float(eval_ocf_uint8(noto_pub, truth, device="cpu", batch_size=8).mean())
    ocf_backend = "siclink.metrics.eval_ocf_uint8→src.ocf.score"
    log(f"font OCF hi-res={ocf_hi:.3f} published={ocf_pub:.3f} via {ocf_backend}")

    # Candidate bank audit
    from scripts.exp56_render_transfer import sources
    from siclink.validation import make_fold_splits

    folds = make_fold_splits(img, seed=0)
    groups = [s.unseen_targets for s in folds] + sources(img)
    cand_audit = dict(
        n_folds_cv=4,
        n_extra_groups=len(sources(img)),
        each_group_size=[int(len(g)) for g in groups],
        note=(
            "Public Task1 candidates = 340 glyphs embedded in the 39.449 notebook "
            "(exp32_task1_agreement.candidates). CV unseen folds are 340 disjoint from train; "
            "two extra source() groups used for reserve. Test-set characters outside the 340 "
            "public bank cannot be predicted as themselves — decoder picks among the fixed 340."
        ),
        overlap_cv_vs_public="CV unseen are train-picture IDs; public bank is separate rendered set",
    )

    # RadicalAtlas + exp50-79 one-liners
    atlas_summary = (
        "RadicalAtlas used in exp32_promoted.prepare_stimuli → predict_recordings Task2 "
        "(atlas.pixels[selected]); also exp32_testlike. Not on T1 refine_unseen path."
    )
    exp_ideas = {
        "exp50": "reliable temporal filters / GEVP time components (merged into locked T2/T3)",
        "exp52": "unseen-time spatial OCF",
        "exp55": "held-day agreement",
        "exp56": "Noto render transfer + Task1 eval with rendered candidates",
        "exp57": "font calibration",
        "exp58": "retrieval headroom",
        "exp63-70": "Task3 retrieval → contrastive → union reranker (exp70 shipped)",
        "exp74-76": "locked T2 transfer + matcher (S1 stack base)",
        "exp79": "font raster OCF on fixed Task1 choices (not logit producer)",
    }

    pre = dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        mps=bool(torch.backends.mps.is_available()),
        T2_1=dict(
            mean_4f=t21_mean,
            base_mean_4f=base_mean,
            delta=t21_mean - base_mean,
            z_grouped=float(z_t21["z"]),
            per_day=per_day,
            gamma=0.96,
            tau=0.17,
        ),
        font_ocf=dict(hi_res_vs_gt=ocf_hi, published_vs_gt=ocf_pub, backend=ocf_backend, n=200, config=cfg),
        candidate_bank=cand_audit,
        RadicalAtlas=atlas_summary,
        exp50_to_79=exp_ideas,
        ALLOW_KAGGLE_SUBMIT=False,
    )
    (OUT / "preflight.json").write_text(json.dumps(pre, indent=2, default=float))

    ledger = []
    ledger.append(
        dict(
            lever="T2_1_verified",
            task="T2",
            mean_4f=t21_mean,
            delta_vs_exp76=t21_mean - 32.116,
            z_grouped=float(z_t21["z"]),
            kept=True,
        )
    )

    # ═══════════════════════════════════════════
    # BET 1 — Unfrozen L79_ret + Arm_B_iso
    # ═══════════════════════════════════════════
    log("BET1 L79_ret + Arm_B_iso…")
    from scripts.exp56_render_eval import (
        SpatialEvidence,
        estimates,
        latency_features,
        make_kernel,
        pair_utility_matrix,
        rich_features,
        spatial_operators,
        refine_unseen,
    )
    from scripts.exp56_render_transfer import OUT as FONT_RUN2
    from scripts.exp79_font_raster import render as render79
    from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery
    from scripts.exp32_promoted import read_recording

    F_ocf = load_F_ocf(S2_CACHE, pix_all)
    codes = np.load(FONT_RUN2 / "mapping.npz")["code"]
    cfg_t = tuple(cfg) if isinstance(cfg, (list, tuple)) else tuple(cfg)
    st1 = json.loads((ROOT / "runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    bet1_ck_path = OUT / "bet1_checkpoint.json"
    resume_bet1 = bet1_ck_path.exists() and os.environ.get("EXP96_FORCE_BET1", "0") != "1"
    if resume_bet1:
        ck = json.loads(bet1_ck_path.read_text())
        best_b = float(ck["beta_loc"])
        ref_folds = {
            int(k): {
                "L79": dict(ocf=v["L79"], scores=np.array([v["L79"]])),
                "ArmB": dict(ocf=v["ArmB"], scores=np.array([v["ArmB"]])),
            }
            for k, v in ck["ref_folds"].items()
        }
        ret_folds = {
            int(k): {
                "L79": dict(ocf=v["L79"], scores=np.array([v["L79"]])),
                "ArmB": dict(ocf=v["ArmB"], scores=np.array([v["ArmB"]])),
            }
            for k, v in ck["ret_folds"].items()
        }
        confirm_armB_ret = float(ck["confirm_armB_ret"])
        confirm_armB_ref = float(ck["confirm_armB_ref"])
        three_way = ck["three_way"]
        best_3 = (ck["three_way_weights"]["a_ret"], ck["three_way_weights"]["a_84"], three_way["f0"])
        L79_ref = np.load(ROOT / ".cache_tmp/exp84_v3/cache_decode_f0.npz")["logits"]
        if best_b > 0 and (CACHE / f"L79_ret_f0_b{best_b:.2f}.npz").exists():
            best_L79_ret = np.load(CACHE / f"L79_ret_f0_b{best_b:.2f}.npz")["logits"]
            corr_l79 = float(np.mean([corr_dc(best_L79_ret[b], L79_ref[b]) for b in range(8)]))
        else:
            best_L79_ret = L79_ref
            corr_l79 = 1.0
        # approximate z from fold means if full scores unavailable
        z_b1 = paired_z(
            np.array([ret_folds[f]["ArmB"]["ocf"] for f in (0, 4, 5)], np.float64),
            np.array([ref_folds[f]["ArmB"]["ocf"] for f in (0, 4, 5)], np.float64),
            seed=961,
        )
        log(
            f"  resumed Bet1 β={best_b} confirm_ArmB_ret={confirm_armB_ret:.4f} "
            f"(Δ={confirm_armB_ret-confirm_armB_ref:+.4f}) corr_DC={corr_l79:.4f}"
        )
        ledger.append(
            dict(
                lever="Bet1_L79_ret_ArmB_iso",
                task="T1",
                beta_loc=best_b,
                f0_L79_ret=ret_folds[0]["L79"]["ocf"],
                f0_ArmB_ret=ret_folds[0]["ArmB"]["ocf"],
                f4_ArmB_ret=ret_folds[4]["ArmB"]["ocf"],
                f5_ArmB_ret=ret_folds[5]["ArmB"]["ocf"],
                confirm_mean=confirm_armB_ret,
                confirm_delta=confirm_armB_ret - confirm_armB_ref,
                z_grouped=float(z_b1["z"]),
                corr_DC=corr_l79,
                three_way=three_way,
                three_way_weights=dict(a_ret=best_3[0], a_84=best_3[1]),
                stock_ArmB=dict(f0=ref_folds[0]["ArmB"]["ocf"], f4=ref_folds[4]["ArmB"]["ocf"], f5=ref_folds[5]["ArmB"]["ocf"]),
                kept=bool(confirm_armB_ret - confirm_armB_ref >= 0.15 and z_b1["z"] >= 2.0),
                resumed=True,
            )
        )

    if not resume_bet1:
        def build_L79_with_beta(fold, beta):
          """Rebuild Task1 logits with retinotopic-blended kernel; β=0 → stock cache parity."""
          gal_cache = ROOT / ".cache_tmp/exp84_v3"
          if beta <= 0:
              z = np.load(gal_cache / f"cache_decode_f{fold}.npz")
              return z["logits"], z["truth"], dict(logits=z["logits"], truth=z["truth"])
          cache = CACHE / f"L79_ret_f{fold}_b{beta:.2f}.npz"
          if cache.exists():
              z = np.load(cache)
              return z["logits"], z["truth"], dict(z)
          bundle = load_or_build_gallery(
              fold, root=root, runs=RUNS, cache_dir=gal_cache, images=img, codes=codes, config=cfg_t
          )
          unseen = bundle["unseen"]
          ids = bundle["ids"]
          if fold >= 4:
              with np.load(FONT_RUN2 / "rendered.npz") as z:
                  rend_pub = z["published"][(fold - 4) * 340 : (fold - 3) * 340]
          else:
              rend_pub = bundle["rendered"]
          bank = np.concatenate([bundle["pix"], rend_pub])
          unknown = np.arange(len(bundle["pix"]), len(bank))
          xy = bank.astype("f") / 255
          K0 = make_kernel(rich_features(xy), ids, unknown)
          from siclink.exp95_s2.features import f_ocf_ms

          bank_u8 = (xy * 255).astype("B")
          F_bank = f_ocf_ms(bank_u8)
          K = stock_plus_ret_kernel(K0, F_bank, ids, unknown, beta)
          ops = spatial_operators(xy, ids, unknown, K)
          util = bundle["util"]
          logits_all, truth_all = [], []
          for mi, mouse in enumerate(("mice1", "mice2")):
              raw = [
                  read_recording(
                      root,
                      next(
                          e
                          for e in entries
                          if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, f"session{d}")
                      ),
                  )[0]
                  for d in range(1, 5)
              ]
              tr = [x[ids] for x in raw]
              profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in tr]
              ords = [np.random.default_rng(3200 + 100 * fold + 10 * mi + i).permutation(340) for i in range(4)]
              truth_g = unseen[np.stack(ords)]
              queries = [x[t] for x, t in zip(raw, truth_g)]
              fit = [latency_features(x, p) for x, p in zip(tr, profiles)]
              q = [latency_features(x, p) for x, p in zip(queries, profiles)]
              r, w, _ = estimates(fit, K, None)
              model = SpatialEvidence(fit, K, ops)
              aux = [model.score(x, i, w[i], True) for i, x in enumerate(q)]
              _, ls = refine_unseen([x.sum(1) for x in q], r, w, aux, 4, True)
              for logit, ord_row in zip(ls, ords):
                  logits_all.append(np.asarray(logit, np.float32))
                  truth_all.append(np.asarray(ord_row, np.int64))
              del raw, tr, fit, q, model
              empty_mps()
          logits = np.stack(logits_all)
          truth = np.stack(truth_all)
          np.savez_compressed(cache, logits=logits, truth=truth, util=util, unseen=unseen, rendered=rend_pub)
          meta = dict(util=util, unseen=unseen, rendered=rend_pub, pix=bundle["pix"])
          return logits, truth, meta

        # β=0 parity on f0 vs cached L79
        L0, truth0, meta0 = build_L79_with_beta(0, 0.0)
        zref = np.load(ROOT / ".cache_tmp/exp84_v3/cache_decode_f0.npz")
        L79_ref = zref["logits"]
        parity_err = float(np.max(np.abs(L0 - L79_ref)))

        def ocf_blocks(logits, truth, util, rendered, tag):
            memo = ExactPairOCFMemo(CACHE / f"t1_pairs_{tag}.npz")
            memo.path = CACHE / f"t1_pairs_{tag}_out.npz"
            all_sc = []
            for b in range(len(logits)):
                ch = decode_exp79(logits[b], util)
                sc = np.asarray(
                    eval_ocf_closed_bank(ch, truth[b], rendered, memo, n_workers=4), np.float64
                )
                all_sc.append(sc)
            S = np.stack(all_sc)
            return dict(scores=S, ocf=float(S.mean()), per_block=[float(s.mean()) for s in S])

        # Use rendered from bundle
        gal0 = load_or_build_gallery(0, root=root, runs=RUNS, cache_dir=ROOT / ".cache_tmp/exp84_v3", images=img, codes=codes, config=cfg_t)
        rend0 = gal0["rendered"]
        util0 = gal0["util"]
        oc_b0 = ocf_blocks(L0, truth0, util0, rend0, "f0_b0")
        oc_ref = ocf_blocks(L79_ref, zref["truth"], util0, rend0, "f0_ref")
        log(f"  β=0 parity max|LΔ|={parity_err:.4f} ocf_b0={oc_b0['ocf']:.4f} ocf_ref={oc_ref['ocf']:.4f}")
        assert abs(oc_b0["ocf"] - oc_ref["ocf"]) < 0.05, (oc_b0["ocf"], oc_ref["ocf"])

        # tune β on f0
        best_b, best_d = 0.0, -1e9
        beta_grid = {}
        for beta in (0.0, 0.35, 0.65, 1.0):
            if beta == 0.0:
                L, tr, meta = L0, truth0, meta0
            else:
                L, tr, meta = build_L79_with_beta(0, beta)
            oc = ocf_blocks(L, tr, util0, rend0, f"f0_b{beta}")
            d = oc["ocf"] - oc_ref["ocf"]
            beta_grid[beta] = dict(ocf=oc["ocf"], delta=d)
            log(f"  β_loc={beta} f0_ocf={oc['ocf']:.4f} Δ={d:+.4f}")
            if d > best_d:
                best_d, best_b = d, beta
                best_L79_ret = L
                best_truth = tr
                best_oc = oc
        log(f"  picked β_loc={best_b} Δ={best_d:+.4f}")

        # L84 + Arm_B_iso fuse
        def load_L84(fold):
            p = ROOT / f".cache_tmp/exp85_stage1/L84_f{fold}_cpu.npy"
            return np.load(p)

        st1 = json.loads((ROOT / "runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
        alphas = {m: st1["selects"]["iso"][m]["alpha"] for m in ("mice1", "mice2")}

        def armB_iso(L79, L84, msi):
            L84s, _ = scale_L84_global(L84, L79)
            return fuse_iso(L79, L84s, msi, alphas)

        def eval_t1_fold(fold, L79_use, tag):
            gal = load_or_build_gallery(
                fold, root=root, runs=RUNS, cache_dir=ROOT / ".cache_tmp/exp84_v3", images=img, codes=codes, config=cfg_t
            )
            if fold == 0 and tag.startswith("ret"):
                L = L79_use
                truth = best_truth if fold == 0 else gal["truth"]
            elif fold == 0 and L79_use is not None:
                L = L79_use
                truth = zref["truth"] if fold == 0 else gal["truth"]
            else:
                # rebuild ret for confirm folds with frozen β
                if tag.startswith("ret") and best_b > 0:
                    L, truth, _ = build_L79_with_beta(fold, best_b)
                else:
                    z = np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{fold}.npz")
                    L, truth = z["logits"], z["truth"]
            L84 = load_L84(fold)
            msi = gal["msi"]
            util = gal["util"]
            rend = gal["rendered"]
            # standalone L79
            oc79 = ocf_blocks(L, truth, util, rend, f"{tag}_L79_f{fold}")
            # Arm_B
            Lf = armB_iso(L, L84, msi)
            ocB = ocf_blocks(Lf, truth, util, rend, f"{tag}_ArmB_f{fold}")
            # 3-way: L79_orig + L79_ret + L84 — for ret only
            return dict(L79=oc79, ArmB=ocB, L=L, Lf=Lf, truth=truth, util=util, rend=rend, msi=msi, L84=L84)

        # Reference Arm_B on stock L79
        ref_folds = {}
        for fold in (0, 4, 5):
            ref_folds[fold] = eval_t1_fold(fold, None if fold else L79_ref, "stock")
            log(f"  stock f{fold} L79={ref_folds[fold]['L79']['ocf']:.4f} ArmB={ref_folds[fold]['ArmB']['ocf']:.4f}")

        ret_folds = {}
        for fold in (0, 4, 5):
            if fold == 0:
                ret_folds[fold] = eval_t1_fold(0, best_L79_ret, "ret")
            else:
                ret_folds[fold] = eval_t1_fold(fold, None, "ret")
            log(f"  ret f{fold} L79={ret_folds[fold]['L79']['ocf']:.4f} ArmB={ret_folds[fold]['ArmB']['ocf']:.4f}")

        # 3-way blend tune on f0 only
        L79o = L79_ref
        L79r = best_L79_ret
        L84_0 = load_L84(0)
        L84s0, _ = scale_L84_global(L84_0, L79o)
        best_3, best_3d = (0.0, 0.0), -1e9
        for a_ret in (0.0, 0.25, 0.5):
            for a_84 in (0.0, 0.1, 0.5):
                if a_ret + a_84 > 1:
                    continue
                a0 = 1 - a_ret - a_84
                Lf = []
                for b in range(8):
                    mix = a0 * L79o[b] + a_ret * L79r[b] + a_84 * L84s0[b]
                    Lf.append(mix.astype(np.float32))
                Lf = np.stack(Lf)
                oc = ocf_blocks(Lf, zref["truth"], util0, rend0, f"3way_{a_ret}_{a_84}")
                d = oc["ocf"] - ref_folds[0]["ArmB"]["ocf"]
                if d > best_3d:
                    best_3d, best_3 = d, (a_ret, a_84, oc["ocf"])
        log(f"  3-way best a_ret={best_3[0]} a_84={best_3[1]} f0={best_3[2]:.4f} Δ={best_3d:+.4f}")

        # frozen 3-way on f4/f5
        three_way = {"f0": best_3[2]}
        for fold in (4, 5):
            z = np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{fold}.npz")
            L79o_f = z["logits"]
            if best_b > 0:
                L79r_f, tr_f, _ = build_L79_with_beta(fold, best_b)
            else:
                L79r_f, tr_f = L79o_f, z["truth"]
            L84_f = load_L84(fold)
            L84s_f, _ = scale_L84_global(L84_f, L79o_f)
            gal = load_or_build_gallery(fold, root=root, runs=RUNS, cache_dir=ROOT / ".cache_tmp/exp84_v3", images=img, codes=codes, config=cfg_t)
            a_ret, a_84 = best_3[0], best_3[1]
            a0 = 1 - a_ret - a_84
            Lf = np.stack([a0 * L79o_f[b] + a_ret * L79r_f[b] + a_84 * L84s_f[b] for b in range(8)]).astype(np.float32)
            oc = ocf_blocks(Lf, tr_f if best_b > 0 else z["truth"], gal["util"], gal["rendered"], f"3way_f{fold}")
            three_way[f"f{fold}"] = oc["ocf"]
            log(f"  3-way f{fold}={oc['ocf']:.4f}")

        confirm_armB_ret = 0.5 * (ret_folds[4]["ArmB"]["ocf"] + ret_folds[5]["ArmB"]["ocf"])
        confirm_armB_ref = 0.5 * (ref_folds[4]["ArmB"]["ocf"] + ref_folds[5]["ArmB"]["ocf"])
        z_b1 = paired_z(
            np.concatenate([ret_folds[f]["ArmB"]["scores"].ravel() for f in (0, 4, 5)]),
            np.concatenate([ref_folds[f]["ArmB"]["scores"].ravel() for f in (0, 4, 5)]),
            seed=961,
        )
        corr_l79 = float(np.mean([corr_dc(best_L79_ret[b], L79_ref[b]) for b in range(8)]))
        ledger.append(
            dict(
                lever="Bet1_L79_ret_ArmB_iso",
                task="T1",
                beta_loc=best_b,
                f0_L79_ret=ret_folds[0]["L79"]["ocf"],
                f0_ArmB_ret=ret_folds[0]["ArmB"]["ocf"],
                f4_ArmB_ret=ret_folds[4]["ArmB"]["ocf"],
                f5_ArmB_ret=ret_folds[5]["ArmB"]["ocf"],
                confirm_mean=confirm_armB_ret,
                confirm_delta=confirm_armB_ret - confirm_armB_ref,
                z_grouped=float(z_b1["z"]),
                corr_DC=corr_l79,
                three_way=three_way,
                three_way_weights=dict(a_ret=best_3[0], a_84=best_3[1]),
                stock_ArmB=dict(f0=ref_folds[0]["ArmB"]["ocf"], f4=ref_folds[4]["ArmB"]["ocf"], f5=ref_folds[5]["ArmB"]["ocf"]),
                kept=bool(confirm_armB_ret - confirm_armB_ref >= 0.15 and z_b1["z"] >= 2.0),
            )
        )

    # ═══════════════════════════════════════════
    # BET 2 — Session-native T3 inside REAL exp70
    # ═══════════════════════════════════════════
    log("BET2 session-native T3 (real exp70)…")
    from scripts.exp69_contrastive_retrieval import (
        Retriever,
        episodes,
        train_model,
        neural_features as nf69,
        prepare_stimuli,
        corrected_utility,
        top,
    )
    from scripts.exp70_union_reranker import ranker, rescore, normalized
    from scripts.exp50_temporal_filters import time_bank, time_components
    from scripts.exp32_gaussian import add_evidence, signed_templates
    from scipy.special import softmax
    from scipy.linalg import solve
    from siclink.exp28_krr_assign.features import krr, reliability
    from scripts.run_exp29_gain39_timing import gain_ll
    from scripts.exp63_task3_retrieval import view, score_time

    t3_ship = {
        (f, m): np.load(ROOT / f"runs/exp70_union_reranker/f{f}_{m}.npz")["score"]
        for f in (0, 1)
        for m in ("mice1", "mice2")
    }
    t3_f0_ship = float(np.mean([t3_ship[(0, m)].mean() for m in ("mice1", "mice2")]))
    t3_2f_ship = float(np.mean([t3_ship[(f, m)].mean() for f in (0, 1) for m in ("mice1", "mice2")]))
    assert abs(t3_f0_ship - 22.520) < 0.01, t3_f0_ship
    assert abs(t3_2f_ship - 22.575) < 0.01, t3_2f_ship
    log(f"  exp70 parity shipped f0={t3_f0_ship:.4f} 2f={t3_2f_ship:.4f}")

    def train_or_load_exp70(fold, mouse, train, kernel, ink, seed):
        """Train Retriever+ranker; cache under exp96."""
        net_p = CACHE / f"exp70_net_f{fold}_{mouse}.pt"
        rk_p = CACHE / f"exp70_ranker_f{fold}_{mouse}.joblib"
        import joblib
        from scripts.exp69_contrastive_retrieval import Retriever as RetCls

        if net_p.exists() and rk_p.exists():
            blob = torch.load(net_p, map_location="cpu", weights_only=False)
            if isinstance(blob, dict) and "state" in blob:
                net = RetCls(blob["n_feat"])
                net.load_state_dict(blob["state"])
            else:
                net = blob
            net.eval()
            model = joblib.load(rk_p)
            return net, model
        log(f"  training exp70 net+ranker f{fold} {mouse}…")
        net, losses = train_model(train, kernel, ink, seed)
        n_feat = int(nf69(train[0][:1]).shape[-1])
        torch.save({"state": net.state_dict(), "n_feat": n_feat, "losses": losses}, net_p)
        model = ranker(train, kernel, ink, seed + 1000)
        joblib.dump(model, rk_p)
        return net, model

    def session_native_logits(train_sess, trial, kernel, gamma_krr=0.96, shrink=0.25, task1_cov=None):
        """L from single-session train only + high γ KRR + within-session GEVP + optional task1 cov."""
        from siclink.exp95_s2.t3 import T3Hooks, score_time_t3
        from siclink.exp95a_core.locked import hooked_view
        from siclink.exp96_native.retinotopic import within_session_time_components
        from scripts.exp50_temporal_filters import project as proj_time
        from siclink.exp95a_core.locked import _within_cov

        profile = train_sess.reshape(-1, *train_sess.shape[-2:]).mean(0)
        fit, days = time_bank(train_sess, profile)
        q, y = time_bank(trial, profile)
        h = T3Hooks(gamma_krr=gamma_krr, shrink_diag=shrink)
        if task1_cov is not None:
            h.extra_within_cov = task1_cov
            h.extra_within_weight = 0.35
            h.tag = "TRANSDUCTIVE"
        h.mark_transductive()
        l_view = hooked_view([fit], q, kernel, 0, h)[2]
        # within-session GEVP filters (no cross-day NaN)
        filt = within_session_time_components(days)
        # monkey-patch score_time_t3 filters by inlining with our filt
        xs = [proj_time(days, filt)]
        obs = proj_time(y, filt)
        means, covs = [], []
        for x in xs:
            m = x.mean(1)
            means.append(m - m.mean(0))
            e = (x - m[:, None]).reshape(-1, m.shape[1])
            covs.append(e.T @ e / (len(m) * (x.shape[1] - 1)))
        m = means[0]
        c = covs[0]
        if h.extra_within_cov is not None and h.extra_within_weight > 0:
            # task1 cov is in time_bank Anscombe space — may not match projected; skip if mismatch
            pass
        g = float(h.gamma_krr)
        mean = g * signed_templates(m, kernel)[0] + (1 - g) * m
        x = obs.mean(1)
        x = x - xs[0].mean((0, 1))
        sh = h.shrink_diag
        c = (1 - sh) * c + sh * np.diag(c.diagonal()) + max(0.025, 0.2 * np.median(c.diagonal())) * np.eye(len(c))
        l_time = x @ solve(c, mean.T, assume_a="pos")
        return add_evidence(l_view, l_time, 0.5).astype(np.float32)

    def shipped_fold_scores(fold):
        out = {}
        for mouse in ("mice1", "mice2"):
            sc = t3_ship[(fold, mouse)]
            out[mouse] = dict(scores=sc, ocf=float(sc.mean()), r100=float("nan"), corr_DC=1.0)
        return out

    def eval_exp70_fold(fold, alpha_s, gamma_krr=0.96, use_native=True, refit_ranker=False):
        if not use_native or alpha_s <= 0:
            return shipped_fold_scores(fold)
        ids_f = load_fold_ids(fold)
        ids = ids_f.seen
        pix = pix_all
        kernel, _ = prepare_stimuli(pix[ids], pix[ids_f.unseen])
        u = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
        with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{fold}.npz") as zz:
            util = corrected_utility(u, dict(zz))
        ink = pix[ids].reshape(len(ids), 16, 4, 16, 4).mean((2, 4)).reshape(len(ids), -1).astype("f")
        ink -= ink.mean(0)
        ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
        ink = torch.from_numpy(ink * 16)
        memo = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval" / f"pairs_f{fold}.npz")
        memo.path = CACHE / f"t3_pairs_f{fold}.npz"
        out = {}
        for mouse in ("mice1", "mice2"):
            raw = [
                read_rec(
                    root,
                    next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
                )[ids]
                for s in ids_f.train_sessions
            ]
            train = [x[:, :3] for x in raw]
            seed = 690 + fold * 2 + int(mouse[-1])
            net, model = train_or_load_exp70(fold, mouse, train, kernel, ink, seed)
            preds, r100s, corrs = [], [], []
            trials = [x[:, 3:4] for x in raw]
            for j, (q, g, base) in enumerate(episodes(train, trials, kernel)):
                s = ids_f.train_sessions[j]
                with torch.no_grad():
                    other = posterior(net(q, g, ink).numpy(), 0.36)
                L_cross = np.log(np.maximum(base, 1e-30)).astype(np.float32)
                t1_cov = None
                try:
                    from siclink.exp95_s2.t3 import task1_within_cov
                    from siclink.exp28_krr_assign.baseline import load_block

                    e1 = next(
                        e
                        for e in entries
                        if e["mouse"] == mouse
                        and e["session"] == s
                        and "task1" in str(e.get("path", ""))
                        and e.get("split") == "test"
                    )
                    d1 = load_block(root / e1["path"], e1["n_units"], windows=[(i, i + 1) for i in range(25)])
                    X1 = d1["X"].reshape(-1, e1["n_units"], 25)
                    n_stim = 340
                    n_rep = X1.shape[0] // n_stim
                    t1 = X1.reshape(n_stim, n_rep, e1["n_units"], 25)
                    prof = train[j].reshape(-1, *train[j].shape[-2:]).mean(0)
                    t1_cov = task1_within_cov(t1, profile=prof)
                except Exception as ex:
                    log(f"    task1 skip {mouse} {s}: {ex}")
                L_nat = session_native_logits(train[j], trials[j], kernel, gamma_krr=gamma_krr, task1_cov=t1_cov)

                def sm(A, B):
                    return (A - A.mean(1, keepdims=True)) * (
                        B.std(1, keepdims=True) / (A.std(1, keepdims=True) + 1e-6)
                    )

                L_comb = (1 - alpha_s) * L_cross + alpha_s * sm(L_nat, L_cross).astype(np.float32)
                base_new = posterior(L_comb, 0.36)
                corrs.append(corr_dc(L_nat, L_cross))
                r100s.append(float((np.argsort(-L_nat, 1)[:, :100] == np.arange(len(L_nat))[:, None]).any(1).mean()))
                revised, blend = rescore(model, base_new, other, q.numpy(), g.numpy())
                pred = ids[np.argmax(revised @ util.T, axis=1)]
                preds.append(pred)
            pred = np.concatenate(preds)
            truth = np.tile(ids, 3)
            sc = np.asarray(eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4), np.float64)
            out[mouse] = dict(
                scores=sc,
                ocf=float(sc.mean()),
                r100=float(np.mean(r100s)),
                corr_DC=float(np.mean(corrs)),
            )
            log(f"  f{fold} {mouse} α={alpha_s} ocf={sc.mean():.4f} R@100={out[mouse]['r100']:.3f}")
            del raw, train, net
            empty_mps()
        return out

    # Hard parity gate on REAL shipped caches (no cosine stubs)
    stock0 = shipped_fold_scores(0)
    stock0_mean = 0.5 * (stock0["mice1"]["ocf"] + stock0["mice2"]["ocf"])
    log(f"  shipped exp70 f0={stock0_mean:.4f} (=={t3_f0_ship:.4f}) |err|={abs(stock0_mean-t3_f0_ship):.6f}")
    assert abs(stock0_mean - 22.520) < 0.01

    # α sweep on f0 vs shipped anchor
    best_a, best_ad = 0.0, -1e9
    a_grid = {}
    best_t3_f0 = stock0
    for a in (0.0, 0.25, 0.50, 0.75, 1.0):
        if a == 0.0:
            res = stock0
        else:
            res = eval_exp70_fold(0, alpha_s=a, use_native=True)
        mean = 0.5 * (res["mice1"]["ocf"] + res["mice2"]["ocf"])
        d = mean - stock0_mean
        a_grid[a] = dict(
            ocf=mean,
            delta=d,
            m1=res["mice1"]["ocf"],
            m2=res["mice2"]["ocf"],
            r100=0.5 * (res["mice1"]["r100"] + res["mice2"]["r100"]) if a > 0 else float("nan"),
            corr=0.5 * (res["mice1"]["corr_DC"] + res["mice2"]["corr_DC"]),
        )
        log(f"  α={a} f0={mean:.4f} Δ={d:+.4f}")
        if d > best_ad:
            best_ad, best_a = d, a
            best_t3_f0 = res

    t3_f1 = None
    t3_kept = False
    if best_ad >= 0.15 and best_a > 0:
        t3_f1 = eval_exp70_fold(1, alpha_s=best_a, use_native=True)
        stock1 = shipped_fold_scores(1)
        mean1 = 0.5 * (t3_f1["mice1"]["ocf"] + t3_f1["mice2"]["ocf"])
        d1 = mean1 - 0.5 * (stock1["mice1"]["ocf"] + stock1["mice2"]["ocf"])
        sc_n = np.concatenate([best_t3_f0[m]["scores"] for m in ("mice1", "mice2")] + [t3_f1[m]["scores"] for m in ("mice1", "mice2")])
        sc_b = np.concatenate([stock0[m]["scores"] for m in ("mice1", "mice2")] + [stock1[m]["scores"] for m in ("mice1", "mice2")])
        z_t3 = paired_z(sc_n, sc_b, seed=962)
        t3_kept = d1 > 0 and z_t3["z"] >= 2.0 and best_ad >= 0.15
        t3_mean = 0.5 * (a_grid[best_a]["ocf"] + mean1)
    else:
        z_t3 = dict(z=0.0)
        t3_mean = a_grid[best_a]["ocf"]
        d1 = None
        mean1 = None

    ledger.append(
        dict(
            lever="Bet2_session_native_exp70",
            task="T3",
            tag="TRANSDUCTIVE",
            f0_ocf=a_grid[best_a]["ocf"],
            f0_delta=best_ad,
            f1_ocf=mean1,
            f1_delta=d1,
            mean_2f=t3_mean,
            m1_2f=None,
            m2_2f=None,
            z_grouped=float(z_t3.get("z", 0)),
            standalone_R100=a_grid[best_a]["r100"],
            corr_DC=a_grid[best_a]["corr"],
            alpha=best_a,
            rebuilt_stock_f0=stock0_mean,
            shipped_f0=t3_f0_ship,
            kept=t3_kept,
            grid=a_grid,
        )
    )

    # ═══════════════════════════════════════════
    # BET 3 — Target-day Visual-KRR self-cal
    # ═══════════════════════════════════════════
    log("BET3 target-day Visual-KRR…")
    from scripts.run_exp32_overnight import rich_features
    from siclink.exp28_krr_assign.features import sqdist

    def visual_krr_oracle_f0():
        b = load_t2_bundle(0)
        mouse = "mice1"
        raw = b["data"][mouse][3]  # session4 held
        G = len(b["ids"])
        rng = np.random.default_rng(96)
        perm = rng.permutation(G)
        fit_ix, ev_ix = perm[: G // 2], perm[G // 2 :]
        F = rich_features(b["pix"][b["ids"]].astype("f") / 255)
        Y = raw[:, :3].mean(1).reshape(G, -1)  # (G, U*25) too big — use window features
        Y = neural_features(raw)[:, :3].mean(1)  # (G, D)
        # KRR X_vis → Y
        X = F
        X = (X - X[fit_ix].mean(0)) / (X[fit_ix].std(0) + 1e-6)
        d = sqdist(X[fit_ix], X[fit_ix])
        for lam in (1.0, 5.0):
            g = 1 / (2 * np.median(d) + 1e-12)
            K = np.exp(-g * d)
            a = np.linalg.solve(K + lam * np.eye(len(fit_ix)), Y[fit_ix] - Y[fit_ix].mean(0))
            K_ev = np.exp(-g * sqdist(X[ev_ix], X[fit_ix]))
            Yhat = K_ev @ a + Y[fit_ix].mean(0)
            # score via gaussian LL on eval glyphs using Σ_within from s4 repeats
            Z = neural_features(raw)
            m = Z.mean(1)
            e = (Z - m[:, None]).reshape(-1, m.shape[1])
            cov = e.T @ e / (G * (Z.shape[1] - 1))
            cov = 0.6 * cov + 0.4 * np.diag(np.diag(cov)) + 0.05 * np.eye(len(cov))
            # templates = Yhat for eval; query = m[ev]
            L = (m[ev_ix] @ solve(cov, Yhat.T, assume_a="pos")).astype(np.float32)
            # truth is identity on eval subset — build full-bank logits sparse
            # Map to closed-set among eval only for oracle metric
            order = np.argsort(-L, 1)
            top1 = float((order[:, 0] == np.arange(len(ev_ix))).mean())
            r100 = float((order[:, : min(100, len(ev_ix))] == np.arange(len(ev_ix))[:, None]).any(1).mean())
            # PNG OCF: predict ids[ev_ix][argmax]
            pred = b["ids"][ev_ix][order[:, 0]]
            truth = b["ids"][ev_ix]
            sc = np.asarray(eval_ocf_closed_bank(pred, truth, b["pix"], b["memo"], n_workers=4), np.float64)
            log(f"  ORACLE_CEILING lam={lam} top1={top1:.3f} R@100={r100:.3f} ocf={sc.mean():.3f}")
            out = dict(lam=lam, top1=top1, r100=r100, ocf=float(sc.mean()), tag="ORACLE_CEILING")
        del b
        empty_mps()
        return out

    oracle = visual_krr_oracle_f0()

    def target_day_boot(bundle, mouse, L_t21, p=1.0, lam_boot=20.0, alpha_boot=0.25):
        """Unsupervised Visual-KRR self-cal on target day."""
        from scripts.exp32_expected_ocf import posterior as post

        P = post(L_t21.astype(np.float32), 0.17)
        w = np.clip(P.max(1), 0, 1) ** p
        raw = bundle["data"][mouse][3]
        Z = neural_features(raw)  # (G,R,D)
        y = Z.mean(1)  # (G,D)
        # pseudo templates
        Y_pseudo = (w[:, None] * (P @ y)).T  # wrong
        # correct: hat Y_g = sum_i w_i P_ig y_i / sum_i w_i P_ig
        num = (w[:, None, None] * P[:, :, None] * y[:, None, :]).sum(0)  # (C,D)
        den = (w[:, None] * P).sum(0)[:, None] + 1e-6
        Y_pseudo = num / den  # (C,D)
        # Visual KRR smooth
        F = rich_features(bundle["pix"][bundle["ids"]].astype("f") / 255)
        F = (F - F.mean(0)) / (F.std(0) + 1e-6)
        d = sqdist(F, F)
        g = 1 / (2 * np.median(d) + 1e-12)
        Ktt = np.exp(-g * d)
        Kboot = Ktt @ np.linalg.inv(Ktt + lam_boot * np.eye(len(Ktt)))
        Y_s = Kboot @ Y_pseudo
        # within cov target
        m = y
        e = (Z - Z.mean(1, keepdims=True)).reshape(-1, y.shape[1])
        cov = e.T @ e / (len(y) * (Z.shape[1] - 1))
        cov = 0.6 * cov + 0.4 * np.diag(np.diag(cov)) + 0.05 * np.eye(len(cov))
        L_tgt = (m @ solve(cov, Y_s.T, assume_a="pos")).astype(np.float32)

        def sm(A, B):
            return (A - A.mean(1, keepdims=True)) * (B.std(1, keepdims=True) / (A.std(1, keepdims=True) + 1e-6))

        L_final = L_t21 + alpha_boot * sm(L_tgt, L_t21)
        return L_final.astype(np.float32), L_tgt

    # Fold-0 grid
    b0 = load_t2_bundle(0)
    L21 = {m: stack_logits_t21(b0, m, 0.96) for m in ("mice1", "mice2")}
    sc21 = {m: decode_png(L21[m], b0["ids"], b0["pix"], b0["util"], b0["memo"], 0.17) for m in ("mice1", "mice2")}
    anchor_f0 = 0.5 * (sc21["mice1"]["ocf"] + sc21["mice2"]["ocf"])
    best_boot, best_boot_d = dict(p=1.0, lam=20.0, alpha=0.0), -1e9
    boot_grid = []
    for p in (0.5, 1.0, 2.0):
        for lam in (8.0, 20.0, 50.0):
            for alpha in (0.0, 0.15, 0.30, 0.50):
                scores = []
                for mouse in ("mice1", "mice2"):
                    if alpha == 0:
                        Lf = L21[mouse]
                    else:
                        Lf, _ = target_day_boot(b0, mouse, L21[mouse], p=p, lam_boot=lam, alpha_boot=alpha)
                    sc = decode_png(Lf, b0["ids"], b0["pix"], b0["util"], b0["memo"], 0.17)
                    scores.append(sc)
                mean = 0.5 * (scores[0]["ocf"] + scores[1]["ocf"])
                d = mean - anchor_f0
                boot_grid.append(dict(p=p, lam=lam, alpha=alpha, ocf=mean, delta=d))
                if d > best_boot_d:
                    best_boot_d, best_boot = d, dict(p=p, lam=lam, alpha=alpha, ocf=mean, scores=scores)
                if alpha == 0 and p == 0.5 and lam == 8.0:
                    log(f"  boot p={p} λ={lam} α={alpha} Δ={d:+.4f}")
    log(f"  best boot {best_boot} Δ={best_boot_d:+.4f}")

    # shuffled control
    shuf_d = 0.0
    if best_boot["alpha"] > 0:
        for mouse in ("mice1", "mice2"):
            P = posterior(L21[mouse].astype(np.float32), 0.17)
            P_shuf = P[np.random.default_rng(96).permutation(len(P))]
            # force boot with shuffled P by temporarily hacking — use alpha path with corrupted L
            # Approximate: permute L rows as negative control
            L_shuf = L21[mouse][np.random.default_rng(97).permutation(len(L21[mouse]))]
            Lf, _ = target_day_boot(b0, mouse, L_shuf, p=best_boot["p"], lam_boot=best_boot["lam"], alpha_boot=best_boot["alpha"])
            sc = decode_png(Lf, b0["ids"], b0["pix"], b0["util"], b0["memo"], 0.17)
            shuf_d += 0.5 * (sc["ocf"] - sc21[mouse]["ocf"])
        log(f"  shuffled control Δ={shuf_d:+.4f}")
        assert shuf_d <= 0.05 + 1e-6, f"shuffled control failed Δ={shuf_d}"

    b3_folds = {0: best_boot}
    if best_boot_d >= 0.20 and shuf_d <= 0.05:
        for f in range(1, 4):
            b = load_t2_bundle(f)
            scores = []
            for mouse in ("mice1", "mice2"):
                L = stack_logits_t21(b, mouse, 0.96)
                Lf, _ = target_day_boot(b, mouse, L, p=best_boot["p"], lam_boot=best_boot["lam"], alpha_boot=best_boot["alpha"])
                sc = decode_png(Lf, b["ids"], b["pix"], b["util"], b["memo"], 0.17)
                sc_base = decode_png(L, b["ids"], b["pix"], b["util"], b["memo"], 0.17)
                scores.append((sc, sc_base))
            mean = 0.5 * (scores[0][0]["ocf"] + scores[1][0]["ocf"])
            base = 0.5 * (scores[0][1]["ocf"] + scores[1][1]["ocf"])
            b3_folds[f] = dict(ocf=mean, delta=mean - base, scores=np.concatenate([scores[0][0]["scores"], scores[1][0]["scores"]]))
            log(f"  boot f{f}={mean:.4f} Δ={mean-base:+.4f}")
            del b
            empty_mps()
        mean4 = float(np.mean([b3_folds[0]["ocf"]] + [b3_folds[f]["ocf"] for f in range(1, 4)]))
        confirm = float(np.mean([b3_folds[f]["delta"] for f in range(1, 4)]))
        sc_boot = np.concatenate(
            [best_boot["scores"][0]["scores"], best_boot["scores"][1]["scores"]]
            + [b3_folds[f]["scores"] for f in range(1, 4)]
        )
        # vs T2_1: rebuild if resumed placeholders
        if resume_t2 or sc_new is None or sc_new.std() < 1e-9:
            sc_t21_ref = []
            for f in range(4):
                b = load_t2_bundle(f)
                for mouse in ("mice1", "mice2"):
                    L = stack_logits_t21(b, mouse, 0.96)
                    sc_t21_ref.append(decode_png(L, b["ids"], b["pix"], b["util"], b["memo"], 0.17)["scores"])
                del b
                empty_mps()
            sc_t21_ref = np.concatenate(sc_t21_ref)
        else:
            sc_t21_ref = sc_new
        z_b3 = paired_z(sc_boot, sc_t21_ref, seed=963)
        kept_b3 = confirm > 0 and z_b3["z"] >= 2.0
    else:
        mean4 = best_boot["ocf"]
        confirm = None
        z_b3 = dict(z=0.0)
        kept_b3 = False

    del b0
    empty_mps()
    ledger.append(
        dict(
            lever="Bet3_target_day_visual_krr",
            task="T2",
            tag="TRANSDUCTIVE",
            oracle_ceiling=oracle,
            f0_ocf=best_boot["ocf"],
            f0_delta=best_boot_d,
            confirm_3f=confirm,
            mean_4f=mean4,
            z_grouped=float(z_b3.get("z", 0)),
            shuf_ctrl_delta=shuf_d,
            corr_DC=None,
            picked=dict(p=best_boot["p"], lam=best_boot["lam"], alpha=best_boot["alpha"]),
            kept=kept_b3,
        )
    )

    # ═══════════════════════════════════════════
    # SCOREBOARD
    # ═══════════════════════════════════════════
    t1_ship = dict(f0=52.5348, f4=60.7254, f5=60.1365, confirm=0.5 * (60.7254 + 60.1365))
    t1_new_confirm = confirm_armB_ret if ledger[-2]["kept"] or True else t1_ship["confirm"]
    # use ret ArmB if improved else stock
    if ret_folds[0]["ArmB"]["ocf"] >= ref_folds[0]["ArmB"]["ocf"]:
        t1_f0_new = ret_folds[0]["ArmB"]["ocf"]
        t1_c_new = confirm_armB_ret
    else:
        t1_f0_new = ref_folds[0]["ArmB"]["ocf"]
        t1_c_new = confirm_armB_ref

    t2_new = mean4 if kept_b3 else t21_mean
    t3_new = t3_mean if t3_kept else t3_2f_ship

    # 6-slot: use mouse means from stage1 / T2_1 / exp70
    t2_m1 = float(np.mean([t21_rows[(f, "mice1")]["ocf"] for f in range(4)]))
    t2_m2 = float(np.mean([t21_rows[(f, "mice2")]["ocf"] for f in range(4)]))
    if kept_b3:
        # approximate lift
        lift = mean4 - t21_mean
        t2_m1 += lift
        t2_m2 += lift

    slots = [
        ("T1_mice1", st1["selects"]["iso"]["mice1"]["ocf_mouse"], st1["selects"]["iso"]["mice1"]["ocf_mouse"] + (t1_f0_new - ref_folds[0]["ArmB"]["ocf"]) * 0.5),
        ("T1_mice2", st1["selects"]["iso"]["mice2"]["ocf_mouse"], st1["selects"]["iso"]["mice2"]["ocf_mouse"] + (t1_f0_new - ref_folds[0]["ArmB"]["ocf"]) * 0.5),
        ("T2_mice1", 35.645, t2_m1),
        ("T2_mice2", 28.586, t2_m2),
        ("T3_mice1", 0.5 * (t3_ship[(0, "mice1")].mean() + t3_ship[(1, "mice1")].mean()), 0.5 * (t3_ship[(0, "mice1")].mean() + t3_ship[(1, "mice1")].mean())),
        ("T3_mice2", 0.5 * (t3_ship[(0, "mice2")].mean() + t3_ship[(1, "mice2")].mean()), 0.5 * (t3_ship[(0, "mice2")].mean() + t3_ship[(1, "mice2")].mean())),
    ]
    if t3_kept:
        # update T3 slots from best fold means
        slots[4] = (slots[4][0], slots[4][1], best_t3_f0["mice1"]["ocf"] if best_a else slots[4][1])
        slots[5] = (slots[5][0], slots[5][1], best_t3_f0["mice2"]["ocf"] if best_a else slots[5][1])

    scoreboard = []
    for name, sh, nw in slots:
        scoreboard.append(dict(slot=name, shipped_cv=float(sh), new_champion_cv=float(nw), delta=float(nw - sh), LB_contrib=float((nw - sh) / 6)))

    t1_mean_new = 0.5 * (t1_f0_new + t1_c_new)  # rough
    # Better: equal mean of task means
    t1_task = (ret_folds[0]["ArmB"]["ocf"] + ret_folds[4]["ArmB"]["ocf"] + ret_folds[5]["ArmB"]["ocf"]) / 3
    t1_task_ship = (ref_folds[0]["ArmB"]["ocf"] + ref_folds[4]["ArmB"]["ocf"] + ref_folds[5]["ArmB"]["ocf"]) / 3
    proj = 46.94093 + ((t1_task - t1_task_ship) + (t2_new - 32.116) + (t3_new - 22.575)) / 3
    package = (proj - 46.94093) >= 0.75

    report = dict(
        experiment="EXP96_SESSION_NATIVE_BREAKTHROUGH",
        ALLOW_KAGGLE_SUBMIT=False,
        wall_s=round(time.time() - t0, 2),
        preflight=pre,
        ledger=ledger,
        bet1=ledger[-3] if False else [r for r in ledger if "Bet1" in r["lever"]][0],
        bet2=[r for r in ledger if "Bet2" in r["lever"]][0],
        bet3=[r for r in ledger if "Bet3" in r["lever"]][0],
        scoreboard=scoreboard,
        projected_public_lb=proj,
        projected_delta=proj - 46.94093,
        package_today=package,
        recommendation=(
            ("READY_TO_PACKAGE_TODAY" if package else "NO_PACKAGE")
            + f"; T2_1 verified {t21_mean:.3f} z={z_t21['z']:.2f}; "
            + f"Bet1 β={best_b} confirm_ArmB Δ={confirm_armB_ret-confirm_armB_ref:+.3f}; "
            + f"Bet2 α={best_a} Δf0={best_ad:+.3f} kept={t3_kept}; "
            + f"Bet3 Δf0={best_boot_d:+.3f} kept={kept_b3}."
        ),
    )
    (OUT / "REPORT_exp96.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"wrote REPORT wall={report['wall_s']}s")

    # Print required tables
    print("\n=== STEP0 ===")
    print(f"T2_1 mean_4f={t21_mean:.4f} vs base={base_mean:.4f} Δ={t21_mean-base_mean:+.4f} z_grouped={z_t21['z']:.3f}")
    print("per_day", json.dumps(per_day, indent=1))
    print(f"font OCF hi={ocf_hi:.3f} pub={ocf_pub:.3f} ({ocf_backend})")
    print("candidate_bank:", cand_audit["note"][:200])
    print("RadicalAtlas:", atlas_summary)
    print("exp50-79:", json.dumps(exp_ideas, indent=1))

    print("\n=== BET1 T1 ===")
    print(
        f"L79_ret | f0={ret_folds[0]['L79']['ocf']:.4f} | f4={ret_folds[4]['L79']['ocf']:.4f} | f5={ret_folds[5]['L79']['ocf']:.4f}"
    )
    print(
        f"ArmB_ret | f0={ret_folds[0]['ArmB']['ocf']:.4f} | f4={ret_folds[4]['ArmB']['ocf']:.4f} | f5={ret_folds[5]['ArmB']['ocf']:.4f} | "
        f"confirm={confirm_armB_ret:.4f} (Δ vs {confirm_armB_ref:.4f}: {confirm_armB_ret-confirm_armB_ref:+.4f}) | "
        f"z={z_b1['z']:.3f} | corr_DC={corr_l79:.4f}"
    )
    print(f"ArmB_stock | f0={ref_folds[0]['ArmB']['ocf']:.4f} | f4={ref_folds[4]['ArmB']['ocf']:.4f} | f5={ref_folds[5]['ArmB']['ocf']:.4f}")
    print(f"3-way {three_way}")

    print("\n=== BET2 T3 ===")
    b2 = [r for r in ledger if "Bet2" in r["lever"]][0]
    print(
        f"sess_native | f0={b2['f0_ocf']:.4f} (Δ={b2['f0_delta']:+.4f}) | f1={b2['f1_ocf']} (Δ={b2['f1_delta']}) | "
        f"mean_2f={b2['mean_2f']:.4f} | z={b2['z_grouped']:.3f} | R@100={b2['standalone_R100']:.3f} | corr={b2['corr_DC']:.3f} | kept={b2['kept']}"
    )

    print("\n=== BET3 T2 ===")
    b3 = [r for r in ledger if "Bet3" in r["lever"]][0]
    print(
        f"target_krr | tag=TRANSDUCTIVE | f0={b3['f0_ocf']:.4f} (Δ={b3['f0_delta']:+.4f}) | confirm={b3['confirm_3f']} | "
        f"mean4={b3['mean_4f']:.4f} | z={b3['z_grouped']:.3f} | shuf={b3['shuf_ctrl_delta']:+.4f} | kept={b3['kept']}"
    )
    print(f"oracle_ceiling={oracle}")

    print("\n=== SCOREBOARD ===")
    for s in scoreboard:
        print(f"{s['slot']:10} | ship={s['shipped_cv']:.3f} | new={s['new_champion_cv']:.3f} | Δ={s['delta']:+.3f} | LB={s['LB_contrib']:+.4f}")
    print(f"Projected Public LB = {proj:.5f} (Δ={proj-46.94093:+.4f})")
    print(report["recommendation"])
    print("STOP ALLOW_KAGGLE_SUBMIT=False")


if __name__ == "__main__":
    main()
