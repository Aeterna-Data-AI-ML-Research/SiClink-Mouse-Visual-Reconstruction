"""Temperature attribution, seed checks, and nested Task 2 permutation evaluation."""

import json
from collections import defaultdict
from itertools import product

import numpy as np
import torch

from siclink.innovative1.arm_a import OUT, Scores, atomic_json
from siclink.innovative1.baselines import CACHE, ROOT, RUNS, Block, ClosedFold, MICE, exp85, read_recording
from siclink.innovative1.permutation import bethe, fractional, scaled_logits, sinkhorn, support
from siclink.innovative1.sprint_matching import sample
from siclink.paired_gate import paired_sample_bootstrap_z


TEMPS = (.50, .70, .85, 1.0, 1.15, 1.35, 1.60)
WEIGHTS = (0.0, .25, .5, .75, 1.0)
BASE = ("base", 1.0, 0.0, 0.0)
OPT = "Control_Sinkhorn_OptTau"


def options(arm, subset):
    return [(arm, *params) for params in subset]


def temperature_grid():
    return options(OPT, [(s, 0.0, 0.0) for s in TEMPS])


def mixture_grid(s, scale_values):
    return options("gumbel_blend", product((s,), scale_values, WEIGHTS))


def marginal_blocks(block, specs, tau, seed, draws=64, incumbent=None):
    logits = torch.as_tensor(block.values, dtype=torch.float32, device="cuda")
    a = scaled_logits(logits, tau)
    if incumbent is None:
        incumbent = block.incumbent(tau)
    spectra = {}

    def balanced(s):
        if s not in spectra:
            spectra[s] = sinkhorn(a/s)
        return spectra[s]

    graph = support(a, 64) if any(arm == "bethe_bp" for arm, s, g, w in specs) else None
    matching = defaultdict(list)
    for spec in specs:
        arm, s, g, w = spec
        if spec == BASE or s == 0:
            yield spec, torch.as_tensor(incumbent, device="cuda")
        elif arm == OPT or (arm == "gumbel_blend" and w == 0):
            yield spec, balanced(s)
        elif arm == "fractional_bethe":
            yield spec, fractional(a/s, g)
        elif arm == "bethe_bp":
            yield spec, bethe(a/s, graph)
        else:
            matching[round(s*g, 10)].append(spec)
    for strength, draws_p in sample(a, sorted(matching), seed, draws, dense_threads=len(a) == 340):
        p = torch.as_tensor(draws_p, device="cuda")
        for spec in matching[strength]:
            arm, s, _, w = spec
            yield spec, ((1-w)*balanced(s)+w*p if arm == "gumbel_blend" else p)


def rows_for(blocks, scorer, specs, tau, seed, draws=64):
    by_spec = defaultdict(lambda: defaultdict(list))
    for i, block in enumerate(blocks):
        incumbent = block.incumbent(tau)
        exact_choice = (incumbent @ scorer.utility.cpu().numpy().T).argmax(1)
        for spec, values in marginal_blocks(block, specs, tau, seed+i, draws, incumbent):
            row = scorer.evaluate(values, block.truth, exact_choice if spec == BASE or spec[1] == 0 else None)
            by_spec[spec][block.mouse].append(row)
    return {spec: {mouse: np.mean(stats, axis=0) for mouse, stats in mice.items()}
            for spec, mice in by_spec.items()}


def average(mice):
    return np.mean(list(mice.values()), axis=0)


def describe(rows, control=BASE, opt=None, seed=3940):
    ref = average(rows[control])
    adjusted = average(rows[opt]) if opt else None
    result = {}
    for spec, mice in rows.items():
        metric = average(mice)
        row = {"settings": spec, "ocf": float(metric[0].mean()), "nll": float(metric[1].mean()),
               "top1": float(metric[2].mean()), "recall100": float(metric[3].mean()),
               "mice": {mouse: {"ocf": float(v[0].mean()), "nll": float(v[1].mean())} for mouse, v in mice.items()},
               "vs_base": paired_sample_bootstrap_z(metric[0], ref[0], seed=seed)}
        if adjusted is not None:
            row["vs_opt_tau"] = paired_sample_bootstrap_z(metric[0], adjusted[0], seed=seed)
        result[spec[0]] = row
    return result


def highest(rows, name):
    return max((key for key in rows if key[0] == name), key=lambda key: float(average(rows[key])[0].mean()))


def pooled(blocks, count, seed):
    rng = np.random.default_rng(seed)
    result = []
    for i in range(0, len(blocks), count):
        group = blocks[i:i+count]
        assert len({b.mouse for b in group}) == 1
        ids = rng.permutation(340)
        probs = np.mean([b.values[np.argsort(b.truth)] for b in group], axis=0)
        result.append(Block(probs[ids], ids, mouse=group[0].mouse))
    return result


def public_scores(settings, opt):
    from siclink.exp84_forward_v1_twin.v4_data import window_counts
    from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
    from siclink.exp84_forward_v1_twin.v4_train import predict_rates_bag
    from scripts.run_exp85_refit2748 import fuse_iso, load_v4_models, scale_L84_per_block_dc, task1_block_order
    cache = CACHE / "exp85_refit2748"
    with np.load(cache / "public_L79_R20.npz", allow_pickle=False) as z:
        stored = {key: z[key] for key in ("logits", "util", "msi")}
    l79 = [np.load(cache / f"public_L79_R10{a}.npy", allow_pickle=False) for a in "ab"] + [stored["logits"]]
    models, _ = load_v4_models({"mice1": 134, "mice2": 78}, {"mice1": 4, "mice2": 4})
    g16 = np.load(cache / "g16_pub_hires.npy", allow_pickle=False)
    with np.load(CACHE / "exp85_stage1/rel_v4_power05.npz", allow_pickle=False) as z:
        rel = {m: z[m] for m in MICE}
    archive = json.loads((RUNS / "exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    alphas = {m: archive["selects"]["iso"][m]["alpha"] for m in MICE}
    twin = [[], [], []]
    for meta in task1_block_order(ROOT):
        m, session = meta["mouse"], meta["si"]
        rates = predict_rates_bag(models, g16, m, session, torch.device("cuda"))
        raw, _ = read_recording(ROOT, meta["entry"])
        assert raw.shape[:2] == (340, 20)
        for k, sl in enumerate((slice(0, 10), slice(10, 20), slice(0, 20))):
            twin[k].append(gain_invariant_poisson_ll_np(window_counts(raw[:, sl].mean(1)), rates, rel[m]))
    report = defaultdict(dict)
    utility = torch.as_tensor(stored["util"], dtype=torch.float32, device="cuda")
    choices = defaultdict(list)
    for k, values in enumerate(l79):
        combined = fuse_iso(values, scale_L84_per_block_dc(np.stack(twin[k]), values), alphas, stored["msi"])
        for i, v in enumerate(combined):
            pair = Block(v, np.arange(340), mouse=MICE[int(stored["msi"][i, 0])])
            for spec, pm in marginal_blocks(pair, [BASE, opt, *settings], .22, 23800+10*k+i):
                actual = (pair.incumbent(.22) @ stored["util"].T).argmax(1) if spec == BASE else (pm @ utility.T).argmax(1).cpu().numpy()
                choices[spec, pair.mouse, k].append(actual)
    for spec in [BASE, opt, *settings]:
        for mouse in MICE:
            a, b, c = [np.stack(choices[spec, mouse, k]) for k in range(3)]
            report[spec[0]][mouse] = {"agreement_10v10": float((a == b).mean()),
                "unique_r20": int(len(np.unique(c))), "unique_r20_by_day": [int(len(np.unique(row))) for row in c]}
    return report


def task1():
    path = OUT / "INN1_A_t1_audit.json"
    result = json.loads(path.read_text()) if path.exists() else {
        "stage": "t1", "r4": {}, "seeds": {}, "r16": {}, "tag": "TRANSDUCTIVE", "ALLOW_KAGGLE_SUBMIT": False
    }
    previous = json.loads((OUT / "INN1_A_checkpoint.json").read_text())["task1_frozen"]
    fixed = [("fractional_bethe", *previous["fractional"], 0.0), ("bethe_bp", *previous["bethe"], 0.0),
             ("gumbel_only", *previous["gumbel"], 1.0)]
    blend_s, blend_scale = previous["gumbel_blend"]
    splits = {}
    for f in (0, 4, 5):
        blocks, util, pix, gt, expected = exp85(f)
        splits[f] = blocks, Scores(util, pix, gt)
        if str(f) in result["r4"]:
            continue
        scorer = splits[f][1]
        if f == 0:
            grid = rows_for(blocks, scorer, [BASE, *temperature_grid(), *fixed, *mixture_grid(blend_s, (blend_scale,))], .22, 1030)
            opt = highest(grid, OPT)
            chosen = highest(grid, "gumbel_blend")
            result["frozen_opt"] = opt
            result["frozen_blend"] = chosen
            present = [BASE, opt, *fixed, chosen]
            rows = {v: grid[v] for v in present}
        else:
            opt = tuple(result["frozen_opt"])
            chosen = tuple(result["frozen_blend"])
            rows = rows_for(blocks, scorer, [BASE, opt, *fixed, chosen], .22, 1300+f)
        if abs(float(average(rows[BASE])[0].mean())-expected) >= .001:
            raise ValueError(f"Task 1 fold {f} lock parity failed")
        result["r4"][str(f)] = describe(rows, opt=opt, seed=1030+f)
        atomic_json(path, result)
        print(f"Checkpoint T1 attribution f{f}", flush=True)
    opt = tuple(result["frozen_opt"])
    locked = tuple(result["frozen_blend"])
    if "r8_choice" not in result:
        b0, s0 = splits[0]
        grid = rows_for(pooled(b0, 2, 3408), s0, [BASE, opt, *mixture_grid(blend_s, (.5, 1.0, 1.5))], .22, 1310)
        result["r8_choice"] = highest(grid, "gumbel_blend")
        result["pool_alignment"] = "Oracle-aligned evaluation diagnostic; real cross-session correspondences are not assumed available."
        atomic_json(path, result)
    for f in (4, 5):
        blocks, scorer = splits[f]
        if str(f) not in result["seeds"]:
            sizes = {}
            for k in (64, 128):
                values = []
                for seed in (411, 773, 1241):
                    rows = rows_for(blocks, scorer, [locked], .22, seed, draws=k)
                    values.append(float(average(rows[locked])[0].mean()))
                sizes[str(k)] = {"ocf": values, "sd": float(np.std(values, ddof=1))}
            result["seeds"][str(f)] = sizes
            atomic_json(path, result)
        if str(f) not in result["r16"]:
            both = pooled(blocks, 4, 3416+f)
            res = {}
            for name, chosen in (("f0_frozen", locked), ("r8_calibrated", tuple(result["r8_choice"]))):
                rows = rows_for(both, scorer, [BASE, opt, chosen], .22, 3420+f)
                res[name] = describe(rows, opt=opt, seed=3440+f)
            result["r16"][str(f)] = res
            atomic_json(path, result)
    if "public" not in result:
        result["public"] = public_scores([*fixed, locked], opt)
    result["status"] = "completed"
    atomic_json(path, result)


def task2():
    path = OUT / "INN1_A_t2_checkpoint.json"
    report = json.loads(path.read_text()) if path.exists() else {
        "stage": "t2", "tag": "TRANSDUCTIVE", "folds": {}, "ALLOW_KAGGLE_SUBMIT": False
    }
    specs = [BASE, *temperature_grid(),
             *options("fractional_bethe", product((.85,1.,1.15,1.35), (0.,-.2,-.35,-.5,-.65), (0.,))),
             *options("bethe_bp", product((.85,1.,1.15,1.35), (0.,), (0.,))),
             *options("gumbel_only", product((.85,1.,1.15,1.35), (.5,1.), (1.,))),
             *options("gumbel_blend", product((.85,1.,1.15,1.35), (.5,1.), (0.,.25,.5,.75,1.)))]
    pairs_path = OUT / "INN1_A_t2_pairs.json"
    pairs_by_fold = json.loads(pairs_path.read_text()) if pairs_path.exists() else {}
    for f in range(4):
        if str(f) in report["folds"]:
            existing = report["folds"][str(f)]
            if f == 0 and max(r["vs_base"]["delta_mean"] for r in existing.values()) < .15:
                break
            continue
        fold = ClosedFold(f)
        scorer = Scores(fold.utility2, fold.pixels, fold.pixels)
        outer = list(fold.t2(False))
        base = rows_for(outer, scorer, [BASE], .20, 2800+f)
        expected = json.loads((RUNS / "exp76_supervised_match" / f"t2_f{f}.json").read_text())["ocf"]
        if abs(average(base[BASE])[0].mean() - expected) >= .001:
            raise ValueError(f"Task 2 fold {f} lock parity failed")
        inner_path = OUT / f"INN1_A_t2_nested_f{f}.json"
        inner_log = json.loads(inner_path.read_text()) if inner_path.exists() else {"blocks": []}
        if "selected" in inner_log:
            keys = [tuple(v) for v in inner_log["selected"]]
        else:
            done = len(inner_log["blocks"])
            for i, block in enumerate(fold.t2(True, skip=done), done):
                inner = rows_for([block], scorer, specs, .20, 3860+f+i)
                inner_log["blocks"].append({"mouse":block.mouse, "day":block.day,
                    "ocf":[[key, float(average(inner[key])[0].mean())] for key in specs]})
                atomic_json(inner_path, inner_log)
                print(f"Checkpoint T2 f{f} LODO {i+1}/6", flush=True)
            assert len(inner_log["blocks"]) == 6
            keys = [BASE]
            points = defaultdict(list)
            for block in inner_log["blocks"]:
                for key, ocf in block["ocf"]:
                    points[tuple(key)].append(ocf)
            for arm in (OPT, "fractional_bethe", "bethe_bp", "gumbel_only", "gumbel_blend"):
                candidate = max((key for key in points if key[0] == arm), key=lambda key: np.mean(points[key]))
                keys.append(candidate if np.mean(points[candidate]) > np.mean(points[BASE]) else (arm, 0., 0., 0.))
            inner_log["selected"] = keys
            atomic_json(inner_path, inner_log)
        rows = rows_for(outer, scorer, keys, .20, 4850+f)
        metrics = describe(rows, opt=keys[1], seed=1380+f)
        base_values = average(rows[BASE])[0]
        opt_values = average(rows[keys[1]])[0]
        pairs_by_fold[str(f)] = {"ids": fold.ids.tolist(),
            "base": {key[0]: (average(v)[0]-base_values).tolist() for key,v in rows.items()},
            "opt": {key[0]: (average(v)[0]-opt_values).tolist() for key,v in rows.items()}}
        atomic_json(pairs_path, pairs_by_fold)
        report["folds"][str(f)] = metrics
        atomic_json(path, report)
        print(f"Checkpoint T2 f{f}", flush=True)
        if f == 0 and max(r["vs_base"]["delta_mean"] for r in metrics.values()) < .15:
            break
    report["status"] = "completed" if len(report["folds"]) == 4 else "fold0_fast_fail"
    if len(report["folds"]) == len(pairs_by_fold) == 4:
        report["four_fold"] = {}
        for arm in report["folds"]["0"]:
            chosen = [row[arm] for row in report["folds"].values()]
            pooled = {}
            for ref in ("base", "opt"):
                by_glyph = defaultdict(list)
                for data in pairs_by_fold.values():
                    for glyph, delta in zip(data["ids"], data[ref][arm]):
                        by_glyph[glyph].append(delta)
                deltas = np.array([np.mean(a) for a in by_glyph.values()])
                pooled[ref] = paired_sample_bootstrap_z(deltas, np.zeros_like(deltas), seed=7720)
            report["four_fold"][arm] = {"ocf":float(np.mean([v["ocf"] for v in chosen])),
                "mice":{m:float(np.mean([v["mice"][m]["ocf"] for v in chosen])) for m in MICE},
                "vs_base":pooled["base"],"vs_opt_tau":pooled["opt"]}
    atomic_json(path, report)


if __name__ == "__main__":
    import sys
    torch.set_num_threads(4)
    {"t1": task1, "t2": task2}[sys.argv[1]]()
