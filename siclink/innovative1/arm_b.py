"""High-resolution retinal shift audit and micro-shift template marginalization."""

import itertools
import json

import numpy as np
import torch

from siclink.exp84_forward_v1_twin.v4_data import build_glyph16
from siclink.innovative1.arm_a import OUT, Scores, atomic_json
from siclink.innovative1.baselines import ClosedFold, MICE, catalog_data, recording
from siclink.innovative1.permutation import sinkhorn, scaled_logits
from siclink.paired_gate import paired_sample_bootstrap_z


NINE = [(x, y) for x, y in itertools.product((-2, 0, 2), repeat=2)]
GRID = [(x, y) for x, y in itertools.product(range(-4, 5), repeat=2)]
CENTER = NINE.index((0, 0))


def shift(g, dx, dy):
    y1, y2 = max(0, dy), g.shape[-2] + min(0, dy)
    x1, x2 = max(0, dx), g.shape[-1] + min(0, dx)
    result = torch.zeros_like(g)
    result[..., y1:y2, x1:x2] = g[..., y1-dy:y2-dy, x1-dx:x2-dx]
    return result


def correlation(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return float((a*b).sum() / (a.norm()*b.norm()).clamp_min(1e-8))


def encoder(bank, source_ids, targets, shifts, responses):
    base = bank[source_ids]
    mean = base.mean((0, 2, 3), keepdim=True)
    std = base.std((0, 2, 3), keepdim=True).clamp_min(1e-5)
    x = ((base - mean)/std).flatten(1).contiguous()
    gram = (x @ x.T) / x.shape[1]
    eye = torch.eye(len(x), device="cuda")
    y = responses - responses.mean(0, keepdim=True)
    coefficients = x.T @ torch.linalg.solve(gram + 0.10*eye, y) / x.shape[1]
    for dx, dy in shifts:
        query = ((shift(bank[targets], dx, dy) - mean)/std).flatten(1)
        yield (query @ coefficients + responses.mean(0, keepdim=True)).clamp_min(0.005)


def audit(bank, source, held):
    responses = {
        mouse: [torch.as_tensor(recording(mouse, f"session{s}")[:, :, :, 4:23].sum(-1),
                                device="cuda", dtype=torch.float32) for s in range(1, 5)]
        for mouse in MICE
    }
    # Positive control has known image translations and independent repeat-half noise.
    direction = torch.Generator(device="cuda").manual_seed(1270)
    ink = bank[held, :1]
    readout = torch.randn(ink[0].numel(), 64, generator=direction, device="cuda")
    x0 = bank[source, :1].flatten(1)
    synthetic_source = x0 @ readout
    true_raw = shift(ink, 2, -2).flatten(1) @ readout
    # A large positive background maintains the positive-rate convention.
    synthetic_source = synthetic_source + 400
    true_raw = true_raw + 400
    synth_grid = [correlation(p, true_raw) for p in encoder(bank[:, :1], source, held, GRID, synthetic_source)]
    best = int(np.argmax(synth_grid))
    gain = float(synth_grid[best] - synth_grid[GRID.index((0, 0))])
    positive = {"recovered": GRID[best], "delta_r": gain, "passed": GRID[best] == (2, -2) and gain > .02}
    rows = []
    if not positive["passed"]:
        return positive, rows
    for mouse, days in responses.items():
        for start in range(3):
            predicted = list(encoder(bank, source, held, GRID, days[start][source].mean(1)))
            for end in range(start+1, 4):
                target = days[end][held].mean(1)
                scores = [correlation(p, target) for p in predicted]
                best = int(np.argmax(scores))
                zero = float(scores[GRID.index((0, 0))])
                rows.append({"mouse": mouse, "pair": [start+1, end+1], "best_shift": GRID[best],
                             "r_zero": zero, "r_best": float(scores[best]), "delta_r": float(scores[best]-zero)})
    return positive, rows


def logits(counts, templates):
    a = counts / counts.sum(1, keepdim=True).clamp_min(1)
    b = templates.clamp_min(.005)
    b = b / b.sum(1, keepdim=True)
    return a @ b.log().T * counts.sum(1, keepdim=True)


def micro(block, bank, ids, settings):
    x = torch.as_tensor(block.input_counts[..., 4:23].sum(-1).mean(1), device="cuda")
    y = torch.as_tensor(np.mean([day[..., 4:23].sum(-1).mean(1) for day in block.fit], axis=0), device="cuda")
    shifted = torch.stack([logits(x, template) for template in encoder(bank, ids, ids, NINE, y)])
    base = torch.as_tensor(block.values, device="cuda").clamp_min(1e-30).log()
    center = shifted[CENTER]
    for p in settings:
        if p == 0:
            yield p, torch.as_tensor(block.values, device="cuda")
        else:
            prior = torch.full((9, 1, 1), p/8, device="cuda")
            prior[CENTER] = 1-p
            change = (shifted + prior.log()).logsumexp(0) - center
            yield p, (base + change).softmax(1)


def shift_t2(block, bank, ids, offsets):
    x = torch.as_tensor(block.input_counts[..., 4:23].sum(-1).mean(1), device="cuda")
    y = torch.as_tensor(np.mean([day[..., 4:23].sum(-1).mean(1) for day in block.fit], axis=0), device="cuda")
    raw = torch.as_tensor(block.values, device="cuda")
    central, *alts = [
        logits(x, template) for template in encoder(bank, ids, ids, [(0, 0), *offsets], y)
    ]
    candidates = [raw, *[raw + v-central for v in alts]]
    for i, v in enumerate(candidates):
        p = sinkhorn(scaled_logits(v, .20))
        # Unlabeled candidate selection. Baseline is the zero-shift anchor.
        confidence = float((p*p.clamp_min(1e-12).log()).sum(1).mean())
        yield confidence, (0, 0) if i == 0 else offsets[i-1], p


def evaluate_micro(f, bank, p_grid, cutoff):
    fold = ClosedFold(f)
    scorer = Scores(fold.utility3, fold.pixels, fold.pixels)
    totals = {p: [] for p in p_grid}
    for b in fold.t3(True):
        for p, v in micro(b, bank, fold.ids, p_grid):
            totals[p].append(scorer.evaluate(v, b.truth)[0])
    selected = max(p_grid, key=lambda p: np.mean(totals[p]))
    baseline, challenger = [], []
    for b in fold.t3(False):
        alternatives = dict(micro(b, bank, fold.ids, (0.0, selected)))
        baseline.append(scorer.evaluate(alternatives[0.0], b.truth)[0])
        challenger.append(scorer.evaluate(alternatives[selected], b.truth)[0])
    assert len(baseline) == 6 and len(baseline[0]) == 2408
    a, b = np.mean(challenger, axis=0), np.mean(baseline, axis=0)
    expected = json.loads((OUT.parent / "exp70_union_reranker" / f"f{f}.json").read_text())["ocf_vs_base"]["candidate"]
    if abs(b.mean()-expected) >= .001:
        raise ValueError(f"Task 3 fold {f} baseline parity failed ({b.mean():.6f} vs {expected:.6f})")
    return {"fold": f, "queries": 14448, "p": selected, "ocf": float(a.mean()), "base_ocf": float(b.mean()),
            **paired_sample_bootstrap_z(a, b, seed=1200+f), "confirm_threshold": cutoff}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "INN1_B_checkpoint.json"
    images, _, _ = catalog_data()
    bank = torch.from_numpy(build_glyph16(images, torch.device("cuda"))).to("cuda")
    fold0 = ClosedFold(0)
    report = json.loads(path.read_text()) if path.exists() else {
        "experiment": "INN1_B", "tag": "TRANSDUCTIVE", "ALLOW_KAGGLE_SUBMIT": False, "micro_folds": [], "t2_folds": []
    }
    if "positive_control" not in report:
        report["positive_control"], report["pairs"] = audit(bank, fold0.ids, fold0.split.unseen_targets)
        atomic_json(path, report)
        print("Checkpoint retinal shift audit", flush=True)
    if report["positive_control"]["passed"]:
        if any(r["delta_r"] >= .015 for r in report["pairs"]):
            offsets = [offset for offset in GRID if offset != (0, 0)]
            for f in range(len(report["t2_folds"]), 4):
                fold = ClosedFold(f)
                s = Scores(fold.utility2, fold.pixels, fold.pixels)
                bs, cs, picks = [], [], []
                for block in fold.t2(False):
                    opts = list(shift_t2(block, bank, fold.ids, offsets))
                    _, offset, p = max(opts, key=lambda row: row[0])
                    q = torch.as_tensor(block.incumbent(.2), device="cuda")
                    bs.append(s.evaluate(q, block.truth, (block.incumbent(.2) @ fold.utility2.T).argmax(1))[0])
                    cs.append(s.evaluate(p if offset != (0, 0) else q, block.truth)[0])
                    picks.append(offset)
                aa, bb = np.mean(cs, axis=0), np.mean(bs, axis=0)
                expected = json.loads((OUT.parent / "exp76_supervised_match" / f"t2_f{f}.json").read_text())["ocf"]
                assert abs(bb.mean()-expected) < .001
                report["t2_folds"].append({"fold": f, "shift": picks, "queries": 4816, "ocf": float(aa.mean()),
                                           "base_ocf": float(bb.mean()), **paired_sample_bootstrap_z(aa, bb, seed=1201+f)})
                atomic_json(path, report)
        if not report["micro_folds"]:
            report["micro_folds"].append(evaluate_micro(0, bank, (0.0, .15, .35), .15))
            atomic_json(path, report)
        if len(report["micro_folds"]) == 1 and report["micro_folds"][0]["delta_mean"] >= .15:
            report["micro_folds"].append(evaluate_micro(1, bank, (0.0, .15, .35), .15))
            atomic_json(path, report)
    atomic_json(OUT / "INN1_B.json", report)


if __name__ == "__main__":
    main()
