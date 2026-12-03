"""Full-fold permutation marginal evaluation with PNG-parity scoring."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from src.ocf.score import score

from siclink.innovative1.baselines import ClosedFold, exp85, RUNS
from siclink.innovative1.permutation import bethe, fractional, gumbel_matching, scaled_logits, sinkhorn, support
from siclink.paired_gate import paired_sample_bootstrap_z


OUT = RUNS / "innovative1"
TEMPS = (0.85, 1.0, 1.15, 1.35)
GAMMAS = (0.0, -0.20, -0.35, -0.50, -0.65)
SPECS = {
    "fractional": [(s, g) for s in TEMPS for g in GAMMAS],
    "bethe": [(s, 0.0) for s in TEMPS],
    "gumbel": [(s, noise) for s in TEMPS for noise in (0.5, 1.0, 1.5)],
    "gumbel_blend": [(s, noise) for s in TEMPS for noise in (0.5, 1.0, 1.5)],
}
ANCHOR = (0.0, 0.0)


def atomic_json(path, value):
    work = path.with_suffix(".partial")
    work.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    work.replace(path)


class Scores:
    def __init__(self, utility, outputs, targets):
        self.utility = torch.tensor(np.asarray(utility).copy(), device="cuda", dtype=torch.float32)
        self.outputs = outputs.astype(np.float32)/255
        self.targets = targets >= 128
        self.cache = np.full((len(outputs), len(targets)), np.nan)

    def evaluate(self, prob, labels, choices=None):
        prob = prob.to(dtype=self.utility.dtype)
        if choices is None:
            choices = (prob @ self.utility.T).argmax(1).cpu().numpy()
        want = np.column_stack((choices, labels))
        miss = want[~np.isfinite(self.cache[choices, labels])]
        miss = np.unique(miss, axis=0)
        if len(miss):
            self.cache[miss[:, 0], miss[:, 1]] = score(
                self.outputs[miss[:, 0]], self.targets[miss[:, 1]], device="cuda", batch_size=32
            )
        hit_p = prob[torch.arange(len(labels), device=prob.device), labels]
        ranks = prob.argmax(1).cpu().numpy()
        top100 = prob.topk(min(100, prob.shape[1]), dim=1).indices.cpu().numpy()
        order = np.argsort(labels)
        return np.stack([self.cache[choices, labels], -hit_p.clamp_min(1e-12).log().cpu().numpy(),
                         ranks == labels, (top100 == labels[:, None]).any(1)])[:, order]


def variants(block, tau, settings, seed):
    values = torch.as_tensor(block.values, device="cuda", dtype=torch.float32)
    if block.probabilities:
        values = values.clamp_min(1e-30).log()
        tau = 1.0
    unscaled = values if block.probabilities else scaled_logits(values, tau)
    needs_bethe = any(key != ANCHOR for key in settings.get("bethe", ()))
    needs_matching = any(key != ANCHOR for arm in ("gumbel", "gumbel_blend") for key in settings.get(arm, ()))
    bethe_graph = support(unscaled, 64) if needs_bethe else None
    matching_graph = support(unscaled, 100) if needs_matching else None
    for temperature in sorted({s[0] for pairs in settings.values() for s in pairs if s != ANCHOR}):
        a = unscaled / temperature
        need_bethe = (temperature, 0.0) in settings.get("bethe", ())
        if need_bethe:
            yield ("bethe", (temperature, 0.0)), bethe(a, bethe_graph)
        for key in settings.get("fractional", ()):
            if key != ANCHOR and key[0] == temperature:
                yield ("fractional", key), fractional(a, key[1])
        doses = {s[1] for arm in ("gumbel", "gumbel_blend") for s in settings.get(arm, ())
                 if s[0] == temperature}
        if doses:
            for dose in sorted(doses):
                key = (temperature, dose)
                p = gumbel_matching(a, matching_graph, dose, seed)
                if key in settings.get("gumbel", ()):
                    yield ("gumbel", key), p
                if key in settings.get("gumbel_blend", ()):
                    yield ("gumbel_blend", key), 0.5 * (p + sinkhorn(a))


def run_blocks(blocks, scorer, tau, settings, seed, expected=None):
    base = []
    sums = defaultdict(list)
    for i, block in enumerate(blocks):
        p = block.incumbent(tau)
        unmodified = (p @ scorer.utility.cpu().numpy().T).argmax(1)
        original = scorer.evaluate(torch.as_tensor(p, device="cuda"), block.truth, choices=unmodified)
        base.append(original)
        for key, candidate in variants(block, tau, settings, seed + i):
            if not torch.isfinite(candidate).all():
                raise ValueError(f"Nonfinite marginals for {key}")
            sums[key].append(scorer.evaluate(candidate, block.truth))
    control = np.mean(base, axis=0)
    if expected is not None and abs(float(control[0].mean()) - expected) >= 1e-3:
        raise ValueError(f"Baseline parity failed: got {control[0].mean():.8f}, expected {expected:.8f}")
    return control, {key: np.mean(a, axis=0) for key, a in sums.items()}, len(base)


def tune(base, grid):
    selected = {arm: ANCHOR for arm in SPECS}
    best = {arm: float(base[0].mean()) for arm in SPECS}
    for (arm, key), v in grid.items():
        value = float(v[0].mean())
        if value > best[arm]:
            selected[arm] = key
            best[arm] = value
    return selected


def record(control, variants, selection, groups, seed):
    return {arm: {
        "settings": selection[arm],
        "queries": groups*control.shape[1],
        "base_ocf": float(control[0].mean()),
        "ocf": float(v[0].mean()),
        "nll_base": float(control[1].mean()),
        "nll": float(v[1].mean()),
        "top1": float(v[2].mean()),
        "recall100": float(v[3].mean()),
        **paired_sample_bootstrap_z(v[0], control[0], seed=seed),
    } for arm in selection
      for v in [variants.get((arm, selection[arm]), control)]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT / "INN1_A_checkpoint.json"
    report = json.loads(checkpoint.read_text()) if checkpoint.exists() else {
        "experiment": "INN1_A", "tag": "TRANSDUCTIVE", "folds": {}, "ALLOW_KAGGLE_SUBMIT": False,
        "note": "Bethe and perturbed assignments estimate marginals. NLL uses the resulting probabilities with a 1e-12 floor."
    }
    torch.set_num_threads(4)
    for task, folds in ((1, (0, 4, 5)), (2, tuple(range(4))), (3, (0, 1))):
        for f in folds:
            key = f"task{task}_f{f}"
            if key in report["folds"]:
                continue
            tau = {1: 0.22, 2: 0.20, 3: 0.36}[task]
            if task == 1:
                blocks, u, pix, truth_pix, expected = exp85(f)
            else:
                fold = ClosedFold(f)
                method = fold.t2 if task == 2 else fold.t3
                blocks = list(method(False))
                assert len(blocks) == (2 if task == 2 else 6)
                u = fold.utility2 if task == 2 else fold.utility3
                pix = truth_pix = fold.pixels
                if task == 2:
                    expected = json.loads((RUNS / "exp76_supervised_match" / f"t2_f{f}.json").read_text())["ocf"]
                else:
                    expected = json.loads((RUNS / "exp70_union_reranker" / f"f{f}.json").read_text())["ocf_vs_base"]["candidate"]
            scorer = Scores(u, pix, truth_pix)
            # Check every reference output before spending time on the permutation grid.
            c, _, _ = run_blocks(blocks, scorer, tau, {}, 1030, expected)
            assert len(c[0]) == (340 if task == 1 else 2408)
            if task == 1 and f == 0:
                base, grid, groups = run_blocks(blocks, scorer, tau, SPECS, 1030, expected)
                selected = tune(base, grid)
                report["task1_frozen"] = selected
            else:
                if task == 1:
                    selected = {k: tuple(v) for k, v in report["task1_frozen"].items()}
                else:
                    inner, inner_grid, _ = run_blocks(method(True), scorer, tau, SPECS, 1200+f)
                    selected = tune(inner, inner_grid)
                subset = {k: [v] for k, v in selected.items()}
                base, grid, groups = run_blocks(blocks, scorer, tau, subset, 1300+f, expected)
            report["folds"][key] = record(base, grid, selected, groups, 1030+f)
            atomic_json(checkpoint, report)
            print(f"Checkpoint {key}", flush=True)
    atomic_json(OUT / "INN1_A.json", report)


if __name__ == "__main__":
    main()
