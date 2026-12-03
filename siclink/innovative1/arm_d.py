"""Batched Poisson latent-state profiling on CUDA for Tasks 2 and 3."""

import itertools
import json
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch

from siclink.innovative1.arm_a import OUT, Scores, atomic_json
from siclink.innovative1.baselines import ROOT, RUNS, ClosedFold, catalog_data, read_recording
from siclink.paired_gate import paired_sample_bootstrap_z


WINDOWS = ((3, 7), (7, 11), (11, 16), (16, 23))
MODES = (1, 2, 4, 8)
SIGMAS = (0.25, 0.5, 1.0)
ALPHAS = (0.10, 0.25, 0.50)
ZERO = (0, 0.0, False, 0.0)


def counts(raw):
    return np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], axis=-1).reshape(*raw.shape[:2], -1)


def residual_cov(x):
    x = torch.as_tensor(counts(x), device="cuda", dtype=torch.float32).add(.25).log()
    x -= x.mean(1, keepdim=True)
    matrix = x.flatten(0, 1)
    return matrix.T @ matrix, x.shape[0] * (x.shape[1]-1)


@lru_cache(maxsize=8)
def target_cov(mouse, day):
    _, entries, _ = catalog_data()
    entry = next(e for e in entries if e.get("task") == "task1" and (e["mouse"], e["session"]) == (mouse, day))
    raw, _ = read_recording(ROOT, entry)
    assert raw.shape[:2] == (340, 20)
    return residual_cov(raw)


def setup(block, fold):
    terms = [residual_cov(raw) for raw in block.fit] + [target_cov(block.mouse, block.day)]
    covariance = sum(matrix for matrix, _ in terms) / sum(n for _, n in terms)
    values, directions = torch.linalg.eigh(covariance)
    values = values.clamp_min(0).flip(0)
    directions = directions.flip(1)
    modes = directions[:, :8] * values[:8].sqrt()
    fraction = (values[:8].cumsum(0)/values.sum().clamp_min(1e-8)).cpu().numpy()
    means = np.mean([counts(x).mean(1) for x in block.fit], axis=0)
    mu = means.mean(0)
    kernel = fold.kernel
    prediction = kernel["K_tt"] @ (kernel["K_inv"] @ (means - mu)) + mu
    rates = torch.as_tensor(np.maximum(.75*prediction + .25*means, .01), device="cuda", dtype=torch.float32)
    query = torch.as_tensor(counts(block.input_counts).sum(1), device="cuda", dtype=torch.float32)
    rates *= block.input_counts.shape[1]
    return query, rates, modes, fraction


def fit_latents(count_matrix, rate_matrix, loadings, sigma):
    """Four Newton updates with backtracking and a positive Hessian of the negative log likelihood."""
    k = loadings.shape[1]
    z = torch.zeros((*rate_matrix.shape[:-1], k), device=rate_matrix.device)
    precision = sigma ** -2
    prior = precision * torch.eye(k, device=rate_matrix.device)
    linear = count_matrix @ loadings
    products = (loadings[:, :, None] * loadings[:, None, :]).flatten(1)

    def evaluate(params):
        a = params @ loadings.T
        rate = rate_matrix * a.clamp(-30, 30).exp()
        score = (linear * params).sum(-1) - rate.sum(-1) - 0.5*precision*params.square().sum(-1)
        return score, rate

    for _ in range(4):
        old, rate = evaluate(z)
        gradient = linear - (rate @ loadings) - precision*z
        hessian = (rate @ products).reshape(*rate.shape[:-1], k, k) + prior
        step = torch.linalg.solve(hessian, gradient.unsqueeze(-1)).squeeze(-1)
        for power in range(5):
            proposal = z + (0.5**power)*step
            accepted = evaluate(proposal)[0] >= old
            if power == 0:
                best = torch.where(accepted[..., None], proposal, z)
                chosen = accepted
            else:
                best = torch.where((accepted & ~chosen)[..., None], proposal, best)
                chosen = chosen | accepted
            if bool(chosen.all()):
                break
        z = best
    value, rate = evaluate(z)
    hessian = (rate @ products).reshape(*rate.shape[:-1], k, k) + prior
    laplace = -0.5*torch.linalg.slogdet(hessian).logabsdet + 0.5*k*np.log(precision)
    return value + rate_matrix.sum(-1), laplace


def candidates(task, block, fold, param_specs, diagnostics=False):
    p = torch.as_tensor(block.incumbent(.2 if task == 2 else .36), device="cuda")
    control = p.clamp_min(1e-30).log()
    if ZERO in param_specs:
        yield ZERO, p, 0.0, None
    grid = defaultdict(list)
    for k, sigma, laplace, alpha in param_specs:
        if k:
            grid[k, sigma].append((laplace, alpha))
    if not grid:
        return
    query, rates, modes, variances = setup(block, fold)
    ix = torch.as_tensor(block.shortlist, device="cuda") if block.shortlist is not None else p.topk(200, dim=1).indices
    candidate_logits = control.gather(1, ix)
    original_ll = torch.empty_like(candidate_logits) if diagnostics else None
    if diagnostics:
        for first in range(0, len(ix), 24):
            take = slice(first, first+24)
            selected_rates = rates[ix[take]]
            original_ll[take] = (
                query[take, None] * selected_rates.log() - selected_rates
            ).sum(-1)
    for (k, sigma), options in grid.items():
        value = torch.empty_like(candidate_logits)
        correction = torch.empty_like(candidate_logits)
        for first in range(0, len(ix), 24):
            take = slice(first, first+24)
            x, r = query[take, None], rates[ix[take]]
            change, laplace = fit_latents(x, r, modes[:, :k], sigma)
            value[take] = change
            correction[take] = laplace
        for laplace, a in options:
            d = value + correction if laplace else value
            ref = candidate_logits - candidate_logits.mean(1, keepdim=True)
            d = d - d.mean(1, keepdim=True)
            delta = d * (ref.std(1, keepdim=True) / d.std(1, keepdim=True).clamp_min(1e-8))
            revised = control.scatter(1, ix, candidate_logits + a * delta).softmax(1)
            comparison = None
            if diagnostics:
                ll = d + original_ll
                a0 = torch.zeros_like(p).scatter_(1, ix, ll)
                b0 = torch.zeros_like(p).scatter_(1, ix, candidate_logits)
                def center(matrix):
                    return matrix - matrix.mean(0) - matrix.mean(1, keepdim=True) + matrix.mean()
                da = center(a0).gather(1, ix)
                db = center(b0).gather(1, ix)
                correlation = (da*db).sum() / (da.norm()*db.norm()).clamp_min(1e-8)
                true = torch.as_tensor(block.truth, device="cuda")
                top = ix.gather(1, ll.topk(100, dim=1).indices)
                comparison = {"corr_dc_on_support": float(correlation),
                              "standalone_top1": float((top[:, 0] == true).float().mean()),
                              "standalone_recall100": float((top == true[:, None]).any(1).float().mean())}
            yield (k, sigma, laplace, a), revised, float(variances[k-1]), comparison


def fold_eval(task, f):
    fold = ClosedFold(f)
    method = fold.t2 if task == 2 else fold.t3
    utility = fold.utility2 if task == 2 else fold.utility3
    scorer = Scores(utility, fold.pixels, fold.pixels)
    tau = .2 if task == 2 else .36
    # Compare the exact archived incumbent before training or scoring any candidate.
    outer = list(method(False))
    base_rows = []
    for block in outer:
        p = block.incumbent(tau)
        base_rows.append(scorer.evaluate(torch.as_tensor(p, device="cuda"), block.truth, (p@utility.T).argmax(1)))
    assert len(base_rows) == (2 if task == 2 else 6) and len(base_rows[0][0]) == 2408
    base = np.mean(base_rows, axis=0)
    if task == 2:
        expected = json.loads((RUNS/"exp76_supervised_match"/f"t2_f{f}.json").read_text())["ocf"]
    else:
        expected = json.loads((RUNS/"exp70_union_reranker"/f"f{f}.json").read_text())["ocf_vs_base"]["candidate"]
    if abs(base[0].mean()-expected) >= .001:
        raise ValueError(f"Task {task} fold {f} parity failed, {base[0].mean():.6f} vs {expected:.6f}")
    grid = [ZERO, *itertools.product(MODES, SIGMAS, (False, True), ALPHAS)]
    predictions = defaultdict(list)
    for block in method(True):
        for params, p, _, _ in candidates(task, block, fold, grid):
            predictions[params].append(scorer.evaluate(p, block.truth)[0].mean())
    chosen = max(grid, key=lambda key: np.mean(predictions[key]))
    found, fractions, correlations = [], [], []
    for i, block in enumerate(outer):
        _, p, fraction, diagnostic = next(candidates(task, block, fold, [chosen], diagnostics=True))
        found.append(scorer.evaluate(p, block.truth) if chosen != ZERO else base_rows[i])
        fractions.append(fraction)
        if diagnostic is not None:
            correlations.append(diagnostic)
    observed = np.mean(found, axis=0)
    return {"task":task, "fold":f, "queries":len(outer)*2408, "settings":chosen,
            "variance_explained":float(np.mean(fractions)),
            "standalone": {k: float(np.mean([d[k] for d in correlations])) for k in correlations[0]} if correlations else None,
            "base_ocf":float(base[0].mean()), "ocf":float(observed[0].mean()),
            "top1":float(observed[2].mean()), "recall100":float(observed[3].mean()),
            **paired_sample_bootstrap_z(observed[0], base[0], seed=1800+f)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT / "INN1_D_checkpoint.json"
    report = json.loads(checkpoint.read_text()) if checkpoint.exists() else {
        "experiment": "INN1_D", "tag": "TRANSDUCTIVE", "ALLOW_KAGGLE_SUBMIT": False, "folds": {}
    }
    torch.set_num_threads(4)
    failures = {}
    for task, folds in ((3,(0,1)), (2,(0,1,2,3))):
        for f in folds:
            screen = report["folds"].get(f"task{task}_f0")
            if f > 0 and screen is not None and screen["delta_mean"] <= 0:
                report.setdefault("confirmation_status", {})[f"task{task}"] = "fold0_exact_ocf_gate_not_met"
                break
            key = f"task{task}_f{f}"
            if key not in report["folds"]:
                try:
                    report["folds"][key] = fold_eval(task, f)
                except ValueError as error:
                    failures[key] = str(error)
                    print(f"Fold {key} failed: {error}", flush=True)
                    continue
                atomic_json(checkpoint, report)
                print(f"Checkpoint {key}", flush=True)
    if failures:
        report["failed_folds"] = failures
        atomic_json(checkpoint, report)
        raise SystemExit(1)
    report.pop("failed_folds", None)
    atomic_json(OUT / "INN1_D.json", report)


if __name__ == "__main__":
    main()
