"""IDS structure kernels for spike-to-glyph response transfer."""

import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from functools import lru_cache
from urllib.request import urlopen

import numpy as np
import torch
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

from scripts.exp32_expected_ocf import posterior
from scripts.run_exp32_overnight import rich_features
from siclink.innovative1.arm_a import OUT, Scores, atomic_json
from siclink.innovative1.baselines import CACHE, ClosedFold, MICE, RUNS, catalog_data, exp85, recording
from siclink.innovative1.permutation import scaled_logits, sinkhorn
from siclink.paired_gate import paired_sample_bootstrap_z


GITHUB = "https://api.github.com/repos/chise/ids/commits/main"
SOURCE = "https://raw.githubusercontent.com/chise/ids"
UNIHAN = "https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip"
ARITY = dict.fromkeys(map(chr, range(0x2FF0, 0x2FFE)), 2)
ARITY.update({"⿲": 3, "⿳": 3, "⿾": 1, "⿿": 1, "㇯": 2})
POSITIONS = {"⿰": ("left", "right"), "⿱": ("top", "bottom"),
             "⿲": ("left", "middle", "right"), "⿳": ("top", "middle", "bottom")}
TOKEN = re.compile(r"&[^;]+;|.")
LAMBDAS = (0.0, .05, .15, .30, .50)


def fetch(url):
    with urlopen(url, timeout=35) as response:
        return response.read()


def data_sources():
    commit = json.loads(fetch(GITHUB))["sha"]
    url = f"{SOURCE}/{commit}/IDS-UCS-Basic.txt"
    data = fetch(url)
    readme = fetch(f"{SOURCE}/{commit}/README.md").decode("utf-8")
    if "GNU General Public License" not in readme:
        raise ValueError("CHISE license text did not identify the GNU GPL")
    chars = {}
    for line in data.decode("utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[0].startswith("U+") and parts[2]:
            chars[chr(int(parts[0][2:], 16))] = parts[2].split("[", 1)[0]
    with zipfile.ZipFile(io.BytesIO(fetch(UNIHAN))) as z:
        text = z.read("Unihan_IRGSources.txt").decode("utf-8")
    strokes = {}
    for line in text.splitlines():
        if "\tkTotalStrokes\t" in line:
            code, _, number = line.split("\t")
            strokes[chr(int(code[2:], 16))] = int(number.split()[0])
    return chars, strokes, {
        "ids_url": url, "ids_commit": commit, "ids_license": "GPL-2.0-or-later",
        "license_url": f"{SOURCE}/{commit}/README.md",
        "ids_sha256": hashlib.sha256(data).hexdigest(),
        "strokes_url": UNIHAN, "strokes_license": "Unicode-3.0",
    }


def feature_rows(letters, definitions, strokes):
    def parse(tokens):
        root = next(tokens)
        if root not in ARITY:
            return root, ()
        return root, tuple(parse(tokens) for _ in range(ARITY[root]))

    @lru_cache(maxsize=None)
    def tree(char):
        phrase = definitions.get(char, char)
        try:
            return parse(iter(TOKEN.findall(phrase)))
        except StopIteration:
            return char, ()

    def visit(node, prefix, depth, seen, data, geo, ratio):
        label, children = node
        if children:
            data[f"op:{prefix}:{label}"] += 1
            labels = POSITIONS.get(label, ("outer", "inner"))
            for name, child in zip(labels, children):
                span = ratio * (len(children) if label in ("⿱", "⿳") else 1/len(children) if label in ("⿰","⿲") else 1)
                visit(child, f"{prefix}/{name}", depth+1, seen, data, geo, span)
        else:
            data[f"component:{prefix}:{label}"] += 1
            if depth < 3 and label in definitions and label not in seen and definitions[label] != label:
                visit(tree(label), prefix, depth+1, seen|{label}, data, geo, ratio)
            else:
                data[f"atom:{label}"] += 1
                geo.append(np.log(ratio))

    sparse, numeric = [], []
    for char in letters:
        record, aspect = Counter(), []
        visit(tree(char), "root", 0, {char}, record, aspect, 1.0)
        sparse.append(record)
        numeric.append((strokes.get(char, 0), np.mean(aspect), np.std(aspect),
                        max(aspect)-min(aspect), len(aspect)))
    return DictVectorizer(dtype=np.float32).fit_transform(sparse), np.asarray(numeric, dtype=np.float32)


def kernel_bank(images, sparse, numeric, source, targets):
    both = np.r_[source, targets]
    z = TfidfTransformer().fit(sparse[source]).transform(sparse[both])
    cos = torch.as_tensor((z @ z[:len(source)].T).toarray(), device="cuda")
    def rbf(values):
        x = torch.as_tensor(values[both], device="cuda", dtype=torch.float32)
        n = len(source)
        x = (x - x[:n].mean(0))/x[:n].std(0, correction=0).clamp_min(1e-6)
        d = torch.cdist(x, x[:n]).square()
        return torch.exp(-d/(2*d[:n].median().clamp_min(1e-6)))
    return rbf(images), .75*cos + .25*rbf(numeric)


def counts(raw):
    return np.stack([raw[..., a:b].sum(-1) for a,b in ((4,6),(6,8),(8,10),(10,13),(13,17),(17,25))], -1).reshape(*raw.shape[:2], -1)


def evidence(visual, ids, fit, target, where=None):
    n = len(fit[0])
    q = torch.as_tensor(counts(target).sum(1), dtype=torch.float32, device="cuda")
    means = torch.as_tensor(np.stack([counts(day).mean(1) for day in fit]), dtype=torch.float32, device="cuda")
    y = means.mean(0) if where is None else .5*means.mean(0)+.5*means[where]
    mu = y.mean(0, keepdim=True)
    y = y-mu
    if len(visual) > n:
        use = slice(n, None)
    else:
        use = slice(None)
    for lam in (*LAMBDAS, 1.0):
        matrix = (1-lam)*visual + lam*ids
        fit_gram = matrix[:n].clone()
        fit_gram.diagonal().add_(1)
        rate = (matrix[use] @ torch.linalg.solve(fit_gram, y)+mu).clamp_min(.01)
        norm = rate/rate.sum(1, keepdim=True)
        yield lam, q @ norm.log().T


def evaluate(rows, scorer, tau, with_delta=True):
    sums = {k: [] for k in (*LAMBDAS, "ensemble")}
    sdc = []
    top1_ids, recall_ids = [], []
    for mouse, incumbent, truth, components in rows:
        signals = dict(components)
        reference = signals[0.0]
        # The standalone IDS encoder and the locked incumbent use comparable row/column-centered scales.
        original = torch.as_tensor(incumbent, device="cuda", dtype=torch.float32)
        stand = sinkhorn(scaled_logits(signals[1.0], tau))
        truth_tensor = torch.as_tensor(truth, device="cuda")
        top1_ids.append(float((stand.argmax(1)==truth_tensor).float().mean()))
        recall_ids.append(float((stand.topk(100,dim=1).indices==truth_tensor[:,None]).any(1).float().mean()))
        p0 = posterior(incumbent, tau)
        scale = original.std(1, correction=0).mean()/reference.std(1, correction=0).mean().clamp_min(1e-6)
        centered = lambda a: a - a.mean(0) - a.mean(1, keepdim=True) + a.mean()
        a, b = centered(original), centered(signals[1.0])
        sdc.append(float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-8)))
        for k in sums:
            if k == 0:
                p = torch.as_tensor(p0, device="cuda")
                choices = (p0 @ scorer.utility.cpu().numpy().T).argmax(1)
            else:
                arm = .15*(signals[1.0]-reference) if k == "ensemble" else signals[k]-reference
                p = sinkhorn(scaled_logits(original+scale*arm, tau))
                choices = None
            sums[k].append((mouse, scorer.evaluate(p, truth, choices=choices)[0]))
    return sums, float(np.mean(sdc)), float(np.mean(top1_ids)), float(np.mean(recall_ids))


def best(rows):
    return max(rows, key=lambda k: float(np.mean([x for _, x in rows[k]])))


def task1(f, visual_features, sparse, numeric, selected=None):
    blocks, util, pix, truth_pix, expected = exp85(f)
    images, _, splits = catalog_data()
    with np.load(CACHE/f"exp84_v3/cache_decode_f{f}.npz", allow_pickle=False) as z:
        held_ids = z["unseen"]
    source = np.setdiff1d(np.arange(len(images)), held_ids)
    if selected is None:
        inner_held = np.random.default_rng(1910).choice(source, 340, replace=False)
        inner_fit = np.setdiff1d(source, inner_held)
        v, k = kernel_bank(visual_features, sparse, numeric, inner_fit, inner_held)
        def inner():
            for m in MICE:
                raw = [recording(m, f"session{d}") for d in range(1, 5)]
                fit = [x[inner_fit] for x in raw]
                for x in raw:
                    scores = list(evidence(v, k, fit, x[inner_held]))
                    yield m, scores[0][1].cpu().numpy(), np.arange(340), scores
        with np.load(RUNS/"exp40_expected_utility/forest_f0.npz", allow_pickle=False) as forest:
            from scripts.exp40_portable import pair_utility_matrix
            crisp = (images[inner_held] >= 128).astype("B") * 255
            choice = Scores(pair_utility_matrix(crisp, dict(forest)), crisp, images[inner_held])
        selected = best(evaluate(inner(), choice, .22)[0])
    v, k = kernel_bank(visual_features, sparse, numeric, source, held_ids)
    def outer():
        for m in MICE:
            raw = [recording(m, f"session{d}") for d in range(1, 5)]
            fit = [x[source] for x in raw]
            for x, b in zip(raw, (b for b in blocks if b.mouse == m)):
                yield m, b.values, b.truth, evidence(v, k, fit, x[held_ids[b.truth]])
    rows, corr, top, recall = evaluate(outer(), Scores(util, pix, truth_pix), .22)
    return result(rows, selected, expected, corr, top, recall)


def result(rows, selected, expected, corr, top, recall):
    a = np.mean([x for _, x in rows[selected]], axis=0)
    b = np.mean([x for _, x in rows[0.0]], axis=0)
    assert abs(float(b.mean()) - expected) < .001
    return {"selected":selected, "base":float(b.mean()), "ocf":float(a.mean()),
            "mice":{m:float(np.mean([v for label,v in rows[selected] if label==m])) for m in MICE},
            "corr_dc":corr, "standalone_top1":top, "standalone_recall100":recall,
            **paired_sample_bootstrap_z(a, b, seed=1950)}


def task2(f, visual_features, sparse, numeric):
    fold = ClosedFold(f)
    v, k = kernel_bank(visual_features, sparse, numeric, fold.ids, np.empty(0,dtype=int))
    scorer = Scores(fold.utility2, fold.pixels, fold.pixels)
    def grouped(inner):
        for b in fold.t2(inner):
            yield b.mouse, b.values, b.truth, evidence(v, k, b.fit, b.input_counts)
    selected = best(evaluate(grouped(True), scorer, .20)[0])
    rows, corr, top, recall = evaluate(grouped(False), scorer, .20)
    expected = json.loads((RUNS/"exp76_supervised_match"/f"t2_f{f}.json").read_text())["ocf"]
    return result(rows, selected, expected, corr, top, recall)


def main():
    torch.set_num_threads(4)
    output = OUT/"INN1_E_ids_radical.json"
    report = json.loads(output.read_text()) if output.exists() else {
        "stage":"ids", "folds":{}, "tag":"TRANSDUCTIVE", "ALLOW_KAGGLE_SUBMIT":False
    }
    try:
        definitions, strokes, source = data_sources()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        report["status"] = "licensed_source_unavailable"
        report["reason"] = str(error)
        atomic_json(output, report)
        return
    codes = np.load(RUNS/"exp56_render_transfer/mapping.npz", allow_pickle=False)["code"]
    public_codes = np.load(CACHE/"exp85_refit2748/public_bundle_meta.npz", allow_pickle=False)["codes"]
    letters = [chr(int(c)) for c in np.r_[codes, public_codes]]
    assert len(letters) == 3088 and len(set(letters)) == 3088
    report["asset"] = source
    report["coverage"] = sum(c in definitions for c in letters)/len(letters)
    report["stroke_count_coverage"] = sum(c in strokes for c in letters)/len(letters)
    atomic_json(output, report)
    if report["coverage"] < .98:
        report["status"] = "coverage_gate_not_met"
        atomic_json(output, report)
        return
    sparse, numeric = feature_rows(letters, definitions, strokes)
    visual = rich_features((catalog_data()[0] >= 128).astype("f"))
    for name, run, folds in (("t1",task1,(0,4,5)),("t2",task2,(0,1,2,3))):
        for f in folds:
            key = f"{name}_f{f}"
            if key not in report["folds"]:
                kwargs = {"selected":report["folds"]["t1_f0"]["selected"]} if name == "t1" and f else {}
                report["folds"][key] = run(f, visual, sparse, numeric, **kwargs)
                atomic_json(output, report)
                print("Checkpoint IDS", key, flush=True)
            row = report["folds"][key]
            if f == 0 and (row["delta_mean"] < .20 or row["z"] < 2):
                break
    report["status"] = "partial_no_exact_task3_probability_archive"
    atomic_json(output, report)


if __name__ == "__main__":
    main()
