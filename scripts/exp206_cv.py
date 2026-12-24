"""Full shuffled Task 1 R4 ablation on the repo's two unseen galleries."""
import json
import sys
import numpy as np
from scripts.exp206_candidates import (atomic, cache, decisions, font, hi_res, mice, original, out,
                                       pair_utility_matrix, paths, r, render_chunk, replaced, score, corrected)
from scripts.exp56_render_eval import estimates, spatial_operators, make_kernel, rich_features
from siclink.paired_gate import paired_sample_bootstrap_z


def evaluate_bank(f, damaged):
    name = f"cv{f}_{'damaged' if damaged else 'clean'}"
    path = cache / (name + ".npz")
    if path.exists():
        return dict(np.load(path))
    root = paths.official
    img = np.load(root / "train/pictures.npz")["images"]
    unseen = np.load(paths.root / f".cache_tmp/exp84_v3/cache_decode_f{f}.npz")["unseen"]
    ids = np.setdiff1d(np.arange(len(img)), unseen)
    codes = np.load(paths.runs / "exp56_render_transfer/mapping.npz")["code"][unseen].copy()
    dropped = np.random.default_rng(20600 + f).choice(340, 40, replace=False)
    if damaged:
        codes[dropped] = [ord(original[i]) for i in replaced]
    pub = r.published(codes)
    rendered = hi_res(codes)
    active = np.concatenate([(img[ids] >= 128).astype("f"), pub.astype("f") / 255])
    seen, unknown = np.arange(len(ids)), np.arange(len(ids),len(active))
    kernel = make_kernel(rich_features(active), seen, unknown)
    ops = spatial_operators(active, seen, unknown, kernel)
    util = pair_utility_matrix(pub, dict(np.load(paths.runs / f"exp44_unseen_utility/forest_f{f}.npz")))
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    logits, truth = [], []
    for mi, mouse in enumerate(mice):
        raw = [r.read_recording(root, next(e for e in blocks if e["split"]=="train" and
                   (e["mouse"],e["session"]) == (mouse, f"session{d}")))[0] for d in range(1,5)]
        tr = [x[ids] for x in raw]
        profiles = [x.mean((0,1)) for x in tr]
        order = [np.random.default_rng(3200+100*f+10*mi+i).permutation(340) for i in range(4)]
        truth.extend(order)
        fit = [r.latency_features(x,p) for x,p in zip(tr,profiles)]
        q = [r.latency_features(x[unseen[idx]],p) for x,idx,p in zip(raw,order,profiles)]
        rates,w,_ = estimates(fit,kernel,None)
        model = r.SpatialEvidence(fit,kernel,ops)
        aux = [model.score(x,i,w[i],True) for i,x in enumerate(q)]
        _, ls = r.refine_unseen([x.sum(1) for x in q],rates,w,aux,4,True)
        logits.extend(ls)
    truth = np.stack(truth)
    pred = decisions(logits, util)
    assert pred.shape == truth.shape == (8,340)
    scores = score(rendered[pred], img[unseen[truth]]).reshape(8,340)
    values = dict(pred=pred, truth=truth, scores=scores, unseen=unseen, dropped=dropped)
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, **values)
    temp.replace(path)
    print(name, scores.mean(), flush=True)
    return values


def compare(a, b, truth):
    assert a.shape == b.shape == (8,340)
    group = lambda x: np.take_along_axis(x, truth.argsort(1), 1).mean(0)
    return dict(rows=a.size, control=float(b.mean()), candidate=float(a.mean()),
                mouse_delta=(a-b).reshape(2,-1).mean(1).tolist(),
                **paired_sample_bootstrap_z(group(a),group(b),seed=206))


def run(f, phase):
    clean = evaluate_bank(f, False)
    truth = clean["truth"]
    if phase == 206:
        bad = evaluate_bank(f, True)
        np.testing.assert_array_equal(truth,bad["truth"])
        result = compare(clean["scores"], bad["scores"], truth)
        missing = np.isin(truth, bad["dropped"])
        delta = clean["scores"] - bad["scores"]
        result.update(direct=float(delta[missing].mean()), other=float(delta[~missing].mean()),
                      protocol="L79 R4, 40 random candidates replaced by EXP192 distractors, fixed Noto")
    elif phase == 206207:
        # Direct joint ablation in one decoder. Avoid adding gains from
        # different experiments and avoid changing the gallery twice.
        bad = evaluate_bank(f, True)
        np.testing.assert_array_equal(truth,bad["truth"])
        img = np.load(paths.official / "train/pictures.npz")["images"][clean["unseen"]]
        codes = np.load(paths.runs / "exp56_render_transfer/mapping.npz")["code"][clean["unseen"]]
        canonical = [ord({"㬵":"胶","塞":"塞"}.get(chr(c),chr(c))) for c in codes]
        han = render_chunk(canonical,font)
        np.testing.assert_array_equal(han,img)
        joint = score(np.uint8(han[clean["pred"]]>=128)*255, img[truth]).reshape(8,340)
        result = compare(joint,bad["scores"],truth)
        result.update(protocol="L79 R4 only, damaged Noto to restored Source Han",
                      isolated=compare(joint,clean["scores"],truth))
    else:
        # Use the frozen fused f4/f5 likelihoods for the render-only comparison.
        bag = np.load(paths.root / f".cache_tmp/exp84_v3/cache_decode_f{f}.npz")
        l79 = bag["logits"]
        l84 = np.load(paths.root / f".cache_tmp/exp85_stage1/L84_f{f}_cpu.npy")
        select = json.loads(r.S1_REPORT.read_text())["selects"]["iso"]
        alphas = {m:select[m]["alpha"] for m in mice}
        logits = r.fuse_iso(l79,r.scale_L84_per_block_dc(l84,l79),alphas,bag["msi"])
        truth = bag["truth"]
        u = bag["unseen"]
        assert truth.max() < 340
        codes = np.load(paths.runs / "exp56_render_transfer/mapping.npz")["code"][u]
        util = pair_utility_matrix(r.published(codes),dict(np.load(paths.runs / f"exp44_unseen_utility/forest_f{f}.npz")))
        pred = decisions(logits,util)
        gt = np.load(paths.official / "train/pictures.npz")["images"][u]
        canonical = [ord({"㬵":"胶","塞":"塞"}.get(chr(c),chr(c))) for c in codes]
        han = render_chunk(canonical,font)
        np.testing.assert_array_equal(han,gt)
        old = score(hi_res(codes)[pred], gt[truth]).reshape(8,340)
        new = score(np.uint8(han[pred]>=128)*255, gt[truth]).reshape(8,340)
        result = compare(new,old,truth)
        result.update(protocol="Frozen L79+L84 R4 decisions; exact Source Han vs Noto", correct=int((truth==pred).sum()))
    atomic(out / f"exp{phase}_f{f}.json",result)
    print(result, flush=True)


if __name__ == "__main__":
    phase = int(sys.argv[1])
    if phase == 207:
        glyphs = render_chunk(list(map(ord,corrected)),font)
        assert len(set(map(bytes,glyphs))) == 340
        np.save(cache / "source_han340.npy",glyphs)
    for fold in (4,5):
        run(fold, phase)
