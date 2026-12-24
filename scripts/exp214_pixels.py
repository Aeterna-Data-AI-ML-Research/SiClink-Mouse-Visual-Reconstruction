"""Optimize a gated set of Task 3 actions with official OCF tensor operations."""
import time
import sys
import json
from multiprocessing import get_context
import numpy as np
import torch
from torch.nn import functional as F
from siclink.metrics import _ensure_vendor_on_path, eval_ocf_uint8, float_to_uint8_png_pixels
from siclink.paths import load_paths, ALLOW_KAGGLE_SUBMIT
from siclink.paired_gate import paired_sample_bootstrap_z
_ensure_vendor_on_path()
from src.ocf import ocf_cuda as ocf

assert ALLOW_KAGGLE_SUBMIT is False
paths = load_paths()
cache = paths.root/".cache_tmp/exp206_215"
out = paths.runs/"exp206_215"
SEED = 21415
TAIL = 4
EXPAND = "--expand" in sys.argv


def sanitize(inputs, outputs):
    # The official contour overlap masks 0/0 on blank backgrounds. Its backward
    # pass needs a zero subgradient at those undefined pixels.
    return tuple(None if v is None else torch.nan_to_num(v,nan=0.,posinf=0.,neginf=0.) for v in inputs)


def attach_hooks(y):
    nodes = [y.grad_fn]
    seen = set()
    while nodes:
        node = nodes.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if node.name().startswith("DivBackward"):
            node.register_hook(sanitize)
        nodes.extend(n[0] for n in node.next_functions)


def utility(image,refs):
    expanded = image.expand(len(refs),-1,-1)
    with torch.no_grad():
        _,fixed,rigid,translate,use = ocf.rigid_candidates(expanded.detach(),refs)
        fitted = ocf.smooth_reference(fixed,rigid)
        if use.any():
            alt = ocf.smooth_reference(fixed[use],translate[use])
            err = ocf.residual_energy(fixed[use],ocf.unit_mass(fitted[use]))
            better = ocf.residual_energy(fixed[use],ocf.unit_mass(alt)) < err-1e-12
            fitted[use] = torch.where(better[:,None,None],alt,fitted[use])
    pred,ref = F.pad(expanded,(32,)*4),F.pad(fitted,(24,)*4)
    energies = [ocf.matched_energy(pred,ref,s) for s in (1,2,4)]
    value = 100*sum(a for a,_ in energies)/sum(b for _,b in energies)
    attach_hooks(value)
    return value


def smoke():
    torch.set_num_threads(1)
    pixels = np.load(paths.demo/"train/pictures.npz")["images"]
    ref = torch.tensor((pixels>=128).astype("f"))
    x = (.85*ref[0]+.15*ref[1]).requires_grad_()
    p = utility(x,ref)
    p.mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm()>0
    expected = eval_ocf_uint8(np.repeat(float_to_uint8_png_pixels(x.detach().numpy()),len(ref),axis=0),pixels)
    quantized = torch.tensor(float_to_uint8_png_pixels(x.detach().numpy())[0].astype("f")/255,requires_grad=True)
    diff = np.max(abs(utility(quantized,ref).detach().numpy()-expected))
    print("demo maximum parity error",diff,"gradient",float(x.grad.norm()),flush=True)
    assert diff<1e-3


def optimize(job):
    torch.set_num_threads(1)
    stem,seed,base,refs,validation = job
    path = cache/f"{stem}.npz"
    if path.exists():
        return
    initial = torch.tensor(base.astype("f")/255)
    x = initial.clone().requires_grad_()
    references = torch.tensor((refs>=128).astype("f"))
    for phase in range(2):
        opt = torch.optim.Adam([x],lr=.25)
        for step in range(30):
            sample = references[phase*30+step]
            opt.zero_grad(set_to_none=True)
            loss = -utility(x,sample).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x.clamp_(0,1)
        assert torch.isfinite(x).all()
    gray = float_to_uint8_png_pixels(x.detach().numpy())[0]
    def expected(pixels):
        return eval_ocf_uint8(np.repeat(pixels[None],len(validation),axis=0),validation)
    estimated = float((expected(gray)-expected(base)).mean())

    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp,estimated=estimated,gray=gray,seed=seed)
    tmp.replace(path)
    print(stem,"expected",estimated,flush=True)


def run(prepare=False):
    smoke()
    from siclink.exp95a_core.folds import load_fold_ids
    bank = np.load(paths.official/"train/pictures.npz")["images"]
    binary = np.uint8(bank>=128)*255
    report = dict(ALLOW_KAGGLE_SUBMIT=False, gate="entropy ranks 5-8 per session block" if EXPAND else "four highest entropy queries per session block",
                  steps=60, samples=16, validation_draws=128,folds={})
    with get_context("spawn").Pool(2 if prepare else 4) as pool:
        for fold in (0,1):
            ctrl,values = [],[]
            selected = []
            for m,mouse in enumerate(("mice1","mice2")):
                stem = f"f{fold}_{mouse}"
                with np.load(paths.runs/f"exp70_union_reranker/{stem}.npz") as z:
                    truth,pred,old = [z[k] for k in ("truth","pred","score")]
                p = np.load(paths.runs/f"exp166_t3_hungarian/cache/revised_{stem}.npz")["revised"]
                gallery = load_fold_ids(fold).seen
                np.testing.assert_array_equal(truth,np.tile(gallery,3))
                assert len(old)==7224 and p.shape==(3,2408,2408)
                rows = []
                jobs = []
                for day,prob in enumerate(p):
                    entropy = -(prob*np.log(prob.clip(1e-30))).sum(1)
                    start = TAIL if EXPAND else 0
                    for q in np.argsort(-entropy)[start:start+TAIL]:
                        row = int(q+2408*day)
                        seed = SEED + fold*50000+m*10000+row
                        rng = np.random.default_rng(seed)
                        weights = prob[q].astype("d")
                        draws = rng.choice(gallery,size=1088,p=weights/weights.sum())
                        key = f"gray_{stem}_{row}"
                        jobs.append((key,seed,binary[pred[row]],binary[draws[:960]].reshape(60,16,64,64),
                                     binary[draws[960:]]))
                        rows.append((row,key))
                pool.map(optimize,jobs,chunksize=1)
                if prepare:
                    continue
                new = old.copy()
                for row,key in rows:
                    with np.load(cache/f"{key}.npz") as z:
                        estimated,actual = float(z["estimated"]),float(eval_ocf_uint8(z["gray"][None],bank[truth[row]][None])[0])
                    if estimated>0:
                        new[row] = actual
                    selected.append(dict(mouse=mouse,row=row,expected=estimated,delta=actual-float(old[row])))
                ctrl.append(old)
                values.append(new)
            if prepare:
                continue
            old = np.concatenate(ctrl)
            new = np.concatenate(values)
            result = dict(rows=len(new),searched=len(selected),changed=sum(r["expected"]>0 for r in selected),
                          control=float(old.mean()),candidate=float(new.mean()),details=selected,
                          **paired_sample_bootstrap_z(new.reshape(-1,2408).mean(0),old.reshape(-1,2408).mean(0),seed=SEED))
            report["folds"][str(fold)] = result
            path = out / ("exp214expand.json" if EXPAND else "exp214.json")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
            tmp.replace(path)
            print(fold,result["changed"],result["delta_mean"],flush=True)


if __name__=="__main__":
    run("--prepare" in sys.argv)
