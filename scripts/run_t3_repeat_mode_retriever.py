"""Fit a contrastive retriever on repeat-stable V1 population features."""
import argparse
import json
import time

import numpy as np
import torch

from scripts import exp69_contrastive_retrieval as retriever
from scripts import run_t3_repeat_noise_likelihood as common
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

stroke, joint = common.stroke, common.joint
OUT = stroke.RUNS / "t3_repeat_mode_retriever"
CACHE = common.CACHE.parent / "t3_repeat_mode_retriever"
ARMS = ("diagonal_retriever", "repeat_mode_retriever")
SEED = 23403
EPOCHS = 6
MIX = (.04, .12)


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def episode(source, query):
    average = source.mean(2)
    mean = average.mean(1, keepdims=True)
    norm = np.maximum(source.std((1, 2))[:, None], .12)
    gallery = (average - mean) / norm
    shared = gallery.mean(0)
    q = (query - mean) / norm
    return [(torch.from_numpy(a), torch.from_numpy(.5*b + .5*shared)) for a,b in zip(q,gallery)]


def fit_model(source, transform, ink, seed, path):
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = retriever.Retriever(int(state["width"]))
        net.load_state_dict(state["state"])
        assert len(state["losses"]) == EPOCHS
        return net.eval(), state["losses"]
    x = source @ transform
    bank = []
    for hold in range(x.shape[2]):
        other = np.delete(x, hold, axis=2)
        for q,g in episode(other, x[:, :, hold]):
            similarity = normalized(q.numpy()) @ normalized(g.numpy()).T
            hard = retriever.top(similarity, 12)
            missed = ~(retriever.top(similarity, 100) == np.arange(len(q))[:,None]).any(1)
            bank.append((q,g,missed,hard))
    torch.manual_seed(seed)
    epoch_losses = []
    def save_epoch(epoch, net, loss):
        epoch_losses.append(loss)
        epoch_path = path.with_name(path.stem + f"_epoch{epoch}.pt")
        tmp = epoch_path.with_suffix(".partial")
        torch.save(dict(state=net.state_dict(), width=x.shape[-1], losses=epoch_losses), tmp)
        tmp.replace(epoch_path)
        if epoch == EPOCHS:
            epoch_path.replace(path)
    model, losses = retriever.fit_bank(bank, ink, np.random.default_rng(seed), epochs=EPOCHS, on_epoch=save_epoch)
    assert losses[-1] < losses[0]
    return model, losses


def evidence(ctx, source, query, arm, seed, path):
    use_modes = arm == "repeat_mode_retriever"
    transform = common.estimate(source, shared_noise=use_modes, filter_modes=use_modes)
    net, losses = fit_model(source, transform, ctx["ink"], seed, path)
    with torch.no_grad():
        blocks = []
        for q,g in episode(source @ transform, query @ transform):
            logits = net(q,g,ctx["ink"]).numpy()
            logits -= logits.mean(1, keepdims=True)
            logits /= np.maximum(logits.std(1, keepdims=True), 1e-5)
            blocks.append(logits)
    return blocks, losses


def tune(ctx, data, folder, memo):
    settings = {}
    for arm in ARMS:
        rotations = []
        for hold in range(3):
            cache = folder / f"{arm}_r{hold}.npz"
            if cache.exists():
                with np.load(cache) as z:
                    rotations.append(z["delta"])
                continue
            source = data[:, :, [i for i in range(3) if i != hold]]
            seed = SEED + 100 * ctx["f"] + 10 * int(folder.name[-1]) + hold
            scores, _ = evidence(ctx, source, data[:, :, hold], arm, seed, folder / f"{arm}_r{hold}.pt")
            days = []
            for day,z in enumerate(scores):
                part = folder / f"{arm}_r{hold}_s{day}.npz"
                if part.exists():
                    with np.load(part) as previous:
                        days.append(previous["delta"])
                    continue
                with np.load(joint.CACHE / folder.name / f"r{hold}_s{day}.npz") as prior:
                    p, pred = prior["ship"], prior["baseline"]
                new = np.stack([common.decode(p,z,w,ctx["utility"])[1] for w in MIX])
                delta = joint.rf_soft.exact_delta(pred,new,ctx,memo)
                joint.gate.checkpoint(part,dict(delta=delta))
                days.append(delta)
            rotations.append(np.mean(days,axis=0))
            joint.gate.checkpoint(cache,dict(delta=rotations[-1]))
        inner = np.stack(rotations)
        mean = inner.mean(0)
        ix = int(mean.argmax())
        settings[arm] = dict(mix=MIX[ix],inner_delta=inner.tolist(),inner_abstain_preferred=bool(mean[ix]<=0))
        print(ctx["f"],folder.name,arm,"inner exact OCF",mean,flush=True)
    return settings


def outer(ctx, mouse, data, folder, settings, memo):
    f,ids,utility = ctx["f"],ctx["ids"],ctx["utility"]
    with np.load(stroke.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        prior = z["revised"]
    with np.load(stroke.EXP70 / f"f{f}_{mouse}.npz") as z:
        truth,old,old_pred,hit = (z[k] for k in ("truth","score","pred","new"))
    np.testing.assert_array_equal(truth,np.tile(ids,3))
    np.testing.assert_array_equal(ids[(prior @ utility.T).argmax(-1).ravel()],old_pred)
    np.testing.assert_array_equal(np.concatenate([stroke.hit100(p) for p in prior]),hit)
    result = dict(old=old,old_pred=old_pred,hit=hit)
    for arm in ARMS:
        seed = SEED + 100*f + 10*int(mouse[-1]) + 3
        scores,losses = evidence(ctx,data[:,:,:3],data[:,:,3],arm,seed,folder/f"{arm}_outer.pt")
        settings[arm]["training_loss"] = losses
        rows = []
        for p,z in zip(prior,scores):
            post,pred = common.decode(p,z,settings[arm]["mix"],utility)
            rows.append((ids[pred],stroke.hit100(post),stroke.hit100(z)))
        pred,new_hit,solo = map(np.concatenate,zip(*rows))
        changed = pred!=old_pred
        score = old.copy()
        score[changed] = eval_ocf_closed_bank(pred[changed],truth[changed],ctx["pix"],memo,n_workers=4)
        assert len(score)==7224
        result.update({arm+"_score":score,arm+"_hit":new_hit,arm+"_solo":solo,arm+"_changed":changed})
    return result


def demo():
    common.demo()
    rng=np.random.default_rng(SEED)
    raw=rng.normal(size=(3,5,3,312)).astype(np.float32)
    transform=common.estimate(raw,True,True)
    q,g=episode(raw[:,:,:2]@transform,raw[:,:,2]@transform)[0]
    torch.manual_seed(SEED)
    net=retriever.Retriever(q.shape[-1])
    assert torch.isfinite(net(q,g,torch.zeros(5,256))).all()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold",type=int,choices=(0,1))
    args=parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    demo()
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    report=dict(ALLOW_KAGGLE_SUBMIT=False,exp192_locked=True,folds={},seed=SEED,epochs=EPOCHS,mix=MIX,
                protocol="Retrain matched exp69 contrastive networks with either diagonal repeat-noise scaling or noise-whitened repeat-stable signal modes. Mine neural-template hard negatives inside source-only leave-one-repeat-out training episodes. Tune exp70 fusion by exact OCF on three untouched inner rotations, refit on three training repeats, then score both full outer folds.")
    dest=OUT/("REPORT.json" if args.fold is None else f"REPORT_f{args.fold}.json")
    for f in ((0,1) if args.fold is None else (args.fold,)):
        ctx=stroke.fold_context(f)
        memo_path=OUT/f"pairs_f{f}.npz"
        memo=ExactPairOCFMemo(memo_path if memo_path.exists() else common.OUT/memo_path.name)
        memo.path=memo_path
        fold=report["folds"][str(f)]={}
        cells=[]
        for mouse in stroke.MICE:
            path=OUT/f"f{f}_{mouse}.npz"
            if path.exists():
                with np.load(path) as z:
                    result=dict(z)
                settings=json.loads(str(result.pop("settings")))
            else:
                raw,_=stroke.mouse_raw(ctx,mouse)
                data=np.stack([common.feature_windows(d,common.COARSE) for d in raw])
                folder=CACHE/path.stem
                folder.mkdir(exist_ok=True,parents=True)
                settings=tune(ctx,data,folder,memo)
                result=outer(ctx,mouse,data,folder,settings,memo)
                joint.gate.checkpoint(path,dict(**result,settings=np.asarray(json.dumps(settings))))
            cells.append(result)
            fold[mouse]=dict(settings=settings,arms=common.summary([result],SEED+f,ARMS))
            print(f,mouse,"outer done",flush=True)
            stroke.save_json(dest,report)
        fold["pooled"]=common.summary(cells,SEED+f,ARMS)
        stroke.save_json(dest,report)
    report["promotion_gate_pass"]={arm:len(report["folds"])==2 and all(
        cell["pooled"][arm]["exact_ocf"]["delta_mean"]>=.30 and cell["pooled"][arm]["exact_ocf"]["z"]>=2.5
        for cell in report["folds"].values()) for arm in ARMS}
    report["wall_s"]=time.monotonic()-start
    stroke.save_json(dest,report)


if __name__=="__main__":
    main()
