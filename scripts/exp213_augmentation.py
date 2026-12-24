"""Cross-fit public Task 1 labels from fold-only teachers, evaluate transfer to Task 3."""
from copy import deepcopy
from multiprocessing import get_context
import numpy as np
import torch
from scripts import exp208_encoder as e
from scripts import exp209_decode as d
from scripts.exp210_spatial import load_model


def public_counts(mouse, day):
    path = e.paths.official / f"test/task1/{mouse}/{day}.npz"
    units = 134 if mouse=="mice1" else 78
    with np.load(path) as z:
        ptr,timepoints,unit = (z[k] for k in ("trial_ptr","spike_samples","unit_index"))
        assert np.all(np.diff(z["group_ptr"])==20)
    trial = np.repeat(np.arange(len(ptr)-1,dtype="i"),np.diff(ptr))
    b = (timepoints.astype("i")-1200)//1260
    mask = (b>=0)&(b<5)
    index = (trial[mask]*units+unit[mask])*5+b[mask]
    counts = np.bincount(index,minlength=340*20*units*5).reshape(340,20,units*5)
    return np.sqrt(counts.astype("f")+.375)


def transfer(f,mouse,replay_only=False):
    arm = 'replay' if replay_only else 'aug'
    path = e.cache/f"{arm}_f{f}_{mouse}.npz"
    if path.exists():
        with np.load(path) as z:
            return z["pred"],float(z["agreement"])
    seed = e.SEED+f+int(mouse[-1])
    rng = np.random.default_rng(seed)
    model = load_model(f,mouse)
    images,raw = e.get_data(f,mouse,5)
    seen = e.tensor(images[:,None].astype("f")/255)
    y = e.standardize(raw[:,:,:3],raw)[:,:,:3]
    w = e.tensor(e.whiten(y))
    # The public teacher uses only this fold's seen neurons and training repeats.
    bank = e.tensor(np.load(e.cache/"source_han340.npy")[:,None].astype("f")/255)
    mu = e.predict(model,bank)
    days = e.load_fold_ids(f).train_sessions
    trials = np.stack([public_counts(mouse,day) for day in days])
    assignments = []
    for start in (0,10):
        half = trials[:,:,start:start+10]
        z = e.standardize(half,half).mean(2)
        assignments.append(np.stack([d.sinkhorn(d.likelihood(q,m,np.full(m.shape[1],.1,dtype="f")),1.5)
                                      for q,m in zip(z,mu)]))
    agreement = float((assignments[0].argmax(2)==assignments[1].argmax(2)).mean())
    aux = deepcopy(model)
    aux.core = model.core
    common = list(model.parameters())
    extra = [p for name,p in aux.named_parameters() if not name.startswith("core.")]
    opt = torch.optim.AdamW(common+extra,lr=.00015,weight_decay=1e-4)
    for epoch in range(10):
        # Assignment from one half predicts the other half, with source replay.
        teacher = assignments[epoch%2]
        opposite = trials[:,:,10:] if epoch%2==0 else trials[:,:,:10]
        target = e.standardize(opposite,opposite).mean(2)
        soft = e.tensor(teacher.transpose(0,2,1)@target / teacher.sum(1)[:,:,None].clip(.01))
        certainty = e.tensor(teacher.max(1).clip(.01))
        model.train()
        for ids in np.array_split(rng.permutation(340),6):
            replay = rng.choice(e.N,len(ids),replace=False)
            source = e.tensor(y[:,replay,rng.integers(3)])
            obs = model(seen[torch.as_tensor(replay,device=e.device)])
            idx = torch.as_tensor(ids,device=e.device)
            loss = ((obs-source)@w).square().mean()
            if not replay_only:
                extra_loss = ((aux(bank[idx])-soft[:,idx])@w).square().mean(-1)
                loss = loss+2*(extra_loss*certainty[:,idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    pred = e.predict(model,seen)
    e.save(path,pred=pred,agreement=np.array(agreement))
    return pred,agreement


def run():
    with get_context("spawn").Pool(5) as pool:
        for f in (0,1):
            scorer = d.Exact(f,pool)
            for mouse in e.mice:
                for variant in ("replay",""):
                    if (e.cache/f"e213{variant}_f{f}_{mouse}.npz").exists():
                        continue
                    pred,agreement = transfer(f,mouse,replay_only=bool(variant))
                    logits,temp,meta = d.t3_logits(f,mouse,213,override=pred)
                    meta.update(half_id=agreement,transductive=(variant==""))
                    d.evaluate(f,mouse,213,scorer,[d.sinkhorn(l,temp) for l in logits],meta,suffix=variant)
    d.summarize(213,"replay")
    d.summarize(213)


if __name__=="__main__":
    run()
