"""EXP210/211. Unlabeled held-day stimulus offsets and full soft readout adaptation."""
import sys
import json
from itertools import product
from multiprocessing import get_context
import numpy as np
import torch
from scripts import exp208_encoder as e
from scripts import exp209_decode as d


def load_model(f,mouse):
    model = e.Encoder(134 if mouse=="mice1" else 78,5)
    state = torch.load(e.cache/f"final_f{f}_{mouse}_5.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval().to(e.device)


def target(f,mouse):
    fold = e.load_fold_ids(f)
    y = e.load_day(mouse,fold.heldout_session,5)[fold.seen]
    z = (y-y.mean((0,1)))/y.std((0,1)).clip(.05)
    noise = e.covariance(z[None])
    reg = .70*noise+np.diag(.30*np.diag(noise)+.01)
    v,q = np.linalg.eigh(reg)
    w = (q/v.clip(.01)**.5)@q.T
    return z,w


def day_weights(f,mouse):
    fold = e.load_fold_ids(f)
    days = [int(day[-1]) for day in fold.train_sessions]
    gaps = abs(np.array(days)-int(fold.heldout_session[-1]))
    weight = 1./gaps**2 if mouse=="mice1" else np.ones(3)
    return weight.astype("f")/weight.sum()


def shifted_templates(model,images,weight,dx,dy):
    estimated = e.predict(model,e.shifted(images,dx,dy),augment=False)
    mu = np.einsum("s,snd->nd",weight,estimated)
    return mu-mu.mean(0)


def grid(f,mouse):
    # Compare target cross-half signal covariance with predicted signal covariance.
    # Covariance is invariant to the hidden target row permutation.
    checkpoint = e.cache/f"grid_f{f}_{mouse}.npz"
    model = load_model(f,mouse)
    y,w = target(f,mouse)
    a,b = y[:,:2].mean(1)@w,y[:,2:].mean(1)@w
    cross = (a.T@b+b.T@a)/(2*len(a))
    weight = day_weights(f,mouse)
    images = e.tensor(e.get_data(f,mouse,5)[0][:,None].astype("f")/255)
    offsets = list(product(range(-6,7),repeat=2))
    scores = list(np.load(checkpoint)["scores"]) if checkpoint.exists() else []
    for k in range(len(scores),len(offsets)):
        mu = shifted_templates(model,images,weight,*offsets[k])@w
        cov = mu.T@mu/len(mu)
        scores.append(float((cov*cross).sum()/(np.linalg.norm(cov)*np.linalg.norm(cross)+1e-9)))
        if (k+1)%13==0:
            e.save(checkpoint,scores=np.asarray(scores))
            print(f,mouse,"offsets",k+1,offsets[int(np.argmax(scores))],flush=True)
    best = offsets[int(np.argmax(scores))]
    base = shifted_templates(model,images,weight,0,0)
    aligned = shifted_templates(model,images,weight,*best)
    return best,base,aligned


def time_views(f,mouse):
    fold = e.load_fold_ids(f)
    units = 134 if mouse=="mice1" else 78
    path = e.paths.official / f"train/{mouse}/{fold.heldout_session}.npz"
    with np.load(path) as z:
        ptr,times,unit,labels,ids = [z[k] for k in ("trial_ptr","spike_samples","unit_index","target","sample_ids")]
    order = np.lexsort((ids.astype(str),labels))
    np.testing.assert_array_equal(labels[order],np.repeat(np.arange(2748),4))
    trial = np.repeat(np.arange(len(labels),dtype="i"),np.diff(ptr))
    views = []
    for shift in (-20,-10,0,10,20):
        bins = (times.astype("i")+shift*30-1200)//1260
        mask = (bins>=0)&(bins<5)
        index = (trial[mask]*units+unit[mask])*5+bins[mask]
        raw = np.bincount(index,minlength=len(labels)*units*5).reshape(len(labels),-1)
        y = np.sqrt(raw[order].reshape(2748,4,-1)[fold.seen].astype("f")+.375)
        views.append((y-y.mean((0,1)))/y.std((0,1)).clip(.05))
    return np.mean(views,0)


def adapt(f,mouse,mu,offset,y,w):
    model = load_model(f,mouse)
    model.requires_grad_(False)
    images = e.tensor(e.get_data(f,mouse,5)[0][:,None].astype("f")/255)
    features = e.tensor(e.predict(model,e.shifted(images,*offset),False,features=True))
    prior = e.tensor(day_weights(f,mouse))
    init = [model.mask+(model.dm*prior[:,None,None]).sum(0),
            model.channel+(model.dc*prior[:,None,None,None]).sum(0),
            (model.gain*prior[:,None,None]).sum(0),(model.bias*prior[:,None,None]).sum(0)]
    adapt_params = [torch.nn.Parameter(a.clone()) for a in init]
    reg = 10 if mouse=="mice1" else 30
    precision = e.tensor(w)
    rng = np.random.default_rng(e.SEED+f)
    def read(x):
        mask,channel,gain,bias = adapt_params
        dot = (x@mask.T).transpose(1,2)
        return ((dot.unsqueeze(-1)*channel).sum(-2)@model.time*gain+bias).flatten(1)
    def train_step(source,template,epochs):
        # All rows participate. The template for each glyph is a probability-weighted
        # population response using the unlabeled block posterior.
        p = d.sinkhorn(d.likelihood(source@w,template@w,np.full(w.shape[0],.25,dtype="f")),4)
        soft = e.tensor((p.T@source)/p.sum(0)[:,None].clip(.01))
        opt = torch.optim.Adam(adapt_params,lr=.0004)
        for _ in range(epochs):
            for ids in np.array_split(rng.permutation(e.N),10):
                ix = torch.as_tensor(ids,device=e.device)
                diff = (read(features[ix])-soft[ix])@precision
                penalty = sum((a-b).square().mean() for a,b in zip(adapt_params,init))
                loss = diff.square().mean()+reg*penalty
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            result = torch.cat([read(batch) for batch in features.split(128)]).cpu().numpy()
            return result-result.mean(0)
    checkpoint = e.cache/f"slot_{f}_{mouse}.pt"
    pred = mu
    done = 0
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location="cpu",weights_only=True)
        for param,value in zip(adapt_params,state["params"]):
            with torch.no_grad():
                param.copy_(value)
        rng.bit_generator.state = json.loads(state["rng"])
        pred = state["pred"].numpy()
        done = state["round"]
    for i in range(done,10 if mouse=="mice1" else 1):
        pred = train_step(y.mean(1),pred,80)
        assert np.isfinite(pred).all()
        tmp = checkpoint.with_suffix(".partial")
        torch.save(dict(params=[p.detach().cpu() for p in adapt_params],pred=torch.from_numpy(pred),
                        rng=json.dumps(rng.bit_generator.state),round=i+1),tmp)
        tmp.replace(checkpoint)
        print("adaptation",f,mouse,i+1,flush=True)
    return pred


def run(phase):
    variants = ("zero","spatial","spatiotemporal") if phase==210 else ("adapted",)
    with get_context("spawn").Pool(5) as pool:
        for f in (0,1):
            scorer = d.Exact(f,pool)
            for mouse in e.mice:
                if all((e.cache/f"e{phase}{v}_f{f}_{mouse}.npz").exists() for v in variants):
                    continue
                y,w = target(f,mouse)
                order = np.random.default_rng(21000+f*10+int(mouse[-1])).permutation(e.N)
                y = y[order]
                best,base,shifted = grid(f,mouse)
                for v in variants:
                    if (e.cache/f"e{phase}{v}_f{f}_{mouse}.npz").exists():
                        continue
                    x = time_views(f,mouse)[order] if v=="spatiotemporal" else y
                    mu = base if v=="zero" else shifted
                    if v=="adapted":
                        mu = adapt(f,mouse,mu,best,x,w)
                    logits = d.likelihood(x.mean(1)@w,mu@w,np.full(w.shape[0],.25,dtype="f"))
                    prob = d.sinkhorn(logits,2)[order.argsort()]
                    d.evaluate(f,mouse,phase,scorer,[prob],dict(offset=best if v!="zero" else (0,0),
                               transductive=True),task=2,suffix=v)
    for v in variants:
        d.summarize(phase,v)


if __name__ == "__main__":
    run(int(sys.argv[1]))
