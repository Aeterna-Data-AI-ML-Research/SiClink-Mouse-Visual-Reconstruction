"""Full-fold Gaussian likelihood, calibrated posterior and empirical-Bayes ablations."""
import json
import sys
import time
from multiprocessing import get_context
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp
from scripts import exp208_encoder as enc
from siclink.exp121_core.common import util_t2,util_t3
from siclink.metrics import eval_ocf_uint8
from siclink.paired_gate import paired_sample_bootstrap_z

cache, out, paths = enc.cache, enc.out, enc.paths
N = enc.N


def write(path, data):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def grouped(new,old,n=N):
    return dict(rows=len(new),control=float(old.mean()),candidate=float(new.mean()),
                **paired_sample_bootstrap_z(new.reshape(-1,n).mean(0),old.reshape(-1,n).mean(0),seed=enc.SEED))


def score_block(pair):
    return eval_ocf_uint8(*pair)


class Exact:
    def __init__(self, f, pool):
        self.pool = pool
        self.table = np.full((2748,2748),np.nan,dtype="f")
        np.fill_diagonal(self.table,100)
        self.path = cache / f"scores_f{f}.npz"
        for p in [paths.runs/f"bowen_calibrated/pairs_f{f}_mice{mi}.npz" for mi in [1,2]] + [
                paths.runs/f"t2_shift_stable_pseudo/f{f}/pairs.npz",self.path]:
            if p.exists():
                with np.load(p) as z:
                    self.table[z["i"],z["j"]] = z["v"]
        self.pix = np.uint8(np.load(paths.official/"train/pictures.npz")["images"]>=128)*255

    def __call__(self, pred, gt):
        pairs = np.unique(np.stack((pred,gt),1),axis=0)
        missing = pairs[np.isnan(self.table[pairs[:,0],pairs[:,1]])]
        print("exact pairs to score",len(missing),flush=True)
        for k in range(0,len(missing),1200):
            batch = missing[k:k+1200]
            tasks = [(self.pix[b[:,0]],self.pix[b[:,1]]) for b in np.array_split(batch,(len(batch)+15)//16)]
            values = np.concatenate(self.pool.map(score_block,tasks,chunksize=1))
            self.table[batch[:,0],batch[:,1]] = values
            i,j = np.where(np.isfinite(self.table))
            enc.save(self.path,i=i.astype("i"),j=j.astype("i"),v=self.table[i,j])
        scores = self.table[pred,gt]
        assert np.isfinite(scores).all()
        return scores


def sinkhorn(logits,temp=2):
    x = logits/temp
    k = np.exp((x-x.max(1,keepdims=True)).clip(-75,0)).astype("f")
    v = np.ones(len(k),dtype="f")
    for _ in range(40):
        u = 1/(k@v).clip(1e-25)
        v = 1/(k.T@u).clip(1e-25)
        v /= v.mean()
    p = k*v
    return p/p.sum(1,keepdims=True).clip(1e-30)


def likelihood(q,mu,var):
    weighted = mu / var.clip(.02)
    return q @ weighted.T - .5*(mu*weighted).sum(1)


def other(x):
    return (x.sum(0,keepdims=True)-x)/(len(x)-1)


def calibrate(x, proxy, hold):
    fit = np.setdiff1d(np.arange(N), hold)
    s = enc.covariance(x[:,fit,:2])
    ref = proxy[:,fit].reshape(-1,x.shape[-1])
    ref -= ref.mean(0)
    _, basis = eigh(ref.T@ref/len(ref),.7*s+np.diag(.3*np.diag(s)+.005))
    v = (basis*(s@basis)).sum(0).clip(.02)
    # Independent halves for slope fitting and selection of temperature and kappa.
    calibration, check = np.array_split(hold,2)
    p = proxy @ basis
    y = x[:,:,2] @ basis

    def coefficients(rows):
        a,b = p[:,rows],y[:,rows]
        u,w = a.mean((0,1)),b.mean((0,1))
        slope = (((a-u)*(b-w)).mean((0,1))/((a-u).var((0,1))+.001)).clip(0,3)
        intercept = w-slope*u
        err = (b-intercept-a*slope).var((0,1))
        return intercept,slope,(err-v).clip(0)

    intercept,slope,h = coefficients(calibration)
    nll = []
    for kappa in (0.,.5,1.,2.):
        l = np.stack([likelihood(t[check],intercept+mu[check]*slope,v+kappa*h) for t,mu in zip(y,p)])
        for temp in (.75,1.,1.5,2.,3.):
            z = l/temp
            nll.append((float((logsumexp(z,axis=-1)-np.diagonal(z,axis1=1,axis2=2)).mean()),temp,kappa))
    loss,temp,kappa = min(nll)
    intercept,slope,h = coefficients(hold)
    return basis,intercept,slope,h,temp,kappa,loss


def eb_weights(x,proxy,hold,basis,intercept,slope):
    emp = x[:,:,:2].mean(2) @ basis
    features = np.stack([proxy@basis*slope+intercept,emp,other(emp)],axis=-1)[:,hold]
    truth = x[:,hold,2]@basis
    residual = (features-truth[...,None]).reshape(-1,basis.shape[1],3)
    cov = np.einsum('ndk,ndl->dkl',residual,residual)/len(residual)
    # Nonnegative minimum prediction-error variance weights per direction.
    # Shrink the noisy directional covariance toward the pooled one.
    cov = .9*cov+.1*cov.mean(0)
    grid = np.array([(i,j,20-i-j) for i in range(21) for j in range(21-i)],dtype="f")/20
    errors = np.einsum("gi,dij,gj->dg",grid,cov,grid)
    return grid[errors.argmin(1)]


def inputs(f,mouse,bins=5):
    _, raw = enc.get_data(f,mouse,bins)
    with np.load(cache/f"fit_f{f}_{mouse}_{bins}.npz") as z:
        hold,proxy,mean = z["hold"],z["proxy"],z["pred"]
    fit = np.setdiff1d(np.arange(N),hold)
    x = enc.standardize(raw[:,fit,:2],raw)
    final = enc.standardize(raw[:,:,:3],raw)
    return x,final,hold,proxy,mean


def latency_weights(train,bins):
    # Estimate each unit's latency from repeat-reproducible energy on training
    # trials. No peak picking on the single-trial evaluation response.
    centered = train-train.mean(1,keepdims=True)
    n = train.shape[2]
    reliability = ((centered.sum(2)**2 - (centered**2).sum(2))/(n*(n-1))).mean((0,1))
    signal = reliability.reshape(-1,bins).clip(0)
    peak = signal.argmax(1)
    lag = np.arange(bins)[None]-peak[:,None]
    kernel = np.exp(-.5*(lag/1.5)**2)
    confidence = signal.max(1,keepdims=True)/(signal.max(1,keepdims=True)+.05)
    w = 1+confidence*(kernel-kernel.mean(1,keepdims=True))
    return np.sqrt(w.ravel()).astype('f'), (40+(peak+.5)*210/bins).tolist()


def t3_logits(f,mouse,phase,bins=5,override=None,latency=False):
    x,final,hold,proxy,mean = inputs(f,mouse,bins)
    if override is not None:
        mean = override
    s = enc.covariance(final[:,:,:3])
    meta = {}
    if phase==208:
        var = np.diag(s).clip(.05)
        q,mu,temp = final[:,:,3],mean,2.
    else:
        basis,a,b,h,temp,kappa,nll = calibrate(x,proxy,hold)
        q = final[:,:,3]@basis
        var = (basis*(s@basis)).sum(0).clip(.02)+kappa*h
        mu = mean@basis*b+a
        meta = dict(temp=temp,kappa=kappa,inner_nll=nll,median_slope=float(np.median(b)))
        if phase in (212,213,215):
            w = eb_weights(x,proxy,hold,basis,a,b)
            emp = final[:,:,:3].mean(2)@basis
            mu = mu*w[:,0]+emp*w[:,1]+other(emp)*w[:,2]
            meta["mean_eb_weights"] = w.mean(0).tolist()
            if latency:
                scale,peaks = latency_weights(final[:,:,:3],bins)
                # Apply a fixed precision taper to the squared residual in
                # original neuron-time coordinates, then transform it back.
                mapping = np.linalg.solve(basis,scale[:,None]*basis)
                q,mu = q@mapping,mu@mapping
                meta["unit_peak_ms"] = peaks
    logits = [likelihood(day,template,var) for day,template in zip(q,mu)]
    return np.stack(logits),temp,meta


def evaluate(f,mouse,phase,scorer,probs,meta,task=3,suffix=""):
    dest = cache/f"e{phase}{suffix}_f{f}_{mouse}.npz"
    ids = enc.load_fold_ids(f).seen
    if task==3:
        ref = np.load(paths.runs/f"exp70_union_reranker/f{f}_{mouse}.npz")
        truth,ctrl = ref["truth"],ref["score"]
        assert len(ctrl)==7224
        np.testing.assert_array_equal(truth,np.tile(ids,3))
        u = util_t3(f)
    else:
        ref = np.load(paths.runs/f"t2_shift_stable_pseudo/f{f}/{mouse}_day3.npz")
        truth,ctrl = ids,ref["exp192_score"]
        assert len(ctrl)==2408
        np.testing.assert_allclose(ctrl,np.load(paths.runs/f"exp192_t2_window_tta/f{f}/outer_per_sample.npz")[f"tta_shift5_{mouse}"],atol=1e-4)
        u = util_t2(f)
    hits,top,pred = [],[],[]
    for p in probs:
        assert p.shape==(N,N) and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1),1.,atol=1e-4)
        hits.append((np.argpartition(p,-100,axis=1)[:,-100:]==np.arange(N)[:,None]).any(1))
        top.append(p.argmax(1)==np.arange(N))
        pred.append(ids[(p@u.T).argmax(1)])
    pred = np.concatenate(pred)
    assert pred.shape==truth.shape
    values = scorer(pred,truth)
    enc.save(dest,score=values,old=ctrl,hit=np.concatenate(hits),top=np.concatenate(top),pred=pred,
             truth=truth,metadata=np.array(json.dumps(meta)))
    print(dest.stem,"OCF",float(values.mean()),"control",float(ctrl.mean()),flush=True)


def summarize(phase,suffix=""):
    report = dict(phase=phase,variant=suffix,ALLOW_KAGGLE_SUBMIT=False,folds={})
    for f in (0,1):
        cells = {}
        data = []
        for mouse in enc.mice:
            with np.load(cache/f"e{phase}{suffix}_f{f}_{mouse}.npz") as z:
                row = dict(z)
            cells[mouse] = dict(**grouped(row["score"],row["old"]),recall100=float(row["hit"].mean()),
                                top1=float(row["top"].mean()),meta=json.loads(str(row["metadata"])))
            data.append(row)
        def cat(k):
            return np.concatenate([v[k] for v in data])
        cells["pooled"] = dict(**grouped(cat("score"),cat("old")),recall100=float(cat("hit").mean()),
                               top1=float(cat("top").mean()))
        print(phase,f,cells["pooled"],flush=True)
        report["folds"][str(f)] = cells
    report["gate"] = all(c["pooled"]["delta_mean"]>=.30 and c["pooled"]["z"]>=2.5 for c in report["folds"].values())
    write(out/f"exp{phase}{suffix}.json",report)


def run(phase):
    bins = 10 if phase==215 else 5
    variants = ("","multiscale","latency","multiblend") if phase==215 else (("","blend") if phase==212 else ("",))
    for f in (0,1):
        for mouse in enc.mice:
            if all((cache/f"e{phase}{s}_f{f}_{mouse}.npz").exists() for s in variants):
                continue
            path = cache/f"fit_f{f}_{mouse}_{bins}.npz"
            if phase==209:
                path = cache/f"e208_f{f}_{mouse}.npz"
            print("waiting for",path.name,flush=True)
            start = time.monotonic()
            while not path.is_file():
                if time.monotonic()-start>2400:
                    raise TimeoutError(path)
                time.sleep(10)
            logits,temp,meta = t3_logits(f,mouse,phase,bins)
            with get_context("spawn").Pool(5) as pool:
                scorer = Exact(f,pool)
                for suffix in variants:
                    if (cache/f"e{phase}{suffix}_f{f}_{mouse}.npz").exists():
                        continue
                    x,t,config = logits,temp,meta
                    if suffix=="blend":
                        baseline = np.load(paths.runs/f"exp166_t3_hungarian/cache/revised_f{f}_{mouse}.npz")["revised"]
                        assert baseline.shape==logits.shape
                        probs = [0.5*p+0.5*sinkhorn(l,temp) for p,l in zip(baseline,logits)]
                        evaluate(f,mouse,phase,scorer,probs,dict(**config,exp70_weight=.5),suffix=suffix)
                        continue
                    if suffix in ("multiscale","multiblend"):
                        slow,st,sm = t3_logits(f,mouse,212)
                        x,t = (logits/temp+slow/st)*.5,1.
                        config = dict(fast=meta,slow=sm)
                    if suffix=="multiblend":
                        baseline = np.load(paths.runs/f"exp166_t3_hungarian/cache/revised_f{f}_{mouse}.npz")["revised"]
                        probs = [0.5*p+0.5*sinkhorn(l,t) for p,l in zip(baseline,x)]
                        evaluate(f,mouse,phase,scorer,probs,dict(**config,exp70_weight=.5),suffix=suffix)
                        continue
                    if suffix=="latency":
                        x,t,config = t3_logits(f,mouse,phase,bins,latency=True)
                    evaluate(f,mouse,phase,scorer,[sinkhorn(l,t) for l in x],config,suffix=suffix)
    for suffix in variants:
        summarize(phase,suffix)


if __name__=="__main__":
    run(int(sys.argv[1]))
