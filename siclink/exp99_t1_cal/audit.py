"""CPU-only R16 calibration for the frozen exp85 Task 1 input matrices."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from scripts.exp40_portable import pair_utility_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))
from src.ocf.score import score


OUT = ROOT / "runs/exp99_t1_cal"
CACHE = ROOT / ".cache_tmp/exp99_t1_cal"
READ = ROOT / ".cache_tmp"
RUNS = ROOT / "runs"
TAUS = (.06,.08,.10,.12,.15,.18,.22)
NOISE = (.25,.4,.6,.8,1.,1.3)
WEIGHTS = (.3,.5,.7,.85,1.)
MICE = ("mice1","mice2")
SEEDS = (2026, 2087, 2191)


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def array(path):
    return np.load(path, allow_pickle=False)


def posterior(l, tau):
    x = l - l.mean(1, keepdims=True)
    x -= x.mean(0)
    scale = max(float(np.median(x.std(1)))*tau, 1e-5)
    k = np.exp(np.clip((x-x.max(1,keepdims=True))/scale,-60,0))
    v = np.ones(len(x))
    for _ in range(80):
        u = 1/np.maximum(k@v,1e-30)
        v = 1/np.maximum(k.T@u,1e-30)
        v /= v.mean()
    p = k*v
    return (p/p.sum(1,keepdims=True)).astype("f")


def scaled(l):
    x = l-l.mean(1,keepdims=True)
    x -= x.mean(0)
    return x/max(float(np.median(x.std(1))), 1e-5)


@lru_cache(maxsize=1)
def font():
    return ImageFont.truetype(str(READ/"fonts/NotoSansSC-Regular.otf"),1600)


def hi_res(codes):
    pix = []
    ft = font()
    for c in codes:
        ch = chr(int(c))
        x,y,x2,y2 = ft.getbbox(ch)
        im = Image.new("L",(max(1,x2-x),max(1,y2-y)))
        ImageDraw.Draw(im).text((-x,-y),ch,fill=255,font=ft)
        im = im.crop(im.getbbox())
        pad = Image.new("L",(2000,2000))
        pad.paste(im,((2000-im.width)//2,(2000-im.height)//2))
        pix.append((np.asarray(pad.resize((64,64),Image.Resampling.LANCZOS)) >=128).astype("B")*255)
    return np.stack(pix)


def centered(l):
    x = l.astype("d")
    return (x-x.mean(1,keepdims=True)-x.mean(0)+x.mean()).astype("f")


def load(f):
    ref = json.loads((RUNS/"exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    with array(READ/f"exp84_v3/cache_decode_f{f}.npz") as z:
        logits, truth, msi, unseen = [z[k] for k in ("logits","truth","msi","unseen")]
    twin = array(READ/f"exp85_stage1/L84_f{f}_cpu.npy")
    ratio = np.mean([centered(a).std() for a in logits])/np.mean([centered(a).std() for a in twin])
    twin = (twin.astype("d")*ratio).astype("f")
    mix = []
    for i, (m, _) in enumerate(msi):
        base = logits[i].astype("d")
        alpha = ref["selects"]["iso"][MICE[m]]["alpha"]
        combined = ((1-alpha)*base+alpha*twin[i].astype("d")).astype("f").astype("d")
        mix.append((combined*(base.std()/(combined.std()+1e-6))).astype("f"))
    imgs = array(ROOT/"data/official_dataset/train/pictures.npz")["images"][unseen]
    codes = array(RUNS/"exp56_render_transfer/mapping.npz")["code"][unseen]
    pix = hi_res(codes)
    published = array(RUNS/"exp56_render_transfer/rendered.npz")["published"].reshape(2,340,64,64)[f-4]
    with array(RUNS/f"exp44_unseen_utility/forest_f{f}.npz") as forest:
        u = pair_utility_matrix(published, dict(forest))
    pool = []
    rng = np.random.default_rng(3416+f)
    for m in range(2):
        label = rng.permutation(340)
        chosen = [mix[i][np.argsort(truth[i])] for i in range(8) if msi[i,0]==m]
        pool.append((np.mean(chosen,axis=0)[label],label))
    return pool, u, pix, imgs


def assignments(work, strength, n, seed, executor):
    def one(i):
        rng=np.random.default_rng(np.random.SeedSequence([seed,i]))
        return linear_sum_assignment(work+strength*rng.gumbel(size=work.shape),maximize=True)[1]
    result=np.zeros(work.shape,"f")
    for ix in executor.map(one,range(n)):
        result[np.arange(len(ix)),ix] += 1/n
    return result


def native(batch):
    prediction, reference = batch
    return score(prediction,reference,device="cpu")


def exact(picks, labels, pix, imgs, memo, executor):
    choice = np.stack(picks)
    pair = np.column_stack((choice.ravel(), np.broadcast_to(labels,choice.shape).ravel()))
    missing = np.unique(pair[~np.isfinite(memo[pair[:,0],pair[:,1]])],axis=0)
    if len(missing):
        p, g = pix.astype("f")/255, imgs>=128
        for start in range(0,len(missing),128):
            z = missing[start:start+128]
            blocks = [a for a in np.array_split(z,min(4,len(z))) if len(a)]
            obs = np.concatenate(list(executor.map(native,((p[a[:,0]],g[a[:,1]]) for a in blocks))))
            memo[z[:,0],z[:,1]] = obs
    return memo[choice,labels][:,np.argsort(labels)]


def stats(a,b):
    d = np.mean(a-b,axis=0)
    rng=np.random.default_rng(99)
    boot = d[rng.integers(len(d),size=(2000,len(d)))].mean(1)
    return {"delta":float(d.mean()),"z":float(d.mean()/max(boot.std(ddof=1),1e-12)),
            "ci95":np.quantile(boot,[.025,.975]).tolist()}


def grid(f, models, scorer, assignments_pool, native_pool):
    blocks,u,pix,imgs=models
    keys = [("sinkhorn",t,0,0) for t in TAUS] + [("gumbel",*cfg) for cfg in product(TAUS,NOISE,WEIGHTS)]
    scores = []
    for m,(l,truth) in enumerate(blocks):
        work = scaled(l).astype("d")
        p = {tau:posterior(l,tau) for tau in TAUS}
        packed = {}
        groups = {}
        for t,g,w in product(TAUS,NOISE,WEIGHTS):
            groups.setdefault(round(t*g,9),[]).append((t,g,w))
        for strength, variants in groups.items():
            z = assignments(work,strength,256,2026+m,assignments_pool)
            for t,g,w in variants:
                packed[("gumbel",t,g,w)] = (((1-w)*p[t]+w*z)@u.T).argmax(1)
        picks=[(p[k[1]]@u.T).argmax(1) if k[0]=="sinkhorn" else packed[k] for k in keys]
        scores.append(exact(picks,truth,pix,imgs,scorer,native_pool))
        print(f"f{f} mouse {m+1}: evaluated {len(picks)} configurations",flush=True)
    return keys, np.stack(scores,axis=1)


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    inputs={f:load(f) for f in (4,5)}
    prior=json.loads((RUNS/"innovative1/INN1_A_t1_audit.json").read_text())
    status={"ALLOW_KAGGLE_SUBMIT":False,"r16":{},"public":{"status":"exact_arm_b_half_logits_unavailable"},
            "render":{"L79_input":"published Noto candidate bitmaps with CAND_BITS parity asserted in exp85 source",
                      "JointTwinV4_input":"48x48 contour tensor from exp79 high-resolution Noto glyphs",
                      "final_png":"exp85 writer uses hires from exp79; no direct submission archive access"},
            "pooling":"Label-aligned R16 diagnostic; the four recordings were aligned with known glyph IDs before pooling."}
    with ThreadPoolExecutor(max_workers=4) as ap, ProcessPoolExecutor(max_workers=4) as cp:
        memos={f:np.full((340,340),np.nan) for f in inputs}
        tables={}
        for f,bundle in inputs.items():
            path=CACHE/f"grid_f{f}.npz"
            if path.exists():
                with array(path) as z:
                    keys=[tuple(json.loads(k)) for k in z["keys"]]
                    values=z["values"]
                    memos[f]=z["memo"]
            else:
                keys,values=grid(f,bundle,memos[f],ap,cp)
                np.savez_compressed(path,keys=[json.dumps(v) for v in keys],values=values,memo=memos[f])
            tables[f]=(keys,values)
        for f,(blocks,u,pix,imgs) in inputs.items():
            keys, values=tables[f]
            inner, ref=tables[9-f]
            top=lambda kind: max((i for i,k in enumerate(inner) if k[0]==kind),key=lambda i:ref[i].mean())
            iopt, iblend = top("sinkhorn"), top("gumbel")
            fixed_tau=prior["frozen_blend"][1]*.22
            fixed_scale,fixed_w=prior["frozen_blend"][2:4]
            rows, seeding = [], []
            for m,(l,truth) in enumerate(blocks):
                sk=posterior(l,fixed_tau)
                z=assignments(scaled(l)*np.float32(1/fixed_tau),fixed_scale,64,3420+f+m,ap)
                prior_opt=posterior(l,prior["frozen_opt"][1]*.22)
                old=[(prior_opt@u.T).argmax(1)]
                old.append((((1-fixed_w)*sk+fixed_w*z)@u.T).argmax(1))
                rows.append(exact(old,truth,pix,imgs,memos[f],cp))
                _,tau,noise,w=inner[iblend]
                base=posterior(l,tau)
                checks=[]
                for seed in SEEDS:
                    prob=assignments(scaled(l).astype("d"),round(tau*noise,9),256,seed+m,ap)
                    checks.append(((base*(1-w)+w*prob)@u.T).argmax(1))
                seeding.append(exact(checks,truth,pix,imgs,memos[f],cp))
            previous=np.stack(rows,axis=1)
            names={"shipped_sk_0.22":values[keys.index(("sinkhorn",.22,0,0))],
                   "tuned_sinkhorn":values[iopt],"gumbel_blend_r4_k64":previous[1],"gumbel_blend_r16_k256":values[iblend]}
            earlier=float((previous[1]-previous[0]).mean())
            status["r16"][str(f)]={"tuning_fold":9-f,"tau":inner[iopt][1],"gumbel":inner[iblend][1:],
                "prior_matched_comparator_delta":earlier,
                "prior_delta_parity": abs(earlier-prior["r16"][str(f)]["f0_frozen"]["gumbel_blend"]["vs_opt_tau"]["delta_mean"])<.001,
                "seed_sd":float(np.std(np.mean(seeding,axis=(0,2)),ddof=1)),
                "decoders":{name:{"m1":float(a[0].mean()),"m2":float(a[1].mean()),"mean":float(a.mean()),
                                   "vs_shipped":stats(a,names["shipped_sk_0.22"]),
                                   "vs_tuned":stats(a,names["tuned_sinkhorn"])} for name,a in names.items()}}
            status["r16"][str(f)]["seed_gate"]=status["r16"][str(f)]["seed_sd"] < .04
            atomic(OUT/"REPORT_t1_gumbel_cal.json",status)
    status["public"]["prior_observed"]=prior["public"]
    status["public"]["reason"]="Public_L79_R10a/b caches are exp79-only. The exp85 fused half logits and the half identities were not retained."
    atomic(OUT/"REPORT_t1_gumbel_cal.json",status)


if __name__ == "__main__":
    run()
