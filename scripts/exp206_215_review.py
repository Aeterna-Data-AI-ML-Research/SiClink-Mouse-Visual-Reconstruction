"""Validate the completed ladder and produce the quantitative appendix."""
import json
import hashlib
from pathlib import Path
import numpy as np
from siclink.paths import ALLOW_KAGGLE_SUBMIT,load_paths
from siclink.paired_gate import paired_sample_bootstrap_z
assert ALLOW_KAGGLE_SUBMIT is False
root=load_paths().root
cache=root/".cache_tmp/exp206_215"
out=root/"runs/exp206_215"


def atomic(path,text):
    tmp=path.with_suffix(".partial")
    tmp.write_text(text)
    tmp.replace(path)


def read(name):
    return json.loads((out/f"{name}.json").read_text())


def source(task,fold,mouse):
    if task==3:
        return np.load(root/f"runs/exp70_union_reranker/f{fold}_{mouse}.npz")["score"]
    return np.load(root/f"runs/exp192_t2_window_tta/f{fold}/outer_per_sample.npz")[f"tta_shift5_{mouse}"]


def digest():
    expected=json.loads((root/"runs/bowen_calibrated/task1_audit.json").read_text())["exp192_kaggle_zip_sha256"]
    actual=hashlib.sha256((root/"submissions/exp192_t2_window_tta/kaggle_submission.zip").read_bytes()).hexdigest()
    assert expected==actual
    return actual


def collect():
    controls=read("control_parity")
    detail={}
    plan=[("208","exp70"),("209","208"),("210zero","EXP192"),("210spatial","210zero"),
          ("210spatiotemporal","210spatial"),("211adapted","210spatial"),
          ("212","209"),("212blend","212"),("213replay","212"),("213","213replay"),("215","212"),("215multiscale","212"),("215latency","215"),("215multiblend","212blend")]
    for label,prior in plan:
        if not (out/f"exp{label}.json").exists():
            continue
        data=read("exp"+label)["folds"]
        task=2 if label.startswith(("210","211")) else 3
        for fold in (0,1):
            keys=[]
            recalls=[]
            for m,mouse in enumerate(("mice1","mice2")):
                z=np.load(cache/f"e{label}_f{fold}_{mouse}.npz")
                x=z["score"]
                b=source(task,fold,mouse)
                assert x.shape==b.shape==((7224,) if task==3 else (2408,))
                np.testing.assert_allclose(z["old"],b,rtol=0,atol=.0001)
                assert np.isfinite(x).all() and x.min()>=0 and x.max()<=100.0001
                p=b if prior in ("exp70","EXP192") else np.load(cache/f"e{prior}_f{fold}_{mouse}.npz")["score"]
                keys.append(np.stack((x,b,p)))
                if task==3:
                    old=np.load(root/f"runs/exp70_union_reranker/f{fold}_{mouse}.npz")["new"]
                    hit=z["hit"].astype(bool)
                    recalls.append([hit.mean(),old.mean(),int((~old&hit).sum()),int((old&~hit).sum())])
            x,b,p=np.concatenate(keys,axis=1).reshape(3,-1,2408).mean(1,dtype='d')
            assert abs(x.mean()-data[str(fold)]["pooled"]["candidate"])<.0001
            stat=paired_sample_bootstrap_z(x,p,seed=20615)
            result=dict(ocf=x.mean(),control=b.mean(),delta=(x-b).mean(),z=data[str(fold)]["pooled"]["z"],
                        m1=data[str(fold)]["mice1"]["candidate"],m2=data[str(fold)]["mice2"]["candidate"],
                        prior=prior,incremental=stat)
            if task==3:
                r=np.array(recalls)
                result.update(r100=r[:,0].mean(),base_r100=r[:,1].mean(),gained=int(r[:,2].sum()),lost=int(r[:,3].sum()))
            detail.setdefault(label,[]).append(result)
    return detail


def appendix(detail):
    rows=["## Full-fold results","",
          "OCF is the mean of the two mouse scores. Each Δ and z compares against the locked task control. The last column isolates the change from the earlier experimental variant. The two folds share data, so their z values are separate.","",
          "| Run | Fold | Mice1 | Mice2 | OCF | Control | Δ | z | Top 100 | Prior | Δ from prior |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for label,folds in detail.items():
        for f,r in enumerate(folds):
            rec=f"{r['r100']:.2%}" if "r100" in r else "—"
            rows.append(f"| {label} | {f} | {r['m1']:.3f} | {r['m2']:.3f} | {r['ocf']:.3f} | {r['control']:.3f} | {r['delta']:+.3f} | {r['z']:.2f} | {rec} | {r['prior']} | {r['incremental']['delta_mean']:+.3f} |")
    return "\n".join(rows)+"\n"


def pixel_table():
    from siclink.metrics import eval_ocf_uint8
    book={}
    info=[]
    gallery=np.load(load_paths().official/"train/pictures.npz")["images"]
    for f in range(2):
        results=[read(tag)["folds"][str(f)] for tag in ("exp214","exp214expand")]
        assessed={}
        ctrls=[]
        trials=[]
        for mouse in ("mice1","mice2"):
            ref=np.load(root/f"runs/exp70_union_reranker/f{f}_{mouse}.npz")
            ctl=ref["score"].astype("d")
            assert len(ctl)==7224
            values=ctl.copy()
            keys=set()
            for arm in results:
                for row in arm["details"]:
                    if row["mouse"]!=mouse:
                        continue
                    idx=row["row"]
                    assert idx not in keys
                    keys.add(idx)
                    entry=np.load(cache/f"gray_f{f}_{mouse}_{idx}.npz")
                    gray=entry["gray"]
                    assert gray.shape==(64,64) and gray.dtype==np.uint8
                    val=float(eval_ocf_uint8(gray,gallery[ref["truth"][idx]])[0])
                    assert abs(val-ctl[idx]-row["delta"])<1e-4
                    if row["expected"]>0:
                        values[idx]=val
            assert len(keys)==24
            ctrls.append(ctl)
            trials.append(values)
            assessed[mouse]=dict(ocf=float(values.mean()),delta=float((values-ctl).mean()))
        base=np.concatenate(ctrls)
        actual=np.concatenate(trials)
        pooled=dict(control=float(base.mean()),candidate=float(actual.mean()),
                    **paired_sample_bootstrap_z(actual.reshape(-1,2408).mean(0),base.reshape(-1,2408).mean(0),seed=21415))
        assessed["pooled"]=pooled
        book[str(f)]=assessed
        for band,arm in zip(["1–4","5–8","1–8"],results+[pooled]):
            allrows=arm.get("details",results[0]["details"]+results[1]["details"])
            accepted=[x for x in allrows if x["expected"]>0]
            expected=np.mean([x["expected"] for x in accepted])
            realized=np.mean([x["delta"] for x in accepted])
            wins=sum(x["delta"]>0 for x in accepted)
            info.append(f"| {f} | {band} | {len(accepted)}/{len(allrows)} | {wins} | {expected:+.3f} | {realized:+.3f} | {arm['candidate']:.5f} | {arm['delta_mean']:+.5f} | {arm['z']:.2f} |")
    atomic(out/"exp214combined.json",json.dumps(dict(ALLOW_KAGGLE_SUBMIT=False,folds=book),indent=2)+"\n")
    return "\n".join(["| Fold | Entropy ranks | Accepted / tried | Wins | Expected Δ on accepted | Actual Δ on accepted | Full OCF | Full Δ | z |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|",*info])+"\n"


def stacked():
    # Fixed priority policy. Use the exp70 grayscale action on the two
    # predefined entropy bands and the EXP215 posterior blend elsewhere.
    result={}
    for f in (0,1):
        old=[]
        combined=[]
        prior=[]
        for mouse in ("mice1","mice2"):
            z=np.load(cache/f"e215multiblend_f{f}_{mouse}.npz")
            b=z["old"].astype("d")
            x=z["score"].astype("d")
            old.append(b)
            prior.append(x.copy())
            for tag in ("exp214","exp214expand"):
                for row in read(tag)["folds"][str(f)]["details"]:
                    if row["mouse"]==mouse and row["expected"]>0:
                        j=row["row"]
                        x[j]=b[j]+row["delta"]
            combined.append(x)
        base,blend,stack=[np.concatenate(a).reshape(-1,2408).mean(0) for a in (old,prior,combined)]
        result[str(f)]=dict(candidate=float(stack.mean()),control=float(base.mean()),
                            incremental=paired_sample_bootstrap_z(stack,blend,seed=20615),
                            **paired_sample_bootstrap_z(stack,base,seed=20615))
    atomic(out/"exp215stack.json",json.dumps(dict(ALLOW_KAGGLE_SUBMIT=False,folds=result),indent=2)+"\n")
    return result


if __name__=="__main__":
    stats=collect()
    atomic(out/"comparisons.json",json.dumps(dict(ALLOW_KAGGLE_SUBMIT=False,exp192_sha256=digest(),
          experiments=stats),indent=2,allow_nan=False)+"\n")
    atomic(out/"appendix.md",appendix(stats))
    print(appendix(stats))
    if (out/"exp214expand.json").exists() and "215multiblend" in stats:
        pixels=pixel_table()
        atomic(out/"pixels.md",pixels)
        stack=stacked()
        t1=[read(f"exp207_f{f}") for f in (4,5)]
        t2=[read("exp210zero")["folds"][str(f)]["pooled"]["control"] for f in (0,1)]
        equal=[]
        for key in ("control","candidate"):
            tasks=[np.mean([r[key] for r in t1]),np.mean(t2),np.mean([v[key] for v in stack.values()])]
            equal.append([*tasks,np.mean(tasks)])
        def line(label,row):
            return "| "+label+" | "+" | ".join(f"{x:.3f}" for x in row)+" |"
        mix="\n".join(["## Equal-weight local diagnostic","",
            "This combines fold means from different validation protocols. It uses the renderer-only Task 1 comparison on the complete labeled galleries, identical EXP192 Task 2 and the respective Task 3 policy. The artificial 40-character damage is excluded. The scale differs from the public test and the result is not a leaderboard estimate.","",
            "| Stack | Task 1 | Task 2 | Task 3 | Equal mean |","|---|---:|---:|---:|---:|",
            line("Matched controls",equal[0]),line("Source Han and combined Task 3",equal[1]),
            line("Change",np.subtract(equal[1],equal[0]))])
        sections=[(out/"summary.md").read_text(),pixels,mix,(out/"methods.md").read_text(),
                  appendix(stats),"**Verified EXP192 SHA-256**  \n"+digest(),
                  "[Full comparison JSON](../runs/exp206_215/comparisons.json) · [Grayscale results](../runs/exp206_215/exp214combined.json) · [Combined policy](../runs/exp206_215/exp215stack.json) · [Public Task 1 diagnostic](../runs/exp206_215/public206.json)"]
        atomic(root/"reports/exp206_215_review.md","\n\n".join(x.strip() for x in sections)+"\n")
