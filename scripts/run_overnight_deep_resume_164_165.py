"""Resume deep overnight: EXP164 then EXP165 after crash fixes."""
from __future__ import annotations
import json, os, signal, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "overnight_deep_2026-12-08"
PY = "/Users/mz/.venvs/siclink/bin/python"
ENV = {**os.environ, "COPYFILE_DISABLE":"1","MPLBACKEND":"Agg","PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"4"}
ARMS = [("run_exp164_t2_multiscale_gevp.py","exp164_t2_multiscale_gevp"),
        ("run_exp165_t3_full_gallery.py","exp165_t3_full_gallery")]

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|resume] {msg}", flush=True)
    with open(OUT/"orchestrator.log","a") as f: f.write(f"[{time.strftime('%H:%M:%S')}|resume] {msg}\n")

def run(script, stem, fold, attempt):
    logf = OUT/f"{stem}_f{fold}_resume{attempt}.log"
    log(f"START {script} FOLD={fold} try={attempt}")
    t0=time.time()
    with open(logf,"w") as f:
        p=subprocess.run([PY,str(ROOT/"scripts"/script)], cwd=str(ROOT), env={**ENV,"FOLD":str(fold)}, stdout=f, stderr=subprocess.STDOUT)
    rep={}
    rp=ROOT/"runs"/stem/f"f{fold}"/"REPORT.json"
    if rp.exists(): rep=json.loads(rp.read_text())
    rep["_orchestrator"]=dict(script=script,fold=fold,rc=p.returncode,wall_s=time.time()-t0,log=str(logf),attempt=attempt)
    log(f"DONE {script} rc={p.returncode} verdict={rep.get('verdict')} wall={(time.time()-t0)/3600:.2f}h")
    return rep

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0=time.time()
    results=[]
    log("RESUME 164→165 after device/autograd fixes")
    for script,stem in ARMS:
        r=run(script,stem,0,1)
        if r.get("_orchestrator",{}).get("rc")!=0 and not (ROOT/"runs"/stem/"f0"/"REPORT.json").exists():
            r=run(script,stem,0,2)
        results.append(r)
        if r.get("verdict")=="PASS_TO_FOLD1":
            results.append(run(script,stem,1,1))
    # merge with prior 163
    prev=json.loads((OUT/"SUMMARY.json").read_text()) if (OUT/"SUMMARY.json").exists() else {"results":[]}
    keep=[x for x in prev.get("results",[]) if x.get("script")=="run_exp163_t3_count_ll.py"]
    summary={"ALLOW_KAGGLE_SUBMIT":False,"consult":str(ROOT/".cache_tmp/overnight_deep_2026-12-08_consult/answer.md"),
             "wall_s":prev.get("wall_s",0)+(time.time()-t0),
             "resume_wall_s":time.time()-t0,
             "results":keep+[{
                "script":r.get("_orchestrator",{}).get("script"),
                "fold":r.get("fold",r.get("_orchestrator",{}).get("fold")),
                "verdict":r.get("verdict"),
                "alpha_star":r.get("alpha_star"),
                "wall_s":r.get("_orchestrator",{}).get("wall_s"),
                "outer_mean":(r.get("outer") or {}).get("mean_gain"),
                "z":((r.get("outer") or {}).get("paired_bootstrap") or {}).get("z"),
             } for r in results]}
    (OUT/"SUMMARY.json").write_text(json.dumps(summary,indent=2,default=float))
    lines=["# Deep overnight research 2026-12-08 (resumed)","",
           f"Total wall ~{summary['wall_s']/3600:.2f} h (resume {summary['resume_wall_s']/3600:.2f} h). `ALLOW_KAGGLE_SUBMIT=False`.","",
           "| Exp | Fold | Verdict | Wall | Notes |","|---|---|---|---|---|"]
    for r in summary["results"]:
        lines.append(f"| {r.get('script')} | {r.get('fold')} | **{r.get('verdict')}** | {(r.get('wall_s') or 0)/3600:.2f}h | α*={r.get('alpha_star')} |")
    lines += ["","## Bottom line","","No packaging/submit unless a dual-fold gate clears. Shipped EXP121 stands.",""]
    (OUT/"REPORT.md").write_text("\n".join(lines))
    log(f"RESUME COMPLETE → {OUT/'REPORT.md'}")

if __name__=="__main__":
    main()
