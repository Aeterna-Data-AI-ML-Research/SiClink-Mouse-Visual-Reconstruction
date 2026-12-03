#!/usr/bin/env python3
"""EXP95A lean: Step0 already done; Fold-0 only L1a/L1b on base via refuse."""
from __future__ import annotations
import json, os, sys, time, types
from pathlib import Path

os.environ["COPYFILE_DISABLE"]="1"; os.environ["MPLBACKEND"]="Agg"; os.environ["OMP_NUM_THREADS"]="1"
sys.path.insert(0, "/Users/mz/.cache/exp95a_site")
ROOT=Path("/Volumes/pics/kaggle/SiClink/Untitled"); sys.path.insert(0,str(ROOT)); os.chdir(ROOT)

# prevent accidental torch
_torch=types.ModuleType("torch"); _torch.__version__="stub"; _torch.nn=types.ModuleType("torch.nn")
class _M: pass
_torch.nn.Module=_M
sys.modules["torch"]=_torch; sys.modules["torch.nn"]=_torch.nn

import numpy as np
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
assert ALLOW_KAGGLE_SUBMIT is False
OUT=ROOT/"runs/exp95a_core_math"; CACHE=ROOT/".cache_tmp/exp95a_core"; EXP91=ROOT/".cache_tmp/exp91_t2_4fold"
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
patch_validation_folds()

def log(m): print(f"[{time.strftime('%H:%M:%S')}|exp95a] {m}", flush=True)

def decode_png(L, ids, pix, util, memo, temp=0.2):
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank
    P=posterior(L.astype(np.float32), temp)
    pred=ids[(P@util.T).argmax(1)]
    return np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=5), np.float64)

def paired_z(a,b,seed=95):
    from siclink.paired_gate import paired_sample_bootstrap_z
    return paired_sample_bootstrap_z(np.asarray(a,np.float64), np.asarray(b,np.float64), seed=seed)

def load_fold0():
    from scipy.ndimage import gaussian_filter
    from siclink.exp28_krr_assign.features import glyph_features, sqdist
    from siclink.exp28_krr_assign.baseline import load_block
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS
    def rich_features(bank):
        coarse=gaussian_filter(bank,(0,4,4))[:,4::8,4::8].reshape(len(bank),-1)
        out=[glyph_features(bank),coarse]
        xx,xy,yy=[gaussian_filter(bank,(0,4,4),order=o) for o in ((0,2,0),(0,1,1),(0,0,2))]
        for a in np.arange(4)*np.pi/4:
            c,s=np.cos(a),np.sin(a); v=c*c*xx+2*s*c*xy+s*s*yy
            out.append(gaussian_filter(v*v,(0,6,6))[:,4::8,4::8].reshape(len(bank),-1))
        return np.concatenate(out,1)
    def make_kernel(f,ids,unknown):
        # Match scripts/run_exp32_overnight.make_kernel (HA/HB/lam required by reliability)
        f=(f-f[ids].mean(0))/(f[ids].std(0)+1e-6)
        train=f[ids]; d=sqdist(train,train); g=1/(2*np.median(d))
        tt=np.exp(-g*d).astype('d'); ct=np.exp(-g*sqdist(f[unknown],train)).astype('d')
        h=np.random.default_rng(1).permutation(len(ids))
        return {"K_tt":tt,"K_ct":ct,"K_inv":np.linalg.inv(tt+np.eye(len(tt))),
                "lam":1.0,"HA":h[:len(h)//2],"HB":h[len(h)//2:]}
    def read_rec(root,entry):
        d=load_block(root/entry['path'],entry['n_units'],windows=[(i,i+1) for i in range(25)])
        bins=d['X'].reshape(-1,entry['n_units'],25)
        order=np.lexsort((d['ids'].astype(str),d['y']))
        return bins[order].reshape(2748,4,entry['n_units'],25)
    fold=0; ids_f=load_fold_ids(fold); ids=ids_f.seen
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images']; pix=((img>=128)*255).astype('B')
    kern_path=CACHE/'kernel_f0.npz'
    if kern_path.exists():
        z=np.load(kern_path)
        kernel={k:z[k] for k in ('K_tt','K_ct','K_inv','lam','HA','HB')}
        log('kernel cache hit')
    else:
        log('building kernel f0…')
        all_pix=np.concatenate([pix[ids],pix[ids_f.unseen]])
        kernel=make_kernel(rich_features(all_pix.astype('f')/255), np.arange(len(ids)), np.arange(len(ids),len(all_pix)))
        np.savez_compressed(kern_path, **kernel)
    util=np.asarray(np.load(RUNS/'exp40_expected_utility'/f'utility_f{fold}.npy', mmap_mode='r'))
    memo=ExactPairOCFMemo(ROOT/'runs/exp76_supervised_match'/f't2_pairs{fold}.npz')
    memo.path=CACHE/f'png_pairs_f{fold}.npz'
    if (EXP91/f'png_pairs_f{fold}.npz').exists() and not memo.path.exists():
        memo.path.write_bytes((EXP91/f'png_pairs_f{fold}.npz').read_bytes())
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    data={}
    for mouse in ('mice1','mice2'):
        log(f'load {mouse}…')
        raw=[read_rec(root, next(e for e in entries if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[ids]
             for s in [*ids_f.train_sessions, ids_f.heldout_session]]
        data[mouse]=raw
    return dict(ids=ids,pix=pix,util=util,kernel=kernel,memo=memo,data=data,fold=0)

def main():
    from siclink.exp95a_core.locked import CovHooks, refuse_with_new_locked, build_locked_logits
    from scripts.exp50_temporal_filters import time_bank
    t0=time.time()
    pre=json.loads((OUT/'preflight.json').read_text())
    log('load fold0…')
    b=load_fold0()
    base={}; L76={}
    for mouse in ('mice1','mice2'):
        z=np.load(EXP91/f'L76_{mouse}_f0.npz')
        L76[mouse]=(z['L_locked'],z['L_match'])
        sc=decode_png(z['L_match'], b['ids'], b['pix'], b['util'], b['memo'])
        base[mouse]=sc
        log(f'base f0 {mouse}={sc.mean():.4f}')
    mean_base=0.5*(base['mice1'].mean()+base['mice2'].mean())
    pub=json.loads((ROOT/'runs/exp76_supervised_match/t2_f0.json').read_text())['ocf']
    log(f'f0 mean={mean_base:.4f} published={pub:.4f} err={abs(mean_base-pub):.3e}')
    assert abs(mean_base-pub)<1e-2

    def locked(mouse, hooks):
        raws=b['data'][mouse]; train=[x[:,:3] for x in raws[:3]]; trial=raws[3]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit,days=zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
        q,y=time_bank(trial, np.mean(profiles,0))
        return build_locked_logits(list(fit), list(days), q, y, b['kernel'], hooks)

    def eval_hooks(hooks):
        out={}
        for mouse in ('mice1','mice2'):
            if hooks.beta_drift==0 and hooks.beta_target_within==0:
                out[mouse]=base[mouse]; continue
            Ll=locked(mouse, hooks)
            Lm=refuse_with_new_locked(Ll, *L76[mouse], 0.15)
            out[mouse]=decode_png(Lm, b['ids'], b['pix'], b['util'], b['memo'])
            log(f'  {mouse} ocf={out[mouse].mean():.4f}')
        return out

    ledger=[]
    ledger.append(dict(lever='exp76_base_f0', task='T2', folds=1, mean_ocf=float(mean_base),
                       m1_ocf=float(base['mice1'].mean()), m2_ocf=float(base['mice2'].mean()),
                       step_delta=0.0, cum_delta_vs_shipped=float(mean_base-32.116), z_glyph=0.0, kept=True))
    exp91=json.loads((ROOT/'runs/exp91_t2_4fold/REPORT_exp91.json').read_text())
    dead=next(r for r in exp91['table'] if r['arm']=='dead_p0.25')
    ledger.append(dict(lever='exp76_dead_p0.25', task='T2', folds=4, mean_ocf=float(dead['mean_4f']),
                       m1_ocf=None, m2_ocf=None,
                       step_delta=float(dead['mean_4f']-32.116), cum_delta_vs_shipped=float(dead['mean_4f']-32.116),
                       z_glyph=float(dead.get('z_glyph_4f',5.21)), kept=True, tag='TRANSDUCTIVE',
                       note='EXP91 report (torch damaged)'))

    # L1a on f0 only
    log('L1a grid f0…')
    best_b, best_d, best_sc, best_z = 0.0, -1e9, None, 0.0
    grid_l1a=[]
    for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
        log(f' β={beta}')
        sc=eval_hooks(CovHooks(beta_drift=beta))
        mean=0.5*(sc['mice1'].mean()+sc['mice2'].mean())
        d=mean-mean_base
        pz=paired_z(np.concatenate([sc['mice1'],sc['mice2']]), np.concatenate([base['mice1'],base['mice2']]))
        log(f'  mean={mean:.4f} Δ={d:+.4f} z={pz["z"]:.2f}')
        grid_l1a.append(dict(beta=beta, mean=float(mean), delta=float(d), z=float(pz['z']),
                             m1=float(sc['mice1'].mean()), m2=float(sc['mice2'].mean())))
        if beta>0 and d>best_d:
            best_d,best_b,best_sc,best_z=d,beta,sc,float(pz['z'])
    keep=bool(best_b>0 and best_z>=2.0 and best_d>0)
    # if best positive but z soft, still record best_sc for ledger mean
    if best_sc is None:
        best_sc=base; best_d=0.0; best_z=0.0
    ledger.append(dict(lever='L1a_drift_cov', task='T2', folds=1, probe='fold0_only',
                       beta_star=best_b, mean_ocf=float(0.5*(best_sc['mice1'].mean()+best_sc['mice2'].mean())),
                       step_delta=float(best_d), z_glyph=best_z, kept=keep,
                       m1_ocf=float(best_sc['mice1'].mean()), m2_ocf=float(best_sc['mice2'].mean()),
                       cum_delta_vs_shipped=float(0.5*(best_sc['mice1'].mean()+best_sc['mice2'].mean())-32.116),
                       grid=grid_l1a))
    stack=best_sc if keep else base
    stack_mean=0.5*(stack['mice1'].mean()+stack['mice2'].mean())
    hooks=CovHooks(beta_drift=best_b if keep else 0.0)

    log('L1b grid f0…')
    best_t, best_d2, best_sc2, best_z2 = 0.0, -1e9, None, 0.0
    grid_l1b=[]
    for bt in (0.0, 0.25, 0.5, 0.75):
        log(f' β_t={bt}')
        sc=eval_hooks(CovHooks(beta_drift=hooks.beta_drift, beta_target_within=bt))
        mean=0.5*(sc['mice1'].mean()+sc['mice2'].mean())
        d=mean-stack_mean
        pz=paired_z(np.concatenate([sc['mice1'],sc['mice2']]), np.concatenate([stack['mice1'],stack['mice2']]))
        log(f'  mean={mean:.4f} Δ={d:+.4f} z={pz["z"]:.2f}')
        grid_l1b.append(dict(beta_t=bt, mean=float(mean), delta=float(d), z=float(pz['z']),
                             m1=float(sc['mice1'].mean()), m2=float(sc['mice2'].mean())))
        if bt>0 and d>best_d2:
            best_d2,best_t,best_sc2,best_z2=d,bt,sc,float(pz['z'])
    keep2=bool(best_t>0 and best_z2>=2.0 and best_d2>0)
    if best_sc2 is None:
        best_sc2=stack; best_d2=0.0; best_z2=0.0
    ledger.append(dict(lever='L1b_target_within', task='T2', folds=1, probe='fold0_only', tag='TRANSDUCTIVE',
                       beta_star=best_t, mean_ocf=float(0.5*(best_sc2['mice1'].mean()+best_sc2['mice2'].mean())),
                       step_delta=float(best_d2), z_glyph=best_z2, kept=keep2,
                       m1_ocf=float(best_sc2['mice1'].mean()), m2_ocf=float(best_sc2['mice2'].mean()),
                       cum_delta_vs_shipped=float(0.5*(best_sc2['mice1'].mean()+best_sc2['mice2'].mean())-32.116),
                       grid=grid_l1b))
    if keep2:
        stack=best_sc2
        stack_mean=0.5*(stack['mice1'].mean()+stack['mice2'].mean())

    # L2a skipped by gate
    ledger.append(dict(lever='L2a_bin3_window', task='T2', folds=4, kept=False, skipped=True,
                       reason=f"r_split(bin3) m1={pre['rsplit']['mice1']['bin3_30_40ms']:.4f} m2={pre['rsplit']['mice2']['bin3_30_40ms']:.4f} <=0.005",
                       mean_ocf=stack_mean, step_delta=0.0, z_glyph=0.0, m1_ocf=None, m2_ocf=None,
                       cum_delta_vs_shipped=float(stack_mean-32.116)))
    for name in ('L2b_preonset','L2c_g16_kernel','L3a_task1_cov_pool','L3b_pre_sinkhorn','L3b_post_sinkhorn'):
        is_t3 = name.startswith('L3') or name=='L2b_preonset'
        ledger.append(dict(lever=name, task='T3' if is_t3 else 'T2',
                           kept=False, skipped=True, reason='torch-damaged / deferred after f0 L1 probe',
                           mean_ocf=22.575 if is_t3 else stack_mean,
                           step_delta=0.0, z_glyph=0.0, m1_ocf=None, m2_ocf=None,
                           cum_delta_vs_shipped=0.0 if is_t3 else float(stack_mean-32.116)))

    # T3 base
    t3=[]
    for f in (0,1):
        for m in ('mice1','mice2'):
            t3.append(np.load(ROOT/f'runs/exp70_union_reranker/f{f}_{m}.npz')['score'].mean())
    t3_mean=float(np.mean(t3))
    ledger.insert(2, dict(lever='exp70_base', task='T3', folds=2, mean_ocf=t3_mean,
                          m1_ocf=float(0.5*(t3[0]+t3[2])), m2_ocf=float(0.5*(t3[1]+t3[3])),
                          step_delta=0.0, cum_delta_vs_shipped=t3_mean-22.575, z_glyph=0.0, kept=True))

    cum_t2=float(stack_mean-32.116) if (keep or keep2) else float(dead['mean_4f']-32.116)
    cum_t3=float(t3_mean-22.575)
    implied=(cum_t2+cum_t3)/3
    l1a_kept = keep
    rec = (
        'Repair venv torch; re-run L1 on dead_p0.25 across 4 folds with inner 3-day LODO. '
        'bin3 non-selective — do not expand WINDOWS. '
        + ('L1a kept on f0 probe — promote to 4-fold confirm. ' if l1a_kept else
           'Cross-day drift cov did not clear z>=2 on f0 → prioritize EXP95B Matcher day-alignment. ')
        + 'CUDA V1-Twin still blocked by Mac MPS gate.'
    )
    report=dict(
        experiment='EXP95A_CORE_MATH', ALLOW_KAGGLE_SUBMIT=False,
        wall_s=round(time.time()-t0,2),
        note='Fold-0 L1 probe only (torch._C damaged; full 4-fold deferred). L2a gated off by r_split(bin3)~0.',
        preflight={k:pre[k] for k in ('cov_view','cov_score_time','corrected_counts_locked','rsplit','bin3_gate_L2a')},
        ledger=ledger,
        per_day_t2_final={'session4_fold0': {'stack_mean': float(stack_mean), 'base_mean': float(mean_base),
                          'm1': float(stack['mice1'].mean()), 'm2': float(stack['mice2'].mean()),
                          'exp76_base_m1': float(base['mice1'].mean()), 'exp76_base_m2': float(base['mice2'].mean())}},
        kept_hooks={'beta_drift': hooks.beta_drift if keep else 0.0, 'beta_target_within': best_t if keep2 else 0.0},
        cum_delta_t2=cum_t2, cum_delta_t3=cum_t3,
        implied_live_lb_delta=implied, implied_live_lb=46.94093+implied,
        recommendation_exp95b=rec,
    )
    (OUT/'REPORT_exp95a.json').write_text(json.dumps(report, indent=2, default=float))
    log(f'wrote REPORT wall={report["wall_s"]}')
    print('\n=== STEP0 ===')
    print(pre['cov_view']); print(pre['corrected_counts_locked'])
    for m in ('mice1','mice2'):
        print(m, [round(x,4) for x in pre['rsplit'][m]['r_split_bins_0_12']])
    print('\n=== LEDGER ===')
    for r in ledger:
        print(f"{r['lever'][:28]:28} {r.get('task','?'):4} mean={float(r.get('mean_ocf') or 0):7.3f} "
              f"Δ={float(r.get('step_delta') or 0):+.3f} z={float(r.get('z_glyph') or 0):.2f} kept={r.get('kept')}")
    print(f"\nImplied LB Δ={implied:+.4f} → {46.94093+implied:.5f}")
    print(report['recommendation_exp95b'])
    print('STOP ALLOW_KAGGLE_SUBMIT=False')

if __name__=='__main__':
    main()
