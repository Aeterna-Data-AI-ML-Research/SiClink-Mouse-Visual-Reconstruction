"""Recompute the shipped model's scores from the saved per-sample official OCF vectors."""
import json
from pathlib import Path
import numpy as np
from scripts.exp32_cluster_report import fold_gains,write
from scripts.exp32_final_report import summarize
from scripts.supervise_exp32 import ROOT,RUNS,HOME_RUN


def load(path):
    return json.loads(path.read_text())


def report():
    summarize()
    write()
    original=(HOME_RUN/'RESULTS.md').read_text().replace('# Overnight local validation results','## Original frozen primary model',1)
    policy={}
    for t in ('t1','t2','t3'):
        root,arm='exp32_release','release'
        for i in (1,2):
            policy[f'{t}/mice{i}']=dict(root=root,reserve_root=root,arm=arm)
    details={}
    lines=['# Overnight research results','',
           'The release notebook combines spatial receptive-field templates on Task 1, a latency-corrected source-day mixture on Task 2, and latency-corrected likelihoods on Task 3. A boosted image-pair model estimates expected OCF across all output glyphs at posterior temperatures 0.22, 0.20 and 0.36 for Tasks 1, 2 and 3. Tasks 2 and 3 also use three temporal filters per neuron learned from repeat and day reliability. Task 3 applies a rank-eight correction estimated from past exact scores between training glyphs. Both mice use the same task rules. The CPU notebook embeds the 340 candidate glyphs from the 39.449 reference and uses the project’s official CSV converter.',
           '', '## Exact PNG-parity OCF for the release notebook','',
           '| Fold | Reference T1 / T2 / T3 | Release T1 / T2 / T3 | Equal mean reference → release | Gain | Glyph-clustered 95% interval |',
           '|---|---|---|---:|---:|---|']
    for f in range(4):
        base=[];candidate=[]
        for t in ('t1','t2','t3'):
            info=policy[f'{t}/mice1']
            refroot='exp32_overnight' if t=='t1' else 'exp32_closed'
            with np.load(RUNS/refroot/f'{t}_base_f{f}.npz') as a,np.load(RUNS/info['root']/f'{t}_{info["arm"]}_f{f}.npz') as b:
                for mi in range(2):
                    assert np.array_equal(a[f'truth{mi}'],b[f'truth{mi}'])
                base.append(float(np.mean([a[f'scores{i}'].astype('d').mean() for i in range(2)])))
                candidate.append(float(np.mean([b[f'scores{i}'].astype('d').mean() for i in range(2)])))
        paired=fold_gains(policy,f)
        assert abs(paired['delta']-(np.mean(candidate)-np.mean(base)))<.00001
        details[f]=dict(reference=base,candidate=candidate,paired=paired)
        lines.append(f"| {f} | "+' / '.join(f'{v:.3f}' for v in base)+' | '+' / '.join(f'{v:.3f}' for v in candidate)+
                     f" | {np.mean(base):.3f} → {np.mean(candidate):.3f} | {paired['delta']:+.3f} | {paired['ci95'][0]:+.3f} to {paired['ci95'][1]:+.3f} |")
    (HOME_RUN/'release_scores.json').write_text(json.dumps(details,indent=2))
    gain=np.mean([details[f]['paired']['delta'] for f in (2,3)])
    avg=np.mean([np.array(details[f]['candidate'])-details[f]['reference'] for f in (2,3)],axis=0)
    lines+=['',f'The two reserve folds average {gain:+.3f} equal-mean OCF over the matched reference. Task gains average {avg[0]:+.3f}, {avg[1]:+.3f} and {avg[2]:+.3f}. The initial shared-mouse model was fixed before reserve evaluation. Its Task 1 refinement was specified later, tested first on discovery folds, then confirmed on the reserve folds and on two previously untouched 340-glyph groups. Image-pair decision rules were selected on the two discovery folds and checked again on both reserve folds. The Task 1 decision rule also passed on both additional unseen-glyph groups. Later reserve checks share the original cohorts, so the final assembled policy does not have a wholly untouched three-task holdout.',
            '', '## Public-score sensitivity','',
            f'Adding the full local reserve gain to the observed public 39.449 gives {39.449+gain:.2f}. If half the Task 1 gain and all the Task 2 and 3 gains transfer, the same arithmetic gives {39.449+(avg[0]/2+avg[1]+avg[2])/3:.2f}. These are illustrative transfer assumptions. There are four observed repeats in local Task 1 versus twenty on test, the test uses a separate held day for Task 2, and the canonical Task 3 folds share some trials. Only a Kaggle submission could measure the public result.',
            '', '## Additional validation','']
    for f in (4,5):
        d=load(RUNS/'exp39_spatial_gaussian'/f't1_f{f}.json')
        final=load(RUNS/'exp44_unseen_utility'/f't0.22_f{f}.json')
        lines.append(f"- On fresh unseen-glyph group {f-3}, spatial Task 1 advanced from {d['base']:.3f} to {d['ocf']:.3f} OCF over the already improved latency decoder ({d['delta_mean']:+.3f}). The final image decision reached {final['ocf']:.3f} ({final['delta_mean']:+.3f} further).")
    a=load(HOME_RUN/'task1_split_half.json')
    if all('spatial_latency' in v for v in a.values()):
        for mouse,v in a.items():
            lines.append(f"- On true 20-repeat Task 1 recordings, independent half-trial glyph agreement for {mouse} changed from {v['base']['half_agreement']:.1%} to {v['spatial_latency']['half_agreement']:.1%}. This label-free check measures repeatability.")
    checks=load(RUNS/'exp44_unseen_utility'/'split_half.json')
    for mouse,v in checks.items():
        lines.append(f"- Final Task 1 half-trial agreement on {mouse} was {v['expected']['agreement']:.1%}, chance-adjusted {v['expected']['adjusted']:.3f}. Across the full 20-repeat blocks, it used {v['expected']['coverage']:.1%} of the 340 output glyphs per block on average.")
    for t in ('t2','t3'):
        rows=[]
        for path in sorted((RUNS/f'exp50_fullbank_{t}').glob(f'{t}_[0-3].json')):
            d=load(path)
            idx=int(path.stem.split('_')[-1])
            label=f'session{idx+1}' if t=='t2' else f'repeat {idx}'
            rows.append(f"{label} {d['delta_mean']:+.3f}")
        if rows:
            lines.append(f"- Full 2,748-glyph candidate bank, {t.upper()} paired gains over the notebook by held day or repeat: "+', '.join(rows)+'.')
    for f in range(4):
        path=HOME_RUN/f'spectral_notebook_parity_f{f}.json'
        if path.exists():
            d=load(path)
            lines.append(f"- Notebook pixel check on fold {f} compared {sum(x['rows'] for x in d.values()):,} outputs and found {sum(x['different'] for x in d.values())} different PNG pixel arrays.")
    for f in (0,1):
        path=RUNS/'exp50_matched_transfer'/f'f{f}.json'
        if path.exists():
            d=load(path)
            gains=', '.join(f"{t.upper()} {d[t]['delta']:+.3f}" for t in ('t1','t2','t3'))
            lines.append(f"- On candidate-matched group {f+1}, the final notebook gained {d['combined']['delta']:+.3f} equal-mean OCF ({gains}). Held recording day {d['design']['held_session']}, held repeat index {d['design']['held_repeat']}. The two 340-glyph groups were disjoint and matched to the real candidate bank by coarse visual features.")
    lines+=['','## The 35.718 to 39.449 reference','',
            'The published reference profiled out a sample-specific gain in the Poisson likelihood, added a second blurred-ink resolution and a third contour scale, narrowed the RBF kernel, changed the reliability exponent from 0.75 to 0.5 for Tasks 1 and 3, and rendered the Task 1 glyphs at 51.125 pixels. The author reported better exact identification after these changes. This run compared the combined reference to each candidate using the official OCF rather than attributing the public jump to a single change. [Reference notebook](https://www.kaggle.com/code/moranzavdi/siclink-gain-invariant-likelihood-lb-39-449)',
            '', '## Task 2 top-100 reranker','',
            'Across 2,408 held-day groups per mouse, exact OCF fell 0.395 on fold 0 and 0.117 on fold 1. The reranker missed the requested multi-point threshold on both folds.',
            '', '## Task 3 complementary retrieval','',
            'Across 7,224 single-trial groups per mouse, exact OCF fell 0.248 and 0.103. The released decoder instead evaluates expected contour score across the whole glyph bank.',
            '', '## Repeat-count sensitivity','',
            '| Task 1 measurement | Group 1 gain | Group 2 gain |','|---|---:|---:|']
    for name,label in [('within_1','1 repeat, one day'),('within_2','2 repeats, one day'),('within_4','4 repeats, one day'),('across_days_8','8 trials pooled across 2 days'),('across_days_16','16 trials pooled across 4 days')]:
        files=[RUNS/'exp53_repeat_curve'/f'f{f}.json' for f in (4,5)]
        if all(p.exists() for p in files):
            a,b=[load(p)[name]['delta'] for p in files]
            lines.append(f'| {label} | {a:+.3f} | {b:+.3f} |')
    lines+=['','All 340 characters and both mice entered each comparison. The multi-day rows use known stimulus groupings to pool independently recorded evidence after decoding. Those rows measure the benefit of repeated evidence under a different recording design.']
    lines.append('')
    path=RUNS/'exp55_heldday_agreement'/'day5.json'
    if path.exists():
        d=load(path)
        for mouse,row in d.items():
            lines.append(f"- Real held-day Task 2 independent-half agreement changed from {row['base']['agreement']:.2%} to {row['final']['agreement']:.2%} on {mouse}. The test labels are hidden.")
    lines+=['','## Font transfer','']
    path=RUNS/'exp56_render_transfer'/'font_parity.json'
    if path.exists():
        d=load(path)
        lines.append(f"The local reference renderer reproduced {d['rows']} embedded candidate glyphs with {d['different_pixels']} differing pixels. A separate source-only search over size, offsets and threshold selected the published 51.125-pixel setting.")
    for f in (4,5):
        path=RUNS/'exp56_render_transfer'/f'published_f{f}.json'
        if path.exists():
            d=load(path)
            lines.append(f"- With rendered candidates throughout encoding and decoding, unseen group {f-3} changed from {d['reference']:.3f} to {d['ocf']:.3f} official OCF ({d['delta_mean']:+.3f}). Picking the correct rendered glyph every time would score {d['correct_render_ocf']:.3f} on this bank.")
    for f in (0,1):
        path=RUNS/'exp57_font_calibration'/f'f{f}.json'
        if path.exists():
            d=load(path)
            lines.append(f"- Learned edge-pixel binarization on discovery fold {f} changed final OCF by {d['delta_mean']:+.3f} relative to the published renderer at the same decoded glyph identities.")
    pkg=HOME_RUN/'local_package.json'
    if pkg.exists():
        d=load(pkg)
        lines+=['','## Verified local Kaggle archive','',
                f"The saved notebook completed a full local refit after the two-fold champion gate passed. Every one of the {d['verified_rows']:,} official sample IDs was decoded from the CSV and verified pixel for pixel against the model output and PNG archive. The evaluated notebook and archive identifiers are recorded in local_package.json. The archive is local and the submission lock remains enabled.",
                '',f"Archive: `{d['archive']}`",f"SHA-256: `{d['archive_sha256']}`"]
    cold=HOME_RUN/'independent_ocf.json'
    if cold.exists():
        fresh=load(cold)
        worst=max(x['max_abs'] for v in fresh['folds'].values() for x in v)
        lines+=['',f"An independent CPU run recomputed {fresh['unique_directed_pairs']:,} distinct directed glyph pairs from scratch for all {fresh['validation_images']:,} confirmation predictions. The maximum discrepancy from the saved OCF scores was {worst:.7f}."]
    independent_ref=HOME_RUN/'independent_reference_f2.json'
    if independent_ref.exists():
        d=load(independent_ref);n=sum(v['n'] for v in d['tasks'].values());err=max(v['max_abs'] for v in d['tasks'].values())
        lines.append(f"The same independent CPU scoring path verified every one of the {n:,} baseline outputs on confirmation fold 2, with maximum absolute discrepancy {err:.7f}.")
    lines.append('')
    for f in (2,3):
        path=HOME_RUN/f'order_check_f{f}.json'
        if path.exists():
            order=load(path)
            count=sum(v['total'] for v in order.values())
            diff=sum(v['different'] for v in order.values())
            impact=max(abs(v['ocf_delta']) for v in order.values())
            lines.append(f"- An independent permutation of every test-style input block on fold {f} changed {diff:,} of {count:,} outputs after reversing the shuffle. The largest absolute task/mouse OCF difference was {impact:.4f}.")
    pths=[RUNS/'exp56_render_transfer'/f'published_f{f}.json' for f in (4,5)]
    t2files=list((RUNS/'exp50_fullbank_t2').glob('t2_?.json'))
    t3files=list((RUNS/'exp50_fullbank_t3').glob('t3_?.json'))
    if all(p.exists() for p in pths) and len(t2files)==len(t3files)==4:
        gains=[np.mean([load(p)['delta_mean'] for p in files]) for files in (pths,t2files,t3files)]
        anchor=39.449+np.mean(gains)
        lines+=['','## Transfer estimate with rendered candidate images','',
                f'The average gain on the two rendered Task 1 glyph sets was {gains[0]:+.3f}. With the complete 2,748-image bank, Task 2 gained {gains[1]:+.3f} across four days and Task 3 gained {gains[2]:+.3f} across four held repeat positions. Adding their equal-weight mean to 39.449 gives {anchor:.2f}. These three stress-test averages support a working estimate around {anchor:.1f} if the local improvements carry over. Between-day variation and the unknown public labels remain sources of uncertainty.']
    headfiles=[RUNS/'exp58_retrieval_headroom'/f'f{i}.json' for i in (2,3)]
    if all(p.exists() for p in headfiles):
        tables=[load(p) for p in headfiles]
        lines+=['','## Where a larger gain would have to come from','',
                '| Confirmation folds | Output identity accuracy | True glyph in top 5 | Top 20 | Top 100 | Perfect correction on top-5 hits |',
                '|---|---:|---:|---:|---:|---:|']
        for t in ('t2','t3'):
            rows=[r for d in tables for key,r in d.items() if key.startswith(t)]
            acc=np.mean([r['utility_decision_accuracy'] for r in rows])
            recalls=[np.mean([r['topk'][str(k)]['recall'] for r in rows]) for k in (5,20,100)]
            oracle=np.mean([r['topk']['5']['oracle_gain'] for r in rows])
            lines.append(f'| {t.upper()} | {acc:.1%} | {recalls[0]:.1%} | {recalls[1]:.1%} | {recalls[2]:.1%} | {oracle:+.2f} OCF |')
        lines+=['','The last column uses validation labels to correct the image whenever the true identity occurs in the top five, leaving every other output in place. It measures recoverable errors. Task 2 merits tests of evidence that distinguishes competing candidates across recording days. On Task 3, nearly half of single trials miss the true character even with a 100-glyph shortlist. A new retrieval model should demonstrate added true-glyph coverage and better exact OCF before any reranker is promoted.']
    lines+=['','## Research decisions','',
            '| Follow-up | Comparator | Task | Fold 0 gain | Fold 1 gain |','|---|---|---|---:|---:|']
    entries=[('exp33_conditional_timing','Residual within-window timing',['t2','t3'],'{task}_f{f}.json'),
             ('exp34_gain_states','Four population gain states',['t2','t3'],'{task}_f{f}.json'),
             ('exp35_residual_metric','Full-bank two-tower correction',['t2','t3'],'{task}_f{f}.json'),
             ('exp36_multiset','Cross-mouse multiset matching',['t1'],'f{f}.json'),
             ('exp37_stroke_strength','Posterior stroke attenuation',['t2','t3'],'{task}_f{f}.json'),
             ('exp38_posterior_renderer','Learned grayscale correction',['t2','t3'],'f{f}/{task}.json'),
             ('exp39_spatial_gaussian','Spatial transformed-response templates',['t1','t2','t3'],'{task}_f{f}.json')]
    for label in ('sharp','calibrated'):
        entries.append(('exp40_expected_utility',f'Image-pair expected OCF ({label})',['t2','t3'],'{task}_'+label+'_f{f}.json'))
    for root,name,tasks,pattern in entries:
        for task in tasks:
            values=[]
            for f in (0,1):
                path=RUNS/root/pattern.format(task=task,f=f)
                values.append(f"{load(path)['delta_mean']:+.3f}" if path.exists() else '—')
            if values[0]!='—':
                lines.append(f"| {name} | Frozen latency model | {task.upper()} | {values[0]} | {values[1]} |")
    for root,arms,pattern,comparator in [
            ('exp41_decision_calibration',['global','adaptive'],'{task}_{arm}_f{f}.json','Frozen latency model'),
            ('exp42_permutation',['Gibbs assignment posterior'],'{task}_f{f}.json','Frozen latency model'),
            ('exp43_matrix_completion',['bias','factor'],'{task}_{arm}_f{f}.json','Image-pair utility'),
            ('exp45_targeted_exact',['Targeted exact contour comparisons'],'{task}_f{f}.json','Image-pair utility'),
            ('exp47_direct_reward',['0.35','0.70'],'{task}_{arm}_f{f}.json','Promoted posterior'),
            ('exp48_neural_reward',['0.35','0.70'],'{task}_{arm}_f{f}.json','Promoted posterior'),
            ('exp50_reliable_time',['0.35','0.75'],'{task}_{arm}_f{f}.json','Promoted posterior'),
            ('exp51_exact_outputs',['12 exact outputs'],'{task}_f{f}.json','Rank-eight image utility'),
            ('exp52_unseen_time',['0.35','0.75'],'{task}_{arm}_f{f}.json','Spatial expected OCF'),
            ('exp54_new_actions',['0.50','1.25'],'{task}_{arm}_f{f}.json','Final temporal decoder'),
            ('exp59_repeat_mixture',['0.30','0.60'],'{task}_{arm}_f{f}.json','Final temporal decoder'),
            ('exp60_coactivation',['0.15','0.35'],'{task}_{arm}_f{f}.json','Final temporal decoder'),
            ('exp61_template_bagging',['0.35','0.70'],'{task}_{arm}_f{f}.json','Final temporal decoder')]:
        for arm in arms:
            for task in ('t1','t2','t3'):
                paths=[RUNS/root/pattern.format(task=task,arm=arm,f=f) for f in (0,1)]
                if all(p.exists() for p in paths):
                    d=[load(p)['delta_mean'] for p in paths]
                    lines.append(f'| {root.split("_",1)[1].replace("_"," ")} {arm} | {comparator} | {task.upper()} | {d[0]:+.3f} | {d[1]:+.3f} |')
    for directory,temps,comparator in [('exp44_unseen_utility',(.12,.22),'Spatial hard assignment'),('exp46_soft_sessions',(.20,.40),'Spatial expected OCF')]:
        for temp in temps:
            paths=[RUNS/directory/f't{temp:.2f}_f{i}.json' for i in (0,1)]
            if all(p.exists() for p in paths):
                a,b=[load(p)['delta_mean'] for p in paths]
                lines.append(f'| {directory.split("_",1)[1].replace("_"," ")} {temp:.2f} | {comparator} | T1 | {a:+.3f} | {b:+.3f} |')
    lines+=['','The final research tables use glyph-clustered uncertainty shared across mice and repeated sessions.',
            '',original]
    (HOME_RUN/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    report()
