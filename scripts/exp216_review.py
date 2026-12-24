"""Render a self-contained review packet with summary statistics only."""
import sys,json
from pathlib import Path
O=Path('runs/exp216_220')
def read(name): return json.loads((O/name).read_text())
def compact(r):
    keys=('rows','base','ocf','delta_mean','z','ci95','quality','flips')
    return {k:r[k] for k in keys if k in r}
def reduce_floats(x):
    if isinstance(x,dict):return {k:reduce_floats(v) for k,v in x.items()}
    if isinstance(x,list):return [reduce_floats(v) for v in x]
    if isinstance(x,float):return round(x,6)
    return x
def packet(num,decision,follow):
    code={216:'exp216_calibration',217:'exp217_rank',218:'exp218_gray',219:'exp219_fusion',220:'exp220_confirm'}
    desc={216:'Temperature tuning on inner full-support NLL, comparing a global T, mouse T and primary confidence x entropy conditional T with 500 observations of shrinkage. Expected-utility decisions.',
    217:'Combine three streams via a cross-fitted candidate reranker over deduplicated top-100 unions with retained outside mass. Compare fixed 25% against NLL-based cross-fitted shrinkage. Why does recall translate poorly?',
    218:'Train a benefit regression on inner grayscale improvements. Compare held-out adaptive policy with simple acceptance by estimated expected gain. Fixed cost of 3 randomly sampled rows per entropy quartile per block, unchanged elsewhere. Rank metrics refer to the source posterior, flips count changed images. Prior EXP214 used 60x16 draws and 128 checks on exp70 highest entropy only. New 20x8 and 64 checks on EXP215, different action budget.',
    219:'Optimize convex weights under NLL for each outer fold separately, test global, per-mouse, conditional contributions and matched-seed temporal vs ensemble controls.',
    220:'Freeze independently supported components, reconstruct and verify choices, measure matched ablations and uncertainty. No fresh untouched labels beyond historical held repeats. No public claim.'}
    report=read(f'exp{num}.json')
    rows={}
    for f,table in report['folds'].items():
        rows[f]={}
        for k,a in table.items():
            if k=='reference':
                rows[f][k]=a
                continue
            rows[f][k]={m:compact(row) for m,row in a.items()}
            if num==217: rows[f][k]['changes']=a['pooled']['transitions']
    files=['exp216_data','exp216_calibration']
    if num!=216:files.append(code[num])
    if num==219: files.append('exp219_second')
    if num==220: files.extend(['exp217_rank','exp218_gray','exp219_fusion'])
    body='''Act as a critical Senior Data Scientist and Kaggle
competition expert.

Challenge my assumptions and conclusions.

Identify methodological mistakes, leakage, misleading
improvements, calibration issues and overlooked opportunities.

Evaluate whether this experiment provides credible evidence
toward beating 59.31402.

Return:

- KEEP / REVISE / REJECT / INCONCLUSIVE
- Technical justification
- Strongest objection
- Recommended corrections
- Highest-value next experiment
- Recommendation for inclusion in EXP220

Use only the evidence and code supplied below. Do not run tools, write files, contact any service, submit or access raw data. Please keep the review to 250-350 words. Identify material errors separately from suggestions for future work.'''
    extra=''
    for p in (O/f'notes{num}.md',O/f'extra{num}.json'):
        if p.exists(): extra+='\n'+p.read_text()
    body+=f'''
EXP{num} hypothesis and design. {desc[num]}
Primary is {report["primary"]}. Proposed decision: {decision}
{follow}
{extra}
Context: Team score verified via Kaggle history, submission 59728728, and pixel SHA-256 identical to author Bowen1314's released precomputed outputs. No trainable team model at that score. Isolated that team archive and never used it for research. The historical comparator here is EXP215 multiblend on Task 3 only (22.675 / 22.701 OCF, not a public score). This combines exp70 with a multiscale 5/10-bin calibrated empirical-Bayes CNN. It was historically +0.155/+0.070 vs exp70 with z 1.56/0.68. EXP214+215 improved vs exp70 by 0.161/0.077. Research replacement requires both folds vs matched reference at least +0.30 OCF and paired glyph z >=2.5 plus repo champion gate for any refit. No refit planned. Leaderboard equally averages three tasks. Same two historical outer folds overlap and were repeatedly studied. Neither is fresh. No pooling z across folds. No independent test performance inferred.
Protocol: Each fold has 2408 gallery glyphs x 3 sessions x 2 mice. The held query is repeat 4. Inner query is repeat 3 using exp70 two-source-repeat retriever and a ranker fit on disjoint glyph groups. CNN proxy trained on repeats 1-2 of 2068 glyphs, estimates calibration/EB on the remaining 340 using r3. The latter 340 are excluded from downstream inner fits. Outer fits use repeats 1-3 and original cached exp70. Source is model-specific, not raw spike retraining here. Full EXP215 decisions rechecked. Physical glyphs repeat across days. Each fold's meta-parameters fitted without the other fold. Exact PNG scores cached for binary pairs and official scorer for new pairs. Corrected utility matrix used as MBR approximation. 2000 paired bootstrap draws within fold grouped by glyph. Per-fold, per-mouse and negative results below.
{json.dumps(reduce_floats(rows))}
'''
    for name in files:
        body+='\n'+name+'.py\n'+(Path('scripts')/(name+'.py')).read_text()
    return body
if __name__=='__main__':
    num=int(sys.argv[1])
    dest=O/'reviews'/(sys.argv[2]+'.request.txt')
    assert not dest.exists()
    dest.write_text(packet(num,sys.argv[3],sys.argv[4] if len(sys.argv)>4 else ''))
