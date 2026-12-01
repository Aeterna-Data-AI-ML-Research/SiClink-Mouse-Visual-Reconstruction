"""Rebuild the exact-fold summary of literature-based changes and Task 3 retrieval."""
import json
from scripts.exp62_research import RUNS,OUT,ARMS

def load(path):
    return json.loads(path.read_text())
def main():
    labels=['Oracle-approximating shrinkage','Within-neuron covariance blocks','Day-drift covariance','Robust noise covariance','Class-specific variance','Supervised signal subspace','Coordinate reliability weighting','Source-session weights','Repeat-calibrated kernel prior','Count compression']
    lines=['# Next-submission research results','','## Ten source-informed changes','',
           'Per-task changes in official PNG OCF relative to the packaged overnight model. Task 1 uses its existing predictions. Each discovery fold contains both mice, 2,408 held-day groups and 7,224 single-trial groups per mouse. Within each full block, the decoder considers 2,408 source glyphs. The 340 remaining training glyphs belong to the unseen-glyph task.',
           '', '| Temporal likelihood change | Task 2 fold 0 | Task 2 fold 1 | Task 3 fold 0 | Task 3 fold 1 |','|---|---:|---:|---:|---:|']
    for a,label in zip(ARMS,labels):
        v=[load(OUT/f'{t}_{a}_f{f}.json')['delta_mean'] for t in ('t2','t3') for f in (0,1)]
        lines.append('| '+label+' | '+' | '.join(f'{x:+.3f}' for x in v)+' |')
    lines+=['','No individual change reached +0.30 task OCF on both discovery folds. The two-fold shortlist is empty. Equal-weight competition impact from changing one task alone is one third of that task’s OCF change. [Sources and implementation rationale](RESEARCH.md)',
            '', '## Dedicated Task 3 retrieval','',
            'Each neural retriever searches every eligible glyph. Fusion adds standardized retrieval likelihood to the packaged decoder. The quota decoder reserves 20 of 100 places for the complementary retriever and uses the resulting shortlist as the possible ground truths in its expected-OCF decision. All eligible glyphs remain possible output images.',
            '', '| Retriever | Fold | Baseline recall@100 | Independent recall@100 | Fused recall@100 | Quota recall@100 | Union recall (up to 200) | Baseline recall@200 | Baseline OCF | Fusion Δ OCF | Quota Δ OCF |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for root,name in [('exp63_task3_retrieval','First-spike timing/order'),('exp64_event_retrieval','Coincidences/bursts')]:
        for f in range(4):
            d=load(RUNS/root/f'f{f}.json');r=d['recall']
            vals=' | '.join(f"{100*r[k]:.2f}%" for k in ('base','independent','fusion','quota','union','base200'))
            lines.append(f"| {name} | {f} | {vals} | {d['base_ocf']:.3f} | {d['fusion']['delta_mean']:+.3f} | {d['quota']['delta_mean']:+.3f} |")
    lines+=['','A larger union gets extra slots. Baseline recall@200 gives the matched-budget comparison. Fold results share some glyphs and recordings. Each exact-OCF delta is paired within glyph across both mice and sessions. Each fold JSON includes the glyph-cluster bootstrap interval, recovered hits and displaced hits.',
            '','[First-spike experiment design](../exp63_task3_retrieval/PLAN.md) · [Spike-coincidence experiment design](../exp64_event_retrieval/PLAN.md)']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
