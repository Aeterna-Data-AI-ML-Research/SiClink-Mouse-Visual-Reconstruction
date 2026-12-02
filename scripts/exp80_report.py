"""Summarize exact decisions and export glyph and morphology diagnostic tables."""
from collections import Counter, defaultdict
import csv
import json
import numpy as np

from scripts.exp80_radicals import metadata
from scripts.exp80_glyph_experts import ARMS, FAMILIES, OUT, RUNS

SPLITS = {'t1':(4,5,0,1), 't2':(0,1,2,3), 't3':(0,1),'verify':(0,1,2,3),'radical':(4,5,0,1)}


def write_csv(name, rows):
    with (OUT/name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    codes = np.load(RUNS/'exp56_render_transfer'/'mapping.npz')['code']
    radicals, strokes = metadata(codes)
    records = {}
    glyph_rows, family_rows, split_rows = [], [], []
    for task, folds in SPLITS.items():
        for f in folds:
            with np.load(OUT/f'{task}_{f}.npz') as data:
                ids, family, scores = data['ids'], data['families'], data['values']
                preds, choice, recall = data['identities'],data['choices'],data['top100']
            desc = ('discovery' if f>=4 else 'confirmation') if task in ('t1','radical') else 'outer'
            truth = np.arange(len(ids))
            matrices = [scores,preds==truth,choice==truth,recall]
            assert scores.shape[1:] == (len(ARMS),len(ids)) and np.isfinite(scores).all()
            records[task,f] = (ids, family, *matrices)
            for i,glyph_id in enumerate(ids):
                wrong = preds[:,0,i]
                rivals = Counter(wrong[wrong!=i])
                most = rivals.most_common(1)
                row = dict(task=task,fold=f,phase=desc,glyph_id=int(glyph_id),character=chr(codes[glyph_id]),
                           family=FAMILIES[family[i]], unihan_radical=radicals[glyph_id],
                           residual_strokes=strokes[glyph_id], observations=len(scores),
                           frequent_exp79_confusion=chr(codes[ids[most[0][0]]]) if most else '',
                           confusion_count=most[0][1] if most else 0)
                for a, arm in enumerate(ARMS):
                    row[f'{arm}_ocf'] = round(float(scores[:,a,i].mean()),5)
                    row[f'{arm}_correct_top1'] = int((preds[:,a,i]==i).sum())
                    row[f'{arm}_correct_chosen'] = int((choice[:,a,i]==i).sum())
                glyph_rows.append(row)
            for group in range(len(FAMILIES)):
                use = family==group
                if use.any():
                    for a, arm in enumerate(ARMS):
                        row = dict(task=task,fold=f,phase=desc,family=FAMILIES[group],arm=arm,
                                   glyphs=int(use.sum()), observations=int(use.sum()*len(scores)))
                        for label, data in zip(('ocf','top1','chosen_accuracy','recall100'),matrices):
                            row[label] = float(data[:,a,use].mean())
                            row[label+'_delta'] = float(data[:,a,use].mean() - data[:,0,use].mean())
                        family_rows.append(row)
            result = json.loads((OUT/f'{task}_{f}.json').read_text())
            for arm in ARMS:
                r=result[arm]
                split_rows.append(dict(task=task,fold=f,phase=desc,arm=arm,queries=int(len(scores)*len(ids)),
                                       ocf=r['ocf'],delta=r['delta_mean'],low=r['ci95'][0],high=r['ci95'][1],
                                       top1=r['top1'],chosen_accuracy=r['chosen_accuracy'],recall100=r['top100']))
    write_csv('per_glyph.csv',glyph_rows)
    write_csv('visual_groups.csv',family_rows)
    write_csv('splits.csv',split_rows)
    radical_rows = []
    for phase, folds in [('discovery',(4,5)), ('confirmation',(0,1))]:
        by_radical = defaultdict(list)
        for f in folds:
            ids, _, scores, hits, *_ = records['radical',f]
            for i, glyph in enumerate(ids):
                by_radical[radicals[glyph]].append((glyph,scores[:,:,i],hits[:,:,i]))
        for radical, observations in sorted(by_radical.items()):
            scores = np.concatenate([item[1] for item in observations])
            hits = np.concatenate([item[2] for item in observations])
            row = dict(phase=phase, radical=radical, glyphs=len(set(item[0] for item in observations)),
                       queries=len(scores))
            for a, name in enumerate(('exp79','shuffled','shared_radical','radical_strokes')):
                row[name+'_ocf'] = scores[:,a].mean()
                row[name+'_delta'] = (scores[:,a]-scores[:,0]).mean()
                row[name+'_top1'] = hits[:,a].mean()
            radical_rows.append(row)
    write_csv('radical_groups.csv',radical_rows)
    groups = [('Unseen glyphs, discovery','t1',(4,5)), ('Unseen glyphs, confirmation','t1',(0,1)),
              ('Held-out days','t2',SPLITS['t2']),('Single trials','t3',SPLITS['t3']), ('Binary verifiers, held-out days','verify',SPLITS['verify']),
              ('Unicode structure, discovery','radical',(4,5)), ('Unicode structure, confirmation','radical',(0,1))]
    summary = {}
    lines = ['# Identifying individual glyphs and visual families', '',
             'Each arm scores every candidate. A candidate’s known image selects its expert. Held-out neural observations supply the evidence for the identity decision. Exact OCF scores the final PNG chosen by expected utility. The six morphology labels describe pixel distributions and need no linguistic annotations.', '',
             '|Evaluation|Queries|Exp79 OCF|Control model|Family model|Individual model|Individual Δ [95% interval]|',
             '|---|---:|---:|---:|---:|---:|---|']
    for name, task, folds in groups:
        blocks = [records[task,f] for f in folds]
        metrics = np.array([[a.mean((0,2)) for a in b[2:]] for b in blocks]).mean(0)
        # Repeated glyph IDs across mice, sessions and folds are a single bootstrap cluster.
        # Preserve observed-query weighting while drawing glyphs with replacement.
        sums = defaultdict(lambda: np.zeros(4))
        counts = Counter()
        for ids, _, scores, *_ in blocks:
            for i,glyph in enumerate(ids):
                sums[int(glyph)] += scores[:,:,i].sum(0)
                counts[int(glyph)] += len(scores)
        values = np.array(list(sums.values()))
        weights = np.array([counts[k] for k in sums])
        rng = np.random.default_rng(80)
        boots = np.empty((2000,len(ARMS)))
        for r in range(len(boots)):
            ind = rng.integers(len(weights),size=len(weights))
            boots[r] = values[ind].sum(0) / weights[ind].sum()
        deltas = boots-boots[:, :1]
        intervals = np.quantile(deltas,[.025,.975],axis=0).T
        size = int(weights.sum())
        summary[name] = dict(queries=size, ocf=metrics[0].tolist(),top1=metrics[1].tolist(),
                             chosen_accuracy=metrics[2].tolist(),recall100=metrics[3].tolist(),
                             ci95_vs_exp79=intervals.tolist())
        lines.append(f'|{name}|{size:,}|'+ '|'.join(f'{v:.3f}' for v in metrics[0]) +
                     f'|{metrics[0,3]-metrics[0,0]:+.3f} [{intervals[3,0]:+.3f}, {intervals[3,1]:+.3f}]|')
    lines += ['', 'For the Unicode rows, the control shuffles radical labels, the family model uses the real radical, and the individual model also uses residual stroke count and visual similarity. For the binary verifiers, the columns specify which competing characters supplied negative training examples.',
              '', '|Evaluation|Top-1, exp79 / family / individual|Final identity accuracy, exp79 / family / individual|',
              '|---|---|---|']
    for name, item in summary.items():
        def rates(label):
            return ' / '.join(f"{100*item[label][i]:.2f}%" for i in (0,2,3))
        lines.append(f"|{name}|{rates('top1')}|{rates('chosen_accuracy')}|")
    lines += ['', '## Which visual groups benefited?', '',
              'Values below are exact OCF changes against exp79. Task 1 shows the confirmation sets. Task 2 and Task 3 average the recorded held-out observations. Per-family numbers are descriptive. Selecting the winning arm for each true glyph after evaluation would use the answer.',
              '', '|Visual group|T1 family / individual|T2 family / individual|T3 family / individual|',
              '|---|---:|---:|---:|']
    for family in FAMILIES:
        cells = []
        for task in ('t1','t2','t3'):
            changes = []
            for arm in ('family','individual'):
                selected = [r for r in family_rows if r['task']==task and r['family']==family
                            and r['arm']==arm and r['phase']!='discovery']
                changes.append(np.average([r['ocf_delta'] for r in selected],
                                          weights=[r['observations'] for r in selected]))
            cells.append(' / '.join(f'{v:+.3f}' for v in changes))
        lines.append('|'+family+'|'+'|'.join(cells)+'|')
    lines += ['', 'Exp79 top-1 errors also occur across visual families. On Task 1 confirmation, '
              'a correct visual-family prediction is available for only some errors. The following '
              'counts use the true family solely as a diagnostic.']
    for task, folds in [('t1',(0,1)),('t2',SPLITS['t2']),('t3',SPLITS['t3'])]:
        within = wrong = 0
        for f in folds:
            with np.load(OUT/f'{task}_{f}.npz') as z:
                pred = z['identities'][:,0]
                incorrect = pred != np.arange(len(z['ids']))
                group = z['families']
                within += int(((group[pred]==group[None,:]) & incorrect).sum())
                wrong += int(incorrect.sum())
        lines += [f'Task {task[1]} had {within:,} within-family errors out of {wrong:,} '
                  f'wrong top-1 predictions ({100*within/wrong:.1f}%).']
    overall = np.mean([np.asarray(summary[label]['ocf']) for label in
                       ('Unseen glyphs, confirmation','Held-out days','Single trials')],axis=0)
    real_radical = np.array(summary['Unicode structure, confirmation']['ocf'])
    if overall[0] > max(overall[1:]) and real_radical[0] > max(real_radical[2:]):
        lines[2:2] = [
            f'**Decision: retain exp79.** Compared with the locked decoder, separate character models '
            f'changed the equal-weight local score by {overall[3]-overall[0]:+.3f} OCF and morphology-family models '
            f'by {overall[2]-overall[0]:+.3f}. On the two confirmation galleries of unseen characters, '
            f'pooling by Unicode radical changed Task 1 OCF by {real_radical[2]-real_radical[0]:+.3f}. '
            'The family router also lost score on one confirmation gallery. No candidate qualified for promotion.', '']
    lines += ['', '## Equal-weight score and routing', '',
              f'Using the confirmation galleries for Task 1 and all the specified folds for Tasks 2 and 3, '
              f'the equal-weight local scores are exp79 {overall[0]:.3f}, globally shared {overall[1]:.3f}, '
              f'family {overall[2]:.3f}, individual {overall[3]:.3f}. These are validation scores, not public LB estimates.',
              '', 'The binary-verifier row is a separate follow-up. All three alternatives train a binary classifier per '
              'character. Their negative examples are random gallery glyphs, random glyphs from the same family, '
              'or the individual character’s 32 nearest visual neighbors, respectively. The other rows compare '
              'global, family-level and individual response models. For the two Unicode rows the three '
              'alternatives instead represent shuffled radicals, real shared radicals, and individual '
              'visual similarity weighted by shared radical and residual-stroke count. Unicode metadata '
              'is supplied under Unicode License v3. [Unihan field definitions](https://www.unicode.org/reports/tr38/) · '
              '[License](UNICODE-LICENSE.txt)',
              '', 'The exploratory router routes using the visual family of the baseline top-1 prediction. '
              'On discovery it chose the family expert for ' + ', '.join(
              k for k,v in json.loads((OUT/'routing_policy.json').read_text())['policy'].items() if v=='family') +
              '. It kept the incumbent for the remaining families.']
    for f in (0,1):
        r=json.loads((OUT/f'router{f}.json').read_text())
        lines.append(f"Confirmation group {f+1} changed by {r['delta_mean']:+.3f} OCF "
                     f"(95% interval {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f}), with "
                     f"{r['rerouted']:,}/{r['queries']:,} queries routed to an expert.")
    lines += ['', 'Intervals resample unique glyph IDs with all their observations together. They describe uncertainty for these fixed recordings. Some days and repeat folds share source data. Each individual glyph has only 2, 6 or 8 held-out observations per fold, and the standalone glyph rows are too sparse to justify switching its model.',
              '', '[Per-character results and frequent confusions](per_glyph.csv) · [Visual-group metrics](visual_groups.csv) · [Results by Unicode radical](radical_groups.csv) · [Per-split OCF, identification and recall](splits.csv) · [Methods and published research](PROTOCOL.md)']
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
