"""Summarize completed full fold pairs, including where an alternate action helped."""
import json

import numpy as np

from scripts.exp77_contour import OUT


def read(stem):
    return json.loads((OUT / f'{stem}.json').read_text())


def array(stem, name='values'):
    with np.load(OUT / f'{stem}.npz') as data:
        return data[name].copy()


def bounds(result):
    low, high = result['ci95']
    return f"{result['delta_mean']:+.3f} [{low:+.3f}, {high:+.3f}]"


def slice_rows(fold, mouse, session, confidence, base, independent, oracle, selector):
    # Rank within each mouse/day. Confidence is the incumbent's peak posterior.
    order = np.argsort(confidence, kind='stable')
    for label, rows in [('all', order), *zip(('Q1', 'Q2', 'Q3', 'Q4'), np.array_split(order, 4))]:
        diff = independent[rows] - base[rows]
        yield dict(fold=fold, mouse=mouse, session=session, confidence=label, queries=len(rows),
                   base=float(base[rows].mean()), independent=float(independent[rows].mean()),
                   independent_win_rate=float((diff > 0).mean()),
                   oracle_gain=float((oracle[rows]-base[rows]).mean()),
                   selector_gain=float((selector[rows]-base[rows]).mean()))


def main():
    report = ['# Independent spike decoders against exp76', '',
              'Measured public reference **46.17922**. Values below are exact local OCF. '
              'Each day or repeat fold includes both mice. The oracle can see the answer for each '
              'query and measures the maximum available gain among its inputs.', '', '## Task 2', '',
              '|Held day|Queries|exp76|Unit attention|10% blend|Learned selector|Oracle|Selector Δ [95% interval]|',
              '|---|---:|---:|---:|---:|---:|---:|---|']
    t2, t3, slices = [], [], {'task2': [], 'task3': []}
    all_actions = {'task2': [], 'task3': []}
    for fold in range(4):
        result, gate = read(f't2_f{fold}'), read(f't2_gate{fold}')
        scores = array(f't2_f{fold}')
        confidence, chosen = [array(f't2_gate{fold}', key) for key in ('confidence', 'scores')]
        assert scores.shape == (2, 6, 2408) and chosen.shape == confidence.shape == (2, 2408)
        assert np.isfinite(scores).all() and np.isfinite(chosen).all()
        ceiling = np.maximum(scores[:, [0, 2, 4]].max(1), chosen)
        all_actions['task2'].append(float((ceiling - scores[:, 0]).mean()))
        session = 4-fold
        for m in range(2):
            base, alt = scores[m, 0], scores[m, 2]
            slices['task2'].extend(slice_rows(fold,m+1,session,confidence[m],base,alt,
                                               np.maximum(base,alt),chosen[m]))
        v = [result[k]['ocf'] for k in ('control','independent','fusion')]+[gate['ocf'],result['oracle']['ocf']]
        report.append(f'|{session}|4,816|'+'|'.join(f'{x:.3f}' for x in v)+f'|{bounds(gate)}|')
        t2.append(v)
    t2mean = np.mean(t2,0)
    repeats = [m for f in range(4) for m in read(f't2_gate{f}')['refit']]
    changed = np.sum([r['changed'] for r in repeats], axis=0)
    replay_delta = np.mean([r['mean_delta'] for r in repeats], axis=0)
    report += ['|Mean||'+'|'.join(f'{x:.3f}' for x in t2mean)+'||', '',
               'The selector could use the incumbent, the transformer or the fixed blend. '
               'The Task 2 oracle compares only the incumbent and standalone transformer. '
               'The follow-up selector uses a separate refit. Exp76 scores reproduced for every trial. '
               f'Of 19,264 held-day query groups, {changed[1]:,} standalone and {changed[2]:,} blended '
               f'scores differed between fits. Their average OCF changes were {replay_delta[1]:+.4f} and '
               f'{replay_delta[2]:+.4f}. The selector was scored on the predictions that supplied its confidence features.', '',
               '|Held day|exp76 recall@100|Independent recall@100|Blend recall@100|Extra true top-100 hits vs exp76|Blend Δ OCF [95% interval]|',
               '|---|---:|---:|---:|---:|---|']
    for f in range(4):
        result = read(f't2_f{f}')
        rec = result['retrieval']
        report.append(f'|{4-f}|'+ '|'.join(f'{100*rec[k]:.2f}%' for k in ('base','independent','fusion'))
                      +f"|{rec['unique_hits']}|{bounds(result['fusion'])}|")
    report += ['', '## Task 3', '', '|Fold|Queries|exp76|Gallery|Direct image|10% blend|Learned selector|Oracle|Selector Δ [95% interval]|',
               '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    retrieval, miss_rows = [], []
    keys = ('control','gallery','direct','fusion','selector','oracle')
    for f in range(2):
        result = read(f't3_f{f}')
        v = [result[k]['ocf'] for k in keys]
        t3.append(v)
        report.append(f'|{f}|14,448|'+'|'.join(f'{x:.3f}' for x in v)+f"|{bounds(result['selector'])}|")
        scores, stats = array(f't3_f{f}'), array(f't3_diagnostics{f}')
        assert scores.shape == (14448,7) and stats.shape == (14448,5)
        all_actions['task3'].append(float((scores[:, :5].max(1)-scores[:, 0]).mean()))
        assert np.isfinite(scores).all() and np.isfinite(stats).all()
        np.testing.assert_array_equal(1-scores[:,-1],stats[:,2])
        hits = stats[:,2:].astype(bool)
        rec = '|' .join(f'{100*r:.2f}%' for r in hits.mean(0))
        retrieval.append(f'|{f}|{rec}|{(hits[:,1]&~hits[:,0]).sum()}|{bounds(result["fusion"])}|')
        miss_rows.append(f'|{f}|{result["control"]["n_miss"]}|'
                         +'|'.join(f"{result[k]['miss']:.3f}" for k in keys)+'|')
        sessions = [s for s in range(1,5) if s != 4-f]
        for m in range(2):
            for j, day in enumerate(sessions):
                sl = slice((m*3+j)*2408, (m*3+j+1)*2408)
                a = scores[sl]
                slices['task3'].extend(slice_rows(f,m+1,day,stats[sl,0],a[:,0],a[:,1],a[:,5],a[:,4]))
    t3mean = np.mean(t3,0)
    report += ['|Mean||'+'|'.join(f'{x:.3f}' for x in t3mean)+'||', '',
               '|Fold|exp76 recall@100|Gallery recall@100|Blend recall@100|Extra true top-100 hits vs exp76|Blend Δ OCF [95% interval]|',
               '|---|---:|---:|---:|---:|---|',*retrieval,'',
               '### When exp76 missed the true glyph in its top 100', '',
               '|Fold|Misses|exp76|Gallery|Direct image|10% blend|Learned selector|Oracle|',
               '|---|---:|---:|---:|---:|---:|---:|---:|',*miss_rows,'',
               '## Confidence and complementary predictions', '',
               'Quartiles use the exp76 peak posterior within each mouse and recording. '
               'Q1 is least confident. Oracle gains below average the per-recording means. '
               'The Task 3 oracle includes the direct image as a third choice.', '',
               '|Task|Confidence|exp76 OCF|Oracle gain|Learned selector gain|',
               '|---|---|---:|---:|---:|']
    for task, records in slices.items():
        for q in ('Q1','Q2','Q3','Q4'):
            group = [r for r in records if r['confidence']==q]
            report.append(f'|{task[-1]}|{q}|'+
                          '|'.join(f'{np.mean([r[k] for r in group]):.3f}' for k in
                                   ('base','oracle_gain','selector_gain'))+'|')
    report += ['', 'The [full breakdown](slices.json) includes every mouse and day. '
               'Intervals use paired glyph-level bootstrap resampling within each fold. '
               'The two Task 3 folds share recordings and glyphs, so pooling their trials as independent would overstate precision. '
               'The Task 3 selector used a likelihood-only approximation to exp76 on the inner repeat. '
               'The Task 2 selector follow-up was motivated by the first development fold. '
               'The unit transformer uses unit identity and spike counts because anatomical metadata is unavailable. '
               'Its fixed visual targets use only competition glyphs.', '',
               'Task 1 uses the submitted exp76 predictions. For reference, simultaneously switching '
               f'both tasks to the tested 10% blends changes the equal-weight overall validation score by '
               f'{((t2mean[2]-t2mean[0])+(t3mean[3]-t3mean[0]))/3:+.3f}. '
               f'The two learned selectors together change it by '
               f'{((t2mean[3]-t2mean[0])+(t3mean[4]-t3mean[0]))/3:+.3f}. '
               'These changes summarize local folds. Only a Kaggle evaluation establishes a new public score.', '',
               'With hindsight, choosing the best of *all* the tested outputs on each validation query '
               '(including fixed blends and selector outputs) gains '
               f'{np.mean(all_actions["task2"]):.3f} on Task 2 and {np.mean(all_actions["task3"]):.3f} on Task 3. '
               f'Together this bounds the overall local gain from choosing among these predictions at '
               f'{sum(np.mean(v) for v in all_actions.values())/3:.3f}, with Task 1 fixed.', '',
               '[Training and evaluation protocol](PROTOCOL.md)']
    blend_gains = [read(f't3_f{f}')['fusion']['delta_mean'] for f in range(2)]
    selector_gains = [read(f't3_f{f}')['selector']['delta_mean'] for f in range(2)]
    if max(blend_gains + selector_gains) < 0 and max(t2mean[2:4]) < t2mean[0]:
        report[2:2] = ['**Decision: retain exp76.** Both Task 3 combinations lost OCF on both full folds. '
                       'Both Task 2 combinations lost OCF on average across four held-out days. '
                       'The experiment produced no candidate for a new full refit or submission.', '']
    (OUT/'slices.json').write_text(json.dumps(slices, indent=2))
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n')


if __name__ == '__main__':
    main()
