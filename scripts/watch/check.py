"""Watch of the SiClink competition, run every 3 hours by the scheduled task 'siclink-watch' (set up Dec 28, 2026 at the user's word). READ ONLY: it downloads the public leaderboard and lists
public notebooks and datasets with the Kaggle command line tool, compares them with the last run and prints what changed. Nothing is submitted, pushed or posted.
State and snapshots: /tmp/siclink262/watch (state.json, one folder per leaderboard download).      usage: python -I check.py"""
import csv, glob, json, os, subprocess, time, zipfile
K, C, W = '/Users/mz/Library/Python/3.14/bin/kaggle', 'siclink-mouse-visual-reconstruction-bci-challenge', '/tmp/siclink262/watch'
os.makedirs(W, exist_ok=True); sp = f'{W}/state.json'; old = json.load(open(sp)) if os.path.exists(sp) else {}; new, out = {}, []
def run(*a):
    r = subprocess.run([K, *a], capture_output=True, text=True, timeout=120); return r.stdout
# leaderboard
d = f'{W}/lb_{time.strftime("%m%d_%H%M")}'; os.makedirs(d, exist_ok=True); run('competitions', 'leaderboard', C, '--download', '-p', d)
z = glob.glob(f'{d}/*.zip')
if z:
    with zipfile.ZipFile(z[0]) as f:
        name = [n for n in f.namelist() if n.endswith('.csv') and '/' not in n and '..' not in n][0]; rows = list(csv.DictReader(f.read(name).decode('utf-8-sig').splitlines()))
    rows.sort(key=lambda r: -float(r['Score'])); lb = {r['TeamId']: (float(r['Score']), int(r['SubmissionCount'])) for r in rows}; new['lb'] = lb
    me = next((i for i, r in enumerate(rows) if 'moranzavdi' in r.get('TeamMemberUserNames', '')), None)
    out.append(f'leaderboard ({name[-23:-4]} UTC, {len(rows)} teams): top ten ' + ' '.join(f'{float(r["Score"]):.2f}' for r in rows[:10]))
    if me is not None: out.append(f'   we: rank {me + 1} with {float(rows[me]["Score"]):.5f}; teams between 99 and 100.5: {sum(99 < v[0] < 100.5 for v in lb.values())}; teams above 100: {sum(v[0] > 100 for v in lb.values())}')
    if 'lb' in old:
        ch = [(i + 1, old['lb'].get(r['TeamId'], [None])[0], float(r['Score']), r['SubmissionCount'], r['LastSubmissionDate'][:16]) for i, r in enumerate(rows) if float(r['Score']) > 99 and (r['TeamId'] not in old['lb'] or abs(old['lb'][r['TeamId']][0] - float(r['Score'])) > 1e-6)]
        out.append(f'   teams above 99 whose score changed since the last check: {len(ch)}')
        out += [f'      rank {a}: {"new" if b is None else f"{b:.3f}"} -> {c:.3f} (entries {n}, last {t} UTC)' for a, b, c, n, t in ch[:25]]
        if me is not None and old.get('rank') and old['rank'] != me + 1: out.append(f'   OUR RANK changed: {old["rank"]} -> {me + 1}')
    new['rank'] = None if me is None else me + 1
else: out.append('leaderboard: download failed'); new['lb'] = old.get('lb', {}); new['rank'] = old.get('rank')
# notebooks and datasets
for key, args in (('notebooks', ('kernels', 'list', '--competition', C, '--sort-by', 'dateRun', '--page-size', '30', '--csv')), ('datasets', ('datasets', 'list', '-s', 'siclink', '--sort-by', 'updated', '--csv'))):
    txt = run(*args); rows = [r for r in csv.reader(txt.splitlines()) if r and '/' in r[0]]
    cur = {r[0]: ' | '.join(r[1:]) for r in rows}; new[key] = cur if cur else old.get(key, {})
    if not cur: out.append(f'{key}: listing failed'); continue
    if key in old:
        ch = [f'      {"NEW" if k not in old[key] else "changed"}: {k} | {v}' for k, v in cur.items() if old[key].get(k) != v]
        out.append(f'{key}: {len(cur)} listed, new or changed since the last check: {len(ch)}'); out += ch
    else: out.append(f'{key}: {len(cur)} listed (first run, nothing to compare)')
json.dump(new, open(sp, 'w')); print(time.strftime('%Y-%m-%d %H:%M'), 'local time'); print('\n'.join(out))
