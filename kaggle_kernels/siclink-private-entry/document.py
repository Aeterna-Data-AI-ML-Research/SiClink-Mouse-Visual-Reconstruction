"""Adds the readable tables, cover image and metadata to the dataset folder. usage: document.py BUNDLE_DIR FONT"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE, D = Path(__file__).resolve().parent, Path(sys.argv[1])
z = np.load(D / 'order.npz'); nxt, cer = z['next_character'].astype(int), z['certainty'].astype(float)
print('next_character range', nxt.min(), nxt.max(), 'per pass without a successor', (nxt < 0).sum(1))
rows = []
for p in range(5):  # a link below 0.5 certainty, or a second link into the same character, ends a run
    ok = cer[p] >= .5
    into = {}
    for c in np.flatnonzero(ok):
        h = int(nxt[p, c])
        if h not in into or cer[p, c] > cer[p, into[h]]: into[h] = int(c)
    follow = {c: h for h, c in into.items()}
    runs, seen = [], set()
    for c in [c for c in range(2748) if c not in into] + list(range(2748)):
        if c in seen: continue
        run = []
        while c is not None and c not in seen: seen.add(c); run.append(c); c = follow.get(c)
        runs.append(run)
    runs.sort(key=len, reverse=True); assert sum(map(len, runs)) == 2748 == len(seen)
    print('pass', p + 1, 'runs', [len(r) for r in runs])
    for k, run in enumerate(runs):
        for i, c in enumerate(run):
            e = i == len(run) - 1
            rows.append((p + 1, k + 1, i + 1, c, '' if e else run[i + 1], '' if e else round(float(cer[p, c]), 4)))
with open(D / 'presentation_order.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['pass', 'run', 'position', 'character_index', 'next_character_index', 'link_certainty']); w.writerows(rows)
R = json.loads((D / 'rehearsal.json').read_text())['rows']
with open(D / 'rehearsal.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['recording', 'hidden_trials', 'named_right_percent', 'ocf', 'ocf_picture_only'])
    w.writerows((r['recording'].replace('mean', 'mean of the eight'), 549 if r['recording'] != 'mean' else 549 * (len(R) - 1), round(100 * r['named_right'], 1), round(r['ocf'], 1), round(r['ocf_picture_only'], 1)) for r in R)
R4 = json.loads((D / 'rehearsal.json').read_text())['task4']
with open(D / 'rehearsal_task4.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['step', 'mouse_1', 'mouse_2']); w.writerows((q['step'], q['mouse1'], q['mouse2']) for q in R4)
S = np.load(D / 'similarity.npy', mmap_mode='r'); print('similarity', S.shape, S.dtype, 'rows', len(rows), 'recordings', len(R))
# cover: characters of an open font on a chain, one of them missing
W, H = 560, 280; im = Image.new('RGB', (W, H), '#101820'); d = ImageDraw.Draw(im); big = ImageFont.truetype(sys.argv[2], 52); small = ImageFont.truetype(sys.argv[2], 19)
for k, line in enumerate(('山水火木天人', '日月田石口大')):
    y = 34 + k * 92; x0 = 62 + k * 0
    d.line((x0 - 62, y + 34, W, y + 34), fill='#3b82c4', width=3)
    for i in range(6):
        x = 20 + i * 90; gap = i == (3 if k == 0 else 2); ch = line[i]
        d.rectangle((x, y, x + 68, y + 68), fill='#101820' if gap else '#000000', outline='#f0a04b' if gap else '#d7dee5', width=3 if gap else 2)
        t = '?' if gap else ch; b = d.textbbox((0, 0), t, font=big); d.text((x + 34 - (b[0] + b[2]) / 2, y + 34 - (b[1] + b[3]) / 2), t, font=big, fill='#f0a04b' if gap else '#ffffff')
d.text((20, 222), 'SiClink: presentation order and novel glyphs', font=small, fill='#ffffff'); d.text((20, 247), 'Name a trial by the gap it fits', font=ImageFont.truetype(sys.argv[2], 15), fill='#9fb3c4')
im.save(HERE / 'dataset-cover-image.png')
(D / 'README.md').write_text((HERE / 'README.md').read_text())
H_ = {f.name: dict(bytes=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(D.iterdir()) if f.is_file() and not f.name.startswith('._') and f.name not in ('MANIFEST.json', 'dataset-metadata.json')}
(D / 'MANIFEST.json').write_text(json.dumps(H_, indent=1))
F = lambda n, t, d: dict(name=n, type=t, description=d)
res = [
 dict(path='presentation_order.csv', description='The recovered presentation order: five passes of 2,748 characters, one row per character and pass.', schema=dict(fields=[
  F('pass', 'numeric', 'Which of the five passes, 1 to 5'), F('run', 'numeric', 'A pass is cut into runs where a link is less than 50% certain. 1 is the longest run'), F('position', 'numeric', 'Place in the run, starting at 1'), F('character_index', 'numeric', "The character shown there, 0 to 2747, numbered as in the competition's train/pictures.npz"),
  F('next_character_index', 'numeric', 'The character shown next, empty at the end of a run'), F('link_certainty', 'numeric', 'Estimated probability that this next character is right, 0 to 1')])),
 dict(path='rehearsal.csv', description='Test of the method on training trials whose label was hidden, one row per recording.', schema=dict(fields=[
  F('recording', 'string', 'Mouse and session'), F('hidden_trials', 'numeric', 'Number of training trials whose label was hidden'), F('named_right_percent', 'numeric', 'Share of them that got the right character, in percent (chance is 0.04)'),
  F('ocf', 'numeric', 'Mean official OCF score of the submitted characters, 0 to 100'), F('ocf_picture_only', 'numeric', 'Approximate mean OCF of our decoders without the order, 0 to 100')])),
 dict(path='rehearsal_task4.csv', description='Test of the Task 4 method on 343 training characters kept out of every model.', schema=dict(fields=[
  F('step', 'string', 'Version of the method tested in this row'), F('mouse_1', 'numeric', 'Mean official OCF score, mouse 1, 0 to 100'), F('mouse_2', 'numeric', 'Mean official OCF score, mouse 2, 0 to 100')]))]
for n, t in {'order.npz': 'The recovered order as arrays: next character and certainty per pass, and the pass of every training trial.',
             'answers_task1.npz': 'Task 1: rendered images and names of the 340 unseen characters, and the probability of each character for each group of 20 trials.',
             'order_answers_task2.npz': 'Task 2: the 64 likeliest characters and their probabilities for each group of four trials.',
             'order_answers_task3.npz': 'Task 3: the 64 likeliest characters and their probabilities for each single trial.',
             'answers_task4.npz': 'Task 4: our 600 finished drawings of the new shapes with their sample ids.',
             'similarity.npy': 'Expected OCF score of drawing one training character (row) when the truth is another (column), 0 to 100.',
             'rehearsal.json': 'The rehearsal numbers as the notebook reads them.',
             'reference.npz': 'Character numbers of Tasks 1 to 3 to check the output of the notebook. Contains no pictures.',
             'source_code.zip.bin': 'Python source of every step behind these files with a guide, as a zip file. Remove .bin to unpack it.', 'README.md': 'The description of this dataset.', 'MANIFEST.json': 'Size and SHA-256 of each file.'}.items(): res.append(dict(path=n, description=t))
for r in res: assert (D / r['path']).exists(), r['path']
meta = dict(title='SiClink Four Tasks Data', id='moranzavdi/siclink-four-tasks-data', subtitle='Recovered stimulus order, decoder outputs, Task 4 drawings and source code', isPrivate='--public' not in sys.argv,
            description=(HERE / 'README.md').read_text(), licenses=[dict(name='CC-BY-NC-SA-4.0')], keywords=['biology', 'neuroscience', 'computer vision', 'image', 'pre-trained model'], expectedUpdateFrequency='weekly',
            userSpecifiedSources='Computed from the data of the Kaggle competition "SiClink Mouse Visual Reconstruction BCI Challenge": spike recordings from the visual cortex of two mice, training labels and training pictures. '
            'https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge . Decoder networks after the SiClink v10 Open Solution (Shipei Xing / Xing Lab, Apache-2.0). Font: Source Han Sans SC 2.005 (Adobe, SIL OFL 1.1). '
            'Character lists: jaywcjlove (MIT), cjkvi-ids (GPLv2).', resources=res)
assert 20 <= len(meta['subtitle']) <= 80, len(meta['subtitle'])
for q in (HERE, D): (q / 'dataset-metadata.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
print('documented', len(res), 'files; subtitle', len(meta['subtitle']), 'characters')
