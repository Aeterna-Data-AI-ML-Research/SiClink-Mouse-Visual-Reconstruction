"""Public package from the private one: no pictures of the competition, no upload scripts or working notes in the source archive.
usage: publicize.py PRIVATE_BUNDLE PUBLIC_BUNDLE FONT"""
import io, re, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; K = HERE.parent; R = K.parents[1]
A, D = Path(sys.argv[1]), Path(sys.argv[2])
if D.exists(): shutil.rmtree(D, ignore_errors=True)
D.mkdir(parents=True, exist_ok=True)
for n in ('answers_task1.npz', 'order.npz', 'order_answers_task2.npz', 'order_answers_task3.npz', 'generator.pt', 'similarity.npy', 'rehearsal.json'): shutil.copyfile(A / n, D / n)

# reference: numbers instead of pictures
x = np.load(A / 'reference.npz')['images']
g = ((np.load(R / 'data/official_dataset/train/pictures.npz')['images'] >= 128) * 255).astype('u1'); r = np.load(A / 'answers_task1.npz')['images']
G, T = {a.tobytes(): i for i, a in enumerate(g)}, {a.tobytes(): i for i, a in enumerate(r)}
c = np.array([T.get(a.tobytes(), -1) if k < 2720 else G.get(a.tobytes(), -1) for k, a in enumerate(x)], 'i2')
b = x.reshape(-1, 8, 8, 8, 8).mean((2, 4))[c < 0]
assert (c[:2720] >= 0).all()
np.savez_compressed(D / 'reference.npz', character=c, blocks=np.round(b).astype('u1'))
print('reference: plain', int((c >= 0).sum()), 'drawn', len(b), 'bytes', (D / 'reference.npz').stat().st_size)

# source archive
DROP = {'publish.sh', 'republish.sh', 'after.sh', 'build.sh', 'RESEARCH_LOG.md', 'verify_csv.py', 'pack.py'}
z = zipfile.ZipFile(A / 'source_code.zip.bin'); n = 0
with zipfile.ZipFile(D / 'source_code.zip.bin', 'w', zipfile.ZIP_DEFLATED) as o:
    for i in z.namelist():
        if i.endswith('/') or Path(i).name in DROP: continue
        t = z.read(i).decode('utf-8', 'replace')
        t = re.sub(r'/path/to/CASMI/tmp/claude-501/[^\s\'"]*?scratchpad', '/path/to/scratch', t).replace('/Volumes/pics', 'an external disk')
        assert not re.search(r'claude-501|/Users/|/Volumes/', t), i
        o.writestr(i, t); n += 1
    o.writestr('HOW_TO_RUN.md', (HERE / 'HOW_TO_RUN.md').read_text())
print('source files', n + 1)
subprocess.run([sys.executable, str(HERE / 'document.py'), str(D), sys.argv[3]], check=True)
