"""Audit available historical evidence and store reproducible checksums."""
import ast,re,json,hashlib
from pathlib import Path
import numpy as np
out=Path("runs/exp216_220")
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def match(p):return re.search('exp(19[2-9]|20[0-9]|21[0-5])([^0-9]|$)',str(p),re.I)
manifest={}
for folder in ['reports','scripts','runs']:
    for p in Path(folder).iterdir():
        if p.name.startswith('.') or not match(p): continue
        for q in (p.rglob('*.json') if p.is_dir() else [p]):
            if q.name.startswith('.') or q.suffix not in ('.py','.md','.json'):continue
            text=q.read_text()
            info={'sha256':hashfile(q)}
            if q.suffix=='.json':
                x=json.loads(text)
                if isinstance(x,dict):
                    info.update(keys=list(x)[:25],verdict=str(x.get('verdict',''))[:300])
            if q.suffix=='.py':
                info['functions']=[r.name for r in ast.parse(text).body if isinstance(r,(ast.FunctionDef,ast.ClassDef))]
            if q.suffix=='.md':info['sections']=[s for s in text.splitlines() if s.startswith('#')]
            manifest[str(q)]=info
for f in range(2):
    for m in ['mice1','mice2']:
        for b in [5,10]:
            p=Path(f'.cache_tmp/exp206_215/fit_f{f}_{m}_{b}.npz')
            z=np.load(p)
            assert (z['proxy'].shape==z['pred'].shape and z['pred'].shape[:2]==(3,2408)
                    and z['params']>=300000 and len(z['proxy_losses'])==90 and len(z['losses'])==30)
            manifest[str(p)]={'sha256':hashfile(p),'shape':list(z['pred'].shape),'parameters':int(z['params'])}
        for path in [f'runs/exp166_t3_hungarian/cache/revised_f{f}_{m}.npz',f'runs/exp70_union_reranker/f{f}_{m}.npz']+[f'.cache_tmp/t3_joint_reranker/f{f}_{m}/r2_s{j}.npz' for j in range(3)]:
            manifest[path]=dict(sha256=hashfile(Path(path)))
for p in [Path('submissions/exp192_t2_window_tta/kaggle_submission.zip'),Path('submissions/exp198_s7/kaggle_submission.zip')]:
    manifest[str(p)]={'sha256':hashfile(p)}
print(len(manifest))
(out/'inventory.json').write_text(json.dumps(manifest,indent=2))
