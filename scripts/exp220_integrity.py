"""Pin local evidence, verify prior matches, fail closed if caches drift."""
import hashlib,json,sys,platform
from pathlib import Path
from importlib.metadata import version
root=Path.cwd()
cache=root/'.cache_tmp/exp216_220'
out=root/'runs/exp216_220'
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(file, mutable=False):
    n=0
    for name,h in json.loads((out/file).read_text()).items():
        if mutable and Path(name).name.startswith('memo_'): continue
        if isinstance(h,dict):h=h['sha256']
        assert digest(root/name)==h,name
        n+=1
    print('verified',file,n,flush=True)
def run(stage):
    target=out/f'fingerprint_{stage}.json'
    if target.exists():
        check(target.name,stage!='final')
        return
    if stage=='sources':
        check('inputs216.json')
        check('inventory.json')
        check('scoring216.json',True)
    if stage=='final':check('fingerprint_before.json',True)
    files=[p for p in cache.iterdir() if not p.name.startswith('.') and p.is_file() and '.partial' not in p.name and p.suffix in ('.npy','.npz','.pt')]
    files+=[p for p in (root/'scripts').glob('exp2*.py') if p.name.startswith(('exp216','exp217','exp218','exp219','exp220'))]
    files+=[p for p in out.glob('*.json') if not p.name.startswith(('.','fingerprint'))]
    files+=[out/'plan220.md',root/'submissions/exp192_t2_window_tta/kaggle_submission.zip']
    assert digest(cache/'provenance_only/59728728.raw')==json.loads((out/'provenance.json').read_text())['team_zip_sha256']
    result={str(p.relative_to(root)):digest(p) for p in files}
    if stage!='sources':
        for k,v in json.loads((out/'fingerprint_sources.json').read_text()).items():
            if k.startswith('.cache_tmp/') and 'memo_' not in k:
                assert result[k]==v,k
    target.write_text(json.dumps(result,indent=2,sort_keys=True))
    print('recorded',stage,len(result),flush=True)
if __name__=='__main__':
    if not (out/'environment.json').exists():
        (out/'environment.json').write_text(json.dumps(dict(os=platform.platform(),python=sys.version,packages={x:version(x) for x in ['numpy','torch','scipy','Pillow','scikit-learn']}),indent=2))
    run(sys.argv[1])
