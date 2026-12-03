"""Build and verify only the local fallback package, including exact directional OCF."""
import base64,csv,hashlib,io,json,os,subprocess,sys,zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from src.ocf.score import score
from siclink.paths import ALLOW_KAGGLE_SUBMIT
assert ALLOW_KAGGLE_SUBMIT is False
root=Path.cwd()
cache=root/'.cache_tmp/exp100_safe'
runs=root/'runs/exp100_safe_floor'
parent=root/'submissions/exp85_t1_v4_refit2748'
dest=root/'submissions/exp100_safe_floor'
parent_sha='7691e0df028a2c2745cb116fd0919cfbcd38a27aa74f42304c7835020a2cc88e'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(parent/'kaggle_submission.zip')==parent_sha
sys.path.insert(0,str(cache/'verifier_root'))
from convert_to_kaggle import convert
def blob(img):
    b=io.BytesIO()
    Image.fromarray(img).save(b,'PNG')
    return b.getvalue()
@lru_cache(maxsize=12000)
def image(b):
    with Image.open(io.BytesIO(b)) as im:
        assert im.format=='PNG' and im.mode=='L' and im.size==(64,64)
        a=np.asarray(im)
    assert np.all((a==0)|(a==255))
    return a
def rows(z):
    with zipfile.ZipFile(z) as f:
        return list(csv.DictReader(io.TextIOWrapper(f.open('submission.csv'))))
with np.load(cache/'t1.npz') as z:
    pb=[blob(a) for a in z['pix']]
    new={str(s):pb[i] for s,i in zip(z['ids'].flat,z['idx'].flat)}
    expected={str(s):pb[i] for s,i in zip(z['ids'].flat,z['old'].flat)}
    mouse_ids={str(s):m+1 for m,b in enumerate(z['ids'].reshape(2,-1)) for s in b}
pix=(np.load(root/'data/official_dataset/train/pictures.npz')['images']>=128).astype('B')*255
pb=[blob(a) for a in pix]
for m in (1,2):
    with np.load(cache/f't2_mice{m}.npz') as z:
        assert len(np.unique(z['ids']))==2748
        for sid,i in zip(z['ids'],z['idx']):
            assert sid not in new
            new[sid]=pb[i];mouse_ids[sid]=m
assert len(new)==8216
with zipfile.ZipFile(parent/'submission.zip') as old, zipfile.ZipFile(dest/'submission.zip.partial','w',zipfile.ZIP_DEFLATED) as zz:
    for name in old.namelist():
        sid=Path(name).stem
        b=old.read(name)
        if sid in expected: assert np.array_equal(image(expected[sid]),image(b)),sid
        zz.writestr(name,new.get(sid,b))
os.replace(dest/'submission.zip.partial',dest/'submission.zip')
pending=dest/'kaggle_submission.partial.zip'
if pending.exists(): pending.unlink()
assert convert(dest/'submission.zip',pending)==30200
# The archived parent used a different PNG encoder. Keep its original manifest
# payload for every known raster and its exact row for every inherited sample.
original=rows(parent/'kaggle_submission.zip')
adapted=rows(pending)
canonical={}
def pixel_key(value):
    return hashlib.sha256(image(base64.b64decode(value,validate=True)).tobytes()).digest()
for r in original:
    canonical.setdefault(pixel_key(r['prediction']),r['prediction'])
with zipfile.ZipFile(dest/'manifest.partial.zip','w',zipfile.ZIP_DEFLATED) as z:
    with z.open('submission.csv','w') as stream, io.TextIOWrapper(stream,newline='') as h:
        writer=csv.DictWriter(h,fieldnames=['sample_id','prediction'])
        writer.writeheader()
        for oldrow,newrow in zip(original,adapted):
            sid=oldrow['sample_id']
            assert sid==newrow['sample_id']
            if sid not in new or pixel_key(oldrow['prediction'])==pixel_key(newrow['prediction']):
                writer.writerow(oldrow)
            else:
                newrow['prediction']=canonical.get(pixel_key(newrow['prediction']),newrow['prediction'])
                writer.writerow(newrow)
os.replace(dest/'manifest.partial.zip',dest/'kaggle_submission.zip')
pending.unlink()
readme="""# EXP100 safe-floor fallback

Local review candidate, ALLOW_KAGGLE_SUBMIT = False. Parent git_sha recorded by exp85 is ba27e3708cafb8c73735be5c86c58153319dc199.
Task 1 uses exp85 Arm_B_iso with temperatures .16/.12. Task 2 refits T2_1 on four days, with two new ten-epoch CPU matchers. Task 3 inherits exp85 PNGs.

## Reproduce

From the repository root, run the following with the same local competition archive and exp85 checkpoints.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
export COPYFILE_DISABLE=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 ALLOW_KAGGLE_SUBMIT=False
export TMPDIR="$PWD/.cache_tmp/exp100_safe/tmp" MPLCONFIGDIR="$PWD/.cache_tmp/exp100_safe/mpl" TORCH_HOME="$PWD/.cache_tmp/exp100_safe/torch"
export PYTHONPATH="$PWD/.cache_tmp/exp100_safe/official:$PWD"
py=/Users/mz/.venvs/siclink-bci/bin/python
"$py" -B siclink/exp100_safe/stage.py
"$py" -B siclink/exp100_safe/public_t1.py
"$py" -B siclink/exp100_safe/refit.py
"$py" -B siclink/exp100_safe/package.py
```

The verifier checks the official sample from the competition archive. The additional distribution gate uses 1,800 distinct predictions per mouse. See runs/exp100_safe_floor/VERIFY_exp100_safe_floor.json for both results. Task 3 retains the shipped CSV payloads as well as the raw PNGs.
"""
(dest/'README.md').write_text(readme)
# The verifier recursively searches its own root. Use its byte-identical script under a scoped root
# containing only the official sample, repo configuration and the historical metric it expects.
verifier=cache/'verifier_root/scripts/verify_kaggle_package.py'
assert sha(verifier)==sha(root/'scripts/verify_kaggle_package.py')
vp=subprocess.run([sys.executable,'-B',str(verifier),'--dir',str(dest)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
(runs/'verifier.log').write_text(vp.stdout)
vr=json.loads((dest/'verification_report.json').read_text())
assert vp.returncode==0 and vr['pass_count']==14 and vr['fail_count']==0,vr
before,after=rows(parent/'kaggle_submission.zip'),rows(dest/'kaggle_submission.zip')
with (cache/'verifier_root/sample_submission.csv').open() as h:
    official=[r['sample_id'] for r in csv.DictReader(h)]
assert len(after)==len(before)==len(official)==len(set(official))==30200
assert [r['sample_id'] for r in after]==[r['sample_id'] for r in before]==official
groups={}; comparisons={}
for task in (1,2,3):
    for m in ((0,1,2) if task<3 else (0,)):
        groups[task,m]=dict(n=0,flips=0,old=Counter(),new=Counter(),pairs=Counter())
with zipfile.ZipFile(parent/'submission.zip') as oldzip, zipfile.ZipFile(dest/'submission.zip') as newzip:
    for a,b in zip(before,after):
        sid=a['sample_id'];task=int(sid[9]); fn=f'task{task}/{sid}.png'
        old=base64.b64decode(a['prediction'],validate=True); newblob=base64.b64decode(b['prediction'],validate=True)
        orig=oldzip.read(fn); newraw=newzip.read(fn)
        if task==3: assert orig==newraw and a==b
        ob,nb=image(old),image(newblob)
        assert np.array_equal(image(newraw),nb)
        if task<=2: assert np.array_equal(nb,image(new[sid]))
        od=hashlib.sha256(ob.tobytes()).digest(); nd=hashlib.sha256(nb.tobytes()).digest()
        for m in ((0,mouse_ids[sid]) if task<3 else (0,)):
            g=groups[task,m];g['n']+=1;g['old'][od]+=1;g['new'][nd]+=1
            if od!=nd:
                g['flips']+=1;key=(nd,od);comparisons[key]=(newblob,old);g['pairs'][key]+=1
print('14/14 and full PNG/manifest parity passed; exact scoring',len(comparisons),'distinct changed pairs',flush=True)
def exact(key):
    a,b=comparisons[key]
    return float(score(image(a).astype('f')/255,image(b)>=128,device='cpu')[0])
memo={}
checkpoint=cache/'package_pair_ocf.json'
if checkpoint.exists(): memo=json.loads(checkpoint.read_text())
def pair_key(k): return k[0].hex()+k[1].hex()
todo=[k for k in comparisons if pair_key(k) not in memo]
with ThreadPoolExecutor(max_workers=4) as ex:
    for i in range(0,len(todo),128):
        batch=todo[i:i+128]
        memo.update({pair_key(k):v for k,v in zip(batch,ex.map(exact,batch))})
        checkpoint.write_text(json.dumps(memo))
def summary(g):
    n=g['n'];flips=g['flips']
    ocf=((n-flips)*100+sum(v*memo[pair_key(k)] for k,v in g['pairs'].items()))/n
    return dict(rows=n,flipped_rows=flips,flip_pct=100*flips/n,unique_shipped=len(g['old']),unique_new=len(g['new']),mean_pair_OCF_vs_shipped=ocf,max_frequency_shipped=g['old'].most_common(1)[0][1],max_frequency_new=g['new'].most_common(1)[0][1])
diff={str(k):summary(v) for k,v in groups.items()}
assert [diff[str((1,m))]['flipped_rows'] for m in (1,2)]==[76,300]
assert diff['(3, 0)']['flipped_rows']==0
report={'ALLOW_KAGGLE_SUBMIT':False,'uploaded':False,'parent_lb':46.94093,'parent_sha256':parent_sha,'task_diffs':{f'task{t}':summary(groups[t,0]) for t in (1,2,3)},'per_mouse':{f'task{t}/mice{m}':summary(groups[t,m]) for t in (1,2) for m in (1,2)},'zip_size_MB':(dest/'kaggle_submission.zip').stat().st_size/1e6,'sha256':sha(dest/'kaggle_submission.zip'),'verifier':vr,'official_sample_id_order_verified':True,'crisp_all_rows':True,'task3_raw_and_manifest_rows_identical':21984,'task2_distribution_min_requested':1800,'task2_distribution_gate_pass':all(len(groups[2,m]['new'])>=1800 for m in (1,2)),'verifier_note':'Check 12 reads historical exp03 Pareto results. Package-specific per-mouse distribution is checked separately.','decision':'HOLD for review','refit':{'training_sessions':[1,2,3,4],'repeats':4,'glyphs':2748,'beta_by_mouse':[0,.15],'gamma_krr':.96,'matcher_weight':.15,'matcher_epochs':10,'matcher_fitted_on':'CPU, all four source sessions, session5 unlabeled split-half unit weights p=.25','temperature':.17},'t1':{'temp_by_mouse':[.16,.12],'baseline_unique':[336,315],'baseline_changed_vs_exp79':[193,92],'flips':[76,300],'shipped_pixels_verified':2720}}
pre=json.loads((root/'runs/exp96_session_native/REPORT_exp96.json').read_text())['preflight']['T2_1']
report['task2_historical_cv']={k:pre[k] for k in ('mean_4f','base_mean_4f','delta','z_grouped','per_day')}
report['task2_historical_cv']['positive_cells']=sum(v['t21']>v['base'] for day in pre['per_day'].values() for v in day.values())
assert report['task2_historical_cv']['positive_cells']==8
report['manifest_note']='Every inherited manifest row was copied verbatim as CSV field values; adapter and parent manifest use different PNG encodings. All 30,200 raster checks and both original Task 3 payload checks passed.'
(runs/'VERIFY_exp100_safe_floor.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ('task_diffs','per_mouse','zip_size_MB','sha256','task2_distribution_gate_pass')}),flush=True)

