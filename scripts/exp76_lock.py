"""Freeze a corroborated session-adaptation candidate against the exp70 package."""
import sys
import base64,csv,hashlib,io,json,zipfile,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scripts.exp73_t2 import (OUT,RUNS,load_paths,read_recording,prepare_stimuli,time_bank,
    score_time,time_components,view,posterior,add_evidence,transfer,prior)
from siclink.paths import ALLOW_KAGGLE_SUBMIT
from sources.kaggle_submission_adapter.convert_to_kaggle import convert


from scripts.exp76_t2 import OUT,evidence,torch


def lock():
    torch.set_num_threads(4)
    arm='t2'
    assert ALLOW_KAGGLE_SUBMIT is False
    rows=[json.loads((OUT/f'{arm}_f{f}.json').read_text()) for f in range(4)]
    assert np.mean([v['delta_mean'] for v in rows])>0
    confirmed=all(v['delta_mean']>0 for v in rows)
    champion=json.loads((RUNS/'autoresearch/CHAMPION.json').read_text())
    incumbent=json.loads((RUNS/'exp70_union_reranker/promotion_gate.json').read_text())
    gate=[]
    for f,(old,update) in enumerate(zip(incumbent,rows)):
        ref=[max([champion['floors'][f'fold{f}'][task]]+
                 [s[f'fold{f}'] or s['ocf_2fold'] for k,s in champion['slots'].items() if k.startswith(task+'/')])
             for task in ('S1','S2','S3')]
        scores=[old['scores'][0],update['ocf'],old['scores'][2]]
        delta=np.mean(scores)-max(np.mean(ref),champion['equal_mean_2fold'])
        z=delta/((100/np.sqrt(339)+200/np.sqrt(2407))/3)
        assert min(np.subtract(scores,ref))>=0 and delta>=.30 and z>=2.5
        gate.append(dict(fold=f,gain_lower=delta,z_lower=z))
    parent=RUNS.parent/'submissions/exp73_session_adaptation'
    dest=parent.parent/('exp76_supervised_match'+('' if confirmed else '_research'))
    assert not dest.exists()
    root=load_paths().official
    catalog=json.loads((root/'catalog.json').read_text())['blocks']
    pix=((np.load(root/'train/pictures.npz')['images']>=128)*255).astype('B')
    # Only the known-image kernel enters Task 2; include the release candidate bank for exact parity.
    import ast,zlib
    cell=json.loads((RUNS.parent/'notebooks/exp32_latency_reconstruction.ipynb').read_text())['cells'][18]
    literal=''.join(cell['source']).splitlines()[0].split('=',1)[1].strip()
    candidates=np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(ast.literal_eval(literal))),dtype='B')).reshape(340,64,64)*255
    kernel,_=prepare_stimuli(pix,candidates)
    u=np.load(RUNS/'exp40_expected_utility/utility_ffull.npy',mmap_mode='r')
    predictions={}
    with zipfile.ZipFile(parent/'submission.zip') as old:
        for mouse in ('mice1','mice2'):
            blocks=sorted([b for b in catalog if b['split']=='train' and b['mouse']==mouse],key=lambda b:b['session'])
            train=[read_recording(root,b)[0] for b in blocks]
            assert len(train)==4 and all(x.shape[:2]==(2748,4) for x in train)
            profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
            fit,days=zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
            trial,ids=read_recording(root,next(b for b in catalog if b.get('task')=='task2' and b['mouse']==mouse))
            assert trial.shape[:2]==(2748,4)
            q,y=time_bank(trial,np.mean(profiles,0))
            logits=evidence(fit,days,q,y,kernel,train,trial,pix,760+int(mouse[-1])-1)
            control,pred=[(posterior(l,.2)@u.T).argmax(1) for l in logits]
            for key,a,b in zip(ids.astype(str),control,pred):
                with Image.open(io.BytesIO(old.read(f'task2/{key}.png'))) as image:
                    np.testing.assert_array_equal(image,pix[a])
                predictions[key]=b
        assert len(predictions)==5496
        with tempfile.TemporaryDirectory(dir=parent.parent) as folder:
            folder=Path(folder)
            with zipfile.ZipFile(folder/'submission.zip','x',zipfile.ZIP_DEFLATED) as raw:
                for name in old.namelist():
                    if name.startswith('task2/'):
                        buf=io.BytesIO()
                        Image.fromarray(pix[predictions[Path(name).stem]]).save(buf,'PNG')
                        raw.writestr(name,buf.getvalue())
                    else:
                        raw.writestr(name,old.read(name))
            archive=folder/'kaggle_submission.zip'
            assert convert(folder/'submission.zip',archive)==30200
            def payload(path):
                with zipfile.ZipFile(path) as z:
                    return {r['sample_id']:r['prediction'] for r in csv.DictReader(io.TextIOWrapper(z.open('submission.csv')))}
            before,after=payload(parent/archive.name),payload(archive)
            assert len(before)==30200 and before.keys()==after.keys()
            for key,value in after.items():
                if key not in predictions:
                    assert value==before[key]
                else:
                    with Image.open(io.BytesIO(base64.b64decode(value))) as image:
                        np.testing.assert_array_equal(image,pix[predictions[key]])
            sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
            info=dict(version=dest.name,sha256=sha(archive),parent_sha256=sha(parent/archive.name),
                      research_only=not confirmed,recipe=arm,task2_cv=rows,promotion_gate=gate,changed_task2=sum(v!=before[k] for k,v in after.items()),rows=30200,
                      uploaded=False,implementation={s:sha(RUNS.parent/'scripts'/s) for s in ('exp73_t2.py','exp74_t2.py','exp76_match.py','exp76_t2.py','exp76_lock.py')})
            (folder/'LOCK.json').write_text(json.dumps(info,indent=2))
            folder.rename(dest)


if __name__=='__main__':lock()
