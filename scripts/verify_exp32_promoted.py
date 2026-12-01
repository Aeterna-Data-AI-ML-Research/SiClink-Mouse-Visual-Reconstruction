"""Run the release decoder against every pixel of independently saved full-fold predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.exp32_promoted import read_recording,prepare_stimuli,predict_recordings
from scripts.supervise_exp32 import HOME_RUN,RUNS
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def check(fold,release=None,with_utility=False,latest=False):
    paths=load_paths()
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pixels=((pics>=128)*255).astype('B')
    s=make_fold_splits(pics,seed=0)[fold]
    ids,unknown=s.seen_targets,s.unseen_targets
    assert (len(unknown),len(ids),3*len(ids))==(340,2408,7224)
    entries=json.loads((paths.official/'catalog.json').read_text())['blocks']
    decoder={'prepare_stimuli':prepare_stimuli,'predict_recordings':predict_recordings}
    if release is not None:
        decoder={}
        for cell in json.loads(Path(release).read_text())['cells']:
            if 'model' in cell.get('metadata',{}).get('tags',[]):
                exec(compile(''.join(cell['source']),str(release),'exec'),decoder)
    forest=None
    if with_utility:
        with np.load(RUNS/'exp40_expected_utility'/f'forest_f{fold}.npz',allow_pickle=False) as z:
            forest={k:z[k] for k in z.files}
    extra={}
    if latest:
        with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{fold}.npz') as z:
            extra['correction']=dict(z)
    kernel,atlas=decoder['prepare_stimuli'](pixels[ids],pixels[unknown],spatial=True,forest=forest,**extra)
    if with_utility:
        native=np.load(RUNS/'exp40_expected_utility'/f'utility_f{fold}.npy',mmap_mode='r')
        np.testing.assert_allclose(kernel['image_utility'],native,atol=1e-5,rtol=1e-6)
    counts={}
    root=RUNS/'exp32_challenger'
    for mi,mouse in enumerate(('mice1','mice2')):
        days=[*s.train_sessions,s.heldout_session]
        sessions=[read_recording(paths.official,next(e for e in entries if e['split']=='train' and
                  e['mouse']==mouse and e['session']==name))[0] for name in days]
        held=[]
        for si,x in enumerate(sessions[:3]):
            reorder=np.random.default_rng(3200+100*fold+10*mi+si).permutation(len(unknown))
            held.append(x[unknown[reorder]])
        a,b,c=decoder['predict_recordings']([x[ids,:3] for x in sessions[:3]],held,sessions[-1][ids],
                                 [x[ids,3:4] for x in sessions[:3]],kernel,atlas,pixels[unknown])
        for task,images in [('t1',np.concatenate(a)),('t2',b),('t3',np.concatenate(c))]:
            name=f'{task}_latency_combo_f{fold}'
            folder=root
            if task=='t1':
                folder=RUNS/'exp39_spatial_gaussian'
                name=f't1_spatial_latency_f{fold}'
            label=f'pred{mi}'
            if with_utility and task in ('t2','t3'):
                folder=RUNS/('exp40_expected_utility' if task=='t2' else 'exp40_fixed_t3')
                arm='sharp' if task=='t2' else 'fixed36'
                name=f'{task}_{arm}_f{fold}_{mouse}'
                label='pred'
            if latest and task=='t1':
                folder=RUNS/'exp44_unseen_utility'
                name=f't0.22_f{fold}_{mouse}'
                label='pred'
            if latest and task in ('t2','t3'):
                folder=RUNS/'exp50_reliable_time'
                arm='0.75' if task=='t2' else '0.35'
                name=f'{task}_{arm}_f{fold}_{mouse}'
                label='pred'
            bank=pixels
            if task=='t3' and not with_utility:
                meta=json.loads((root/(name+'.json')).read_text())[mi]
                part=root/f'latency_combo_bank_f{fold}_{meta["composite_bank"]}.npz'
                with np.load(part) as z:
                    bank=np.concatenate([pixels,np.unpackbits(z['packed'],axis=2)*255])
            with np.load(folder/(name+'.npz')) as z:
                reference=bank[z[label]]
            different=int(np.any(images!=reference,axis=(1,2)).sum())
            counts[f'{mouse}/{task}']=dict(rows=len(images),different=different)
            print(mouse,task,len(images),different,flush=True)
    (HOME_RUN/(('spectral' if latest else 'final' if with_utility else 'promoted')+f'_notebook_parity_f{fold}.json')).write_text(json.dumps(counts,indent=2))
    assert not any(v['different'] for v in counts.values()),counts


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--notebook',type=Path)
    p.add_argument('--utility',action='store_true')
    p.add_argument('--latest',action='store_true')
    a=p.parse_args()
    check(a.fold,a.notebook,a.utility,a.latest)
