"""Unlabeled replication of cross-recording links in disjoint Task 1 repeats."""
import json
import numpy as np
from scripts.exp75_multiview import OUT,load_paths,read_recording,neural_features,whiten,pair_scores


def run():
    root=load_paths().official
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    views={4:[],20:[]}
    for m in ('mice1','mice2'):
        for j in range(1,5):
            blocks=[e for e in entries if e['mouse']==m and e['session']==f'session{j}']
            t=next(e for e in blocks if e['split']=='train')
            test=next(e for e in blocks if e.get('task')=='task1')
            train=neural_features(read_recording(root,t)[0])
            query=read_recording(root,test)[0]
            assert query.shape[:2]==(340,20)
            for repeats in views:
                views[repeats].append([whiten(train,neural_features(query[:,r:repeats:4])) for r in range(4)])
    report={}
    for n,blocks in views.items():
        found=replicated=0
        for i in range(len(blocks)):
            for j in range(i):
                scores=[pair_scores(blocks[i][r],blocks[j][r]) for r in range(4)]
                a=np.arange(340)
                b=scores[0].argmax(1)
                ok=np.ones(len(a),dtype=bool)
                for r,s in enumerate(scores):
                    ok &= (s.argmax(1)==b)&(s.argmax(0)[b]==a)
                    if r==1:found+=int(ok.sum())
                replicated+=int(ok.sum())
        report[n]=dict(discovered=found,replicated=replicated,
                       fraction=replicated/max(1,found),block_pairs=28)
    (OUT/'test_stability.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':run()
