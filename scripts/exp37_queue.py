import json
import numpy as np
from scripts.exp37_stroke_strength import contour_energy,render
from scripts.supervise_exp32 import RUNS,launch
from siclink.paths import load_paths


def main():
    demo=np.load(load_paths().demo/'train/pictures.npz')['images']
    e=contour_energy(demo)
    x=render(np.eye(len(demo)),.2,np.arange(len(demo)),e,e,demo)
    assert x.dtype==np.uint8 and x.shape==demo.shape
    out=RUNS/'exp37_stroke_strength'
    tasks=['t2','t3']
    for f in range(4):
        if f==2:
            tasks=[t for t in tasks if all(json.loads((out/f'{t}_f{i}.json').read_text())['delta_mean']>=.3 for i in (0,1))]
            (out/'qualified.json').write_text(json.dumps(tasks))
            if not tasks:
                break
        if not launch(['scripts/exp37_stroke_strength.py','--fold',str(f),'--tasks',*tasks],out/f'f{f}.log'):
            return
    (out/'finished').touch()


if __name__=='__main__':
    main()
