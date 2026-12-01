import json
import numpy as np
from scripts.exp40_expected_utility import utility
from scripts.supervise_exp32 import RUNS
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def main():
    pix=np.load(load_paths().official/'train/pictures.npz')['images']
    folds=make_fold_splits(pix,seed=0)
    binary=((pix>=128)*255).astype('B')
    for f,ids in [('full',np.arange(len(pix)))]+[(i,folds[i].seen_targets) for i in (2,3,0,1)]:
        utility(binary,ids,f,RUNS/'exp40_expected_utility',export=True)
        print('exported',f,flush=True)


if __name__=='__main__':
    main()
