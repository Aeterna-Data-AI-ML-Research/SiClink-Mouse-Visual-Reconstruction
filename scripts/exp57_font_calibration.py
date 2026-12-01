"""Fit a source-only edge-pixel correction to the baseline's glyph renderer."""
import json
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts.exp56_render_transfer import OUT as PRIOR,tile,gray,sources
from scripts.supervise_exp32 import RUNS,launch,wait_path
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp57_font_calibration'
def render_input(codes):
    path=OUT/'source_gray.npz'
    if path.exists():
        with np.load(path) as z:return z['gray'],z['shape']
    allx=[];dims=[]
    for c in codes:
        glyph=tile(chr(c),51.125,16)
        allx.append(gray(glyph,16));dims.append(glyph.size)
    pixels=np.stack(allx).astype('f')
    np.savez_compressed(path,gray=pixels,shape=dims)
    return pixels,np.array(dims)
def inputs(img,dims):
    # Only edge pixels can change. Solid ink and clear background remain exact.
    y,x=np.nonzero((img>28)&(img<230))
    parts=[img[(y+dy).clip(0,63),(x+dx).clip(0,63)]/255 for dy in (-1,0,1) for dx in (-1,0,1)]
    for scale in (.8,1.6):
        low=gaussian_filter(img,scale)
        parts.extend([low[y,x]/255,(low[y,np.minimum(x+1,63)]-low[y,np.maximum(x-1,0)])/255,
                     (low[np.minimum(y+1,63),x]-low[np.maximum(y-1,0),x])/255])
    parts.extend([x/64,y/64,*[np.full(len(x),v) for v in (dims[0]/1024,dims[1]/1024,
                 dims[0]%16/16,dims[1]%16/16,(dims[0]%32)/32,(dims[1]%32)/32,img.mean()/255)]])
    return y,x,np.column_stack(parts).astype('f')
def calibrated(graybank,dims,pix,ids,u):
    train=[];labels=[]
    for i in ids:
        y,x,data=inputs(graybank[i],dims[i])
        train.append(data);labels.append(pix[i,y,x]>0)
    model=HistGradientBoostingClassifier(max_iter=95,max_leaf_nodes=23,min_samples_leaf=100,
                 l2_regularization=5.,random_state=57,early_stopping=False)
    model.fit(np.concatenate(train),np.concatenate(labels))
    output=[]
    for i in u:
        img=graybank[i]
        pred=img>=127.5
        y,x,data=inputs(img,dims[i])
        pred[y,x]=model.predict(data)
        output.append(pred.astype('B')*255)
    return np.stack(output)
def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    code=np.load(PRIOR/'mapping.npz')['code']
    assert len(np.unique(code))==len(code)==2748
    gr,dims=render_input(code)
    if f<4:u=make_fold_splits(img,seed=0)[f].unseen_targets
    else:u=sources(img)[f-4]
    ids=np.setdiff1d(np.arange(len(pix)),u)
    assert (len(ids),len(u))==(2408,340)
    original=((gr[u]>=127.5)*255).astype('B')
    fixed=calibrated(gr,dims,pix,ids,u)
    bank=np.concatenate([pix,original,fixed])
    with np.load(PRIOR/'rendered.npz') as z:
        if f>=4:np.testing.assert_array_equal(original,z['published'][(f-4)*340:(f-3)*340])
    memo=ExactPairOCFMemo(OUT/f'pairs_f{f}.npz')
    orig=len(pix)+np.arange(340);new=orig+340
    score_perfect=[eval_ocf_closed_bank(ii,u,bank,memo,n_workers=5) for ii in (orig,new)]
    results=[]
    for mi,mouse in enumerate(('mice1','mice2')):
        if f<4:
            with np.load(RUNS/'exp44_unseen_utility'/f't0.22_f{f}_{mouse}.npz') as z:
                truth=z['truth'];lookup=np.full(len(pix),-1);lookup[u]=np.arange(340);sel=lookup[z['pred']]
        else:
            with np.load(PRIOR/f'published_f{f}_{mouse}.npz') as z:
                truth=z['truth'];sel=z['pred']
        assert len(truth)%340==0 and sel.min()>=0
        aa=[eval_ocf_closed_bank(ii[sel],truth,bank,memo,n_workers=5) for ii in (orig,new)]
        seq=np.argsort(truth.reshape(-1,340),axis=1)
        base,pred=[np.take_along_axis(s.reshape(-1,340),seq,axis=1).mean(0) for s in aa]
        results.append((pred,base))
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz',scores=pred,base=base,truth=truth,pred=sel)
    a,b=np.mean(results,axis=0)
    (OUT/f'f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),
        correct_render_ocf=[float(x.mean()) for x in score_perfect],different_images=int(np.any(fixed!=original,axis=(1,2)).sum()),
        source_pixel_mismatch=[float(np.mean(v!=pix[u])) for v in (original,fixed)],
        **paired_sample_bootstrap_z(a,b,seed=57)),indent=2))
def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('At unchanged decoded identity, learn to binarize edges of the supersampled 51.125-pixel glyph more accurately using source glyphs and grayscale, boundary, and extent descriptors. Gradient boosted trees, no validation-label calibration. Both official 340-glyph discovery folds are scored fully using the saved selected glyphs; require at least +0.40 OCF on each to advance. Reserve folds then check the same rule. Fresh groups use end-to-end decoder choices from rendered candidates.\n')
    for f in range(6):
        if f>=4 and not wait_path(PRIOR/f'published_f{f}.json'):return
        if not launch(['scripts/exp57_font_calibration.py',str(f)],OUT/f'f{f}.log'):return
        if f==1 and min(json.loads((OUT/f'f{i}.json').read_text())['delta_mean'] for i in (0,1))<.40:break
        if f>=2 and json.loads((OUT/f'f{f}.json').read_text())['delta_mean']<=0:break
    (OUT/'finished').touch()
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:main()
