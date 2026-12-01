"""Identify official training glyphs and validate the published Task 1 bitmap renderer."""
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter
from scripts.supervise_exp32 import ROOT,RUNS,launch
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp56_render_transfer'
FONT=ROOT/'.cache_tmp/fonts/NotoSansSC-Regular.otf'
@lru_cache(maxsize=64)
def font(size):
    return ImageFont.truetype(str(FONT),size)
def tile(ch,size,ss):
    ft=font(round(ss*size))
    box=ft.getbbox(ch)
    img=Image.new('L',(max(1,box[2]-box[0]),max(1,box[3]-box[1])))
    ImageDraw.Draw(img).text((-box[0],-box[1]),ch,fill=255,font=ft)
    bbox=img.getbbox()
    return img.crop(bbox) if bbox else img
def gray(g,ss,dx=0,dy=0):
    n=64*ss
    can=Image.new('L',(n,n))
    can.paste(g,((n-g.width)//2+dx,(n-g.height)//2+dy))
    return np.asarray(can).reshape(64,ss,64,ss).mean((1,3),dtype=np.float32)
def feature(x):
    x=x.reshape(len(x),16,4,16,4).mean((2,4)).reshape(len(x),-1).astype('f')
    x-=x.mean(1,keepdims=True)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-5)
    return x
def recover(img):
    path=OUT/'mapping.npz'
    if path.exists():
        with np.load(path) as z:return z['code'],z['similarity']
    from fontTools.ttLib import TTFont
    ft=TTFont(str(FONT))
    codes=np.array([c for c in sorted(ft.getBestCmap()) if 0x3400<=c<=0x9fff or 0xf900<=c<=0xfaff])
    ft.close()
    fs=[]
    for start in range(0,len(codes),256):
        batch=[gray(tile(chr(c),51,2),2) for c in codes[start:start+256]]
        fs.append(feature(np.stack(batch)))
    similarity=feature(img)@np.concatenate(fs).T
    pos=similarity.argmax(1);sim=similarity[np.arange(len(img)),pos]
    np.savez_compressed(path,code=codes[pos],similarity=sim)
    return codes[pos],sim
def sources(img):
    folds=make_fold_splits(img,seed=0)
    pool=np.setdiff1d(np.arange(len(img)),np.concatenate([s.unseen_targets for s in folds]))
    rand=np.random.default_rng(3205).permutation(pool)
    return [rand[680:1020],rand[1020:1360]]
def best_render(img,codes,groups):
    # A source-only image fit, disjoint from both complete 340-glyph validation banks.
    train=np.setdiff1d(np.arange(len(img)),np.concatenate(groups))
    ids=np.random.default_rng(56).choice(train,size=128,replace=False)
    scores={}
    for size in (50.875,51.,51.125,51.25,51.375):
        cut=[tile(chr(codes[i]),size,16) for i in ids]
        for dx,dy in ((0,0),(-2,0),(2,0),(0,-2),(0,2),(-2,-2),(2,2),(-2,2),(2,-2)):
            graybank=np.stack([gray(g,16,dx,dy) for g in cut])
            for threshold in (112,120,127.5,136,144):
                mismatch=np.mean((graybank>=threshold)!=(img[ids]>=128))
                scores[size,dx,dy,threshold]=float(mismatch)
    selected=min(scores,key=scores.get)
    baseline=(51.125,0,0,127.5)
    (OUT/'renderer.json').write_text(json.dumps(dict(selection=list(selected),train_pixel_error=scores[selected],
        original_pixel_error=scores[baseline],source_count=len(ids)),indent=2))
    return selected
def render_pictures(img,codes,groups,setting):
    ids=np.concatenate(groups)
    result={}
    for name,(size,dx,dy,th) in [('published',(51.125,0,0,127.5)),('alternative',setting)]:
        values=[((gray(tile(chr(codes[i]),size,16),16,dx,dy)>=th)*255).astype('B') for i in ids]
        result[name]=np.stack(values)
    np.savez_compressed(OUT/'rendered.npz',ids=ids,**result)
def prep(attachment):
    out=OUT
    img=np.load(load_paths().official/'train/pictures.npz')['images']
    from scripts.exp32_task1_agreement import candidates
    original=(candidates(attachment)*255).astype('B')
    chars=re.search('^CAND_CHARS = "(.+)"',attachment.read_text(),re.M)[1]
    reproduced=np.stack([((gray(tile(c,51.125,16),16)>=127.5)*255).astype('B') for c in chars])
    different=np.count_nonzero(reproduced!=original,axis=(1,2))
    (OUT/'font_parity.json').write_text(json.dumps(dict(rows=len(chars),different_images=int((different>0).sum()),different_pixels=int(different.sum())),indent=2))
    assert not different.any()
    codes,similarity=recover(img);groups=sources(img)
    print('coarse mapping',len(np.unique(codes)),float(similarity.min()),flush=True)
    best=best_render(img,codes,groups)
    render_pictures(img,codes,groups,best)
    with np.load(OUT/'rendered.npz') as z:
        ids=z['ids'];pred=z['published']>0;truth=img[ids]>=128
        overlap=(pred&truth).sum((1,2))/np.maximum((pred|truth).sum((1,2)),1)
        details=dict(median_iou=float(np.median(overlap)),minimum_iou=float(overlap.min()),n_below_90=int((overlap<.9).sum()))
    details['verified_low_overlap']=[]
    for which in np.flatnonzero(overlap<.90):
        from fontTools.ttLib import TTFont
        ft=TTFont(str(FONT))
        universe=np.array([c for c in sorted(ft.getBestCmap()) if 0x3400<=c<=0x9fff or 0xf900<=c<=0xfaff])
        ft.close()
        feat=feature(img[ids[which]:ids[which]+1])[0]
        coarse=[]
        for start in range(0,len(universe),256):
            graybank=np.stack([gray(tile(chr(c),51,2),2) for c in universe[start:start+256]])
            coarse.extend(feature(graybank)@feat)
        rivals=universe[np.argsort(coarse)[-12:]]
        mask=truth[which]
        ranked=[]
        for c in rivals:
            image=gray(tile(chr(c),51.125,16),16)>=127.5
            ranked.append((float((image&mask).sum()/(image|mask).sum()),int(c)))
        ranked.sort(reverse=True)
        assert ranked[0][1]==codes[ids[which]] and ranked[0][0]-ranked[1][0]>.05,ranked
        details['verified_low_overlap'].append(dict(id=int(ids[which]),best=ranked[0],next=ranked[1]))
    details['identity_check_passed']=True
    (OUT/'mapping_quality.json').write_text(json.dumps(details,indent=2))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]=='prepare':prep(Path(sys.argv[2]))
    else:
        (OUT/'NOTES.md').write_text('Use the existing Noto Sans CJK SC Regular (SIL Open Font License 1.1) matching the 39.449 notebook. Reproduce all 340 embedded candidate images byte for byte. Identify labeled training glyphs using coarse nearest font images. Fit a size, subpixel offset and ink threshold on 128 source glyphs disjoint from both complete 340-glyph assessment sets. Verify all 680 mappings against their original training glyphs, then score the published and fitted renderers on full groups. This is a font-transfer stress test.\n')
        launch(['scripts/exp56_render_transfer.py','prepare',sys.argv[1]],OUT/'prepare.log')
