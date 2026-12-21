"""Verify every sampled grayscale action against actual PNG bytes and official OCF."""
from scripts.exp218_gray import *
def run():
    bank=np.load(e.paths.official/'train/pictures.npz')['images']
    binary=(bank>=128).astype('B')*255
    r=json.loads((O/'gray_details.json').read_text())
    out={}
    for f in (0,1):
        rows1=[v for v in r if v['f']==f]
        d0=np.array([v['delta'] for v in rows1])
        accepted=np.array([v['keep'] for v in rows1])
        pool=np.flatnonzero([v['mc']>0 for v in rows1])
        rng=np.random.default_rng(218731)
        mc=[d0[rng.choice(pool,accepted.sum(),replace=False)].sum()/14448 for _ in range(2000)]
        flips={}
        for m in mice:
            y=reference(f,m)
            baseline=binary[y['pred']]
            for arm in ['grayMC','grayLearn']:
                v=load(arm,f,m)
                sel=np.flatnonzero(v['pred']==-1)
                assert len(sel)==sum(z['m']==m and (z['keep'] if arm=='grayLearn' else z['mc']>0) for z in rows1)
                gray=np.stack([np.load(rowpath('outer',(f,m,int(i//N)),int(i%N)))['gray'] for i in sel])
                assert ((gray>0)&(gray<255)).any((1,2)).all()
                assert (gray!=baseline[sel]).any((1,2)).all()
                assert (gray!=binary[y['truth'][sel]]).any((1,2)).all()
                scores=px.eval_ocf_uint8(gray,bank[y['truth'][sel]])
                np.testing.assert_allclose(scores,v['score'][sel],atol=.0001)
                unchanged=np.setdiff1d(np.arange(7224),sel)
                np.testing.assert_array_equal(y['pred'][unchanged],v['pred'][unchanged])
                np.testing.assert_array_equal(y['score'][unchanged],v['score'][unchanged])
                flips[m+arm]=len(sel)
        out[f]=dict(verified_flips=flips,exact_accepted=0,mc_matched_95=np.quantile(mc,[.025,.975]).tolist(),accepted_q05_q25_median=np.quantile(d0[accepted],[.05,.25,.50]).tolist())
    d.write(O/'pixelcheck218.json',out)
if __name__=='__main__':run()
