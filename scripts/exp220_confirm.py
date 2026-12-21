"""Freeze and audit one policy and a predeclared diagnostic ablation table."""
from scripts.exp216_calibration import *
from scripts.exp217_rank import rank
from scripts.exp219_fusion import fusion
from scripts.exp218_gray import read_rows,rowpath
def read(k):return json.loads((O/k).read_text())
def freeze():
    cfg={}
    for num in range(216,220):
        rep=read(f'exp{num}.json')
        cfg[str(num)]=dict(rule=read(f'freeze{num}.json'),passed=bool(rep['gate']),primary=rep['primary'])
    assert not cfg['216']['passed'] and not cfg['217']['passed']
    active=[k for k,v in cfg.items() if v['passed']]
    policy=dict(cfg=cfg,active=active,plan=sha(O/'plan220.md'),implementation=sha(Path(__file__)),NO_SUBMIT=True)
    dest=O/'freeze220.json'
    if dest.exists(): assert read('freeze220.json')==policy
    else:d.write(dest,policy)
    return policy
def make(block,dec):
    f,m,j=block
    cfg=dec['cfg']
    ref=get('outer','ref',block)
    a=rank(block,cfg['217']['rule'][str(f)])['rankCV']
    b=fusion(block,cfg['219']['rule'][str(f)])['conditionalW']
    t=cfg['216']['rule'][str(f)]['global']
    avg=pos(.5*(a+b))
    return dict(research=b if '219' in dec['active'] else ref,
                noGray=power(avg,t),withoutT=avg,withoutRank=power(b,t),withoutFusion=power(a,t),
                checkRank=a,checkFusion=b,checkTemp=power(ref,t))
def replay_gray(block,dec):
    f,m,j=block
    a=dec['cfg']['218']['rule'][str(f)]
    ix,x,y,old,elapsed=read_rows('outer',block)
    ok=(x[:,-2]>0)&((((x-a['center'])/a['scale'])@a['weight']+a['bias'])>0)
    return ix[ok]+N*j,y[ok]
def run():
    policy=freeze()
    print('active',policy['active'],flush=True)
    arms=['research','fullDiagnostic','noGray','withoutT','withoutRank','withoutFusion']
    checks={'checkRank':'rankCV','checkFusion':'conditionalW','checkTemp':'globalT'}
    audit={}
    with get_context('spawn').Pool(4) as pool:
        for f in range(2):
            u=d.util_t3(f)
            ids=e.load_fold_ids(f).seen
            s=scorer(f,pool)
            for m in mice:
                assembled={}
                gray=load('grayLearn',f,m)
                before=reference(f,m)
                chosen=[]
                for j in range(3):
                    block=(f,m,j)
                    vals=make(block,policy)
                    grayix,grayscore=replay_gray(block,policy)
                    np.testing.assert_allclose(gray['score'][grayix],grayscore,atol=.0001)
                    chosen.extend(grayix.tolist())
                    for name,p in vals.items():
                        pred=ids[(p@u.T).argmax(1)]
                        if name in checks:
                            np.testing.assert_array_equal(pred,load(checks[name],f,m)['pred'][j*N:(j+1)*N])
                        else:
                            assembled.setdefault(name,[]).append(dict(pred=pred,truth=ids,**metrics(p)))
                ix=np.array(sorted(chosen),int)
                np.testing.assert_array_equal(ix,np.flatnonzero(gray['pred']==-1))
                audit[f'{f}_{m}']=dict(gray=len(ix),replayed_binary=3*7224)
                binary={}
                for k,v in assembled.items():
                    y=cat(v)
                    y['score']=s(y['pred'],y['truth'])
                    binary[k]=y
                for k in arms:
                    val={n:v.copy() for n,v in binary['noGray' if k=='fullDiagnostic' else k].items()}
                    if k!='noGray' and (k!='research' or '218' in policy['active']):
                        val['score'][ix]=gray['score'][ix]
                        val['pred']=val['pred'].astype(int)
                        val['pred'][ix]=-1
                    if k=='research' and not policy['active']:
                        np.testing.assert_array_equal(val['pred'],before['pred'])
                        np.testing.assert_allclose(val['score'],before['score'],atol=1e-4)
                    dest=resultfile(k,f,m)
                    if dest.exists():
                        prior=load(k,f,m)
                        for field in val:np.testing.assert_array_equal(val[field],prior[field])
                    else:e.save(dest,**val)
                print('verified',f,m,flush=True)
    summarize(220,arms,'research')
    contrasts={}
    for f in range(2):
        joint=cat([load('fullDiagnostic',f,m) for m in mice])
        contrasts[str(f)]={}
        for k in arms[2:]:
            comparison=compare(joint,cat([load(k,f,m) for m in mice]))
            contrasts[str(f)][k]={a:comparison[a] for a in ('delta_mean','z','ci95')}
    d.write(O/'extra220.json',dict(verification=audit,active=policy['active'],full_minus_ablated=contrasts))
if __name__=='__main__':run()
