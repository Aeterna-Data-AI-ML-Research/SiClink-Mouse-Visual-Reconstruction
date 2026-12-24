"""Isolate pooling geometry from fitted simplex weights."""
from scripts.exp216_calibration import *
def fixed(b,config):
    a,p,q=[get('outer',k,b) for k in ('ship','five','ten')]
    return dict(arithmetic=pos(.5*a+.25*p+.25*q))
def curve(y):
    pairs=[]
    for ix in np.array_split(np.argsort(y['conf']),20):
        pairs.append([round(float(y['conf'][ix].mean()),6),round(float((y['rank'][ix]==1).mean()),6)])
    return dict(curve=pairs,ece=float(np.mean([abs(a-b) for a,b in pairs])))
def run():
    evaluate('219b',['arithmetic'],'arithmetic',lambda f:dict(weights=[.5,.25,.25]),fixed)
    out={}
    for f in range(2):
        key=str(f)
        arms=['arithmetic','globalW','mouseW','conditionalW']
        data={k:cat([load(k,f,m) for m in mice]) for k in arms}
        data['exp215']=cat([reference(f,m) for m in mice])
        out[key]=dict(reliability={k:curve(v) for k,v in data.items()},
             vs_arithmetic={k:compare(data[k],data['arithmetic']) for k in arms[1:]})
    d.write(O/'extra219b.json',out)
if __name__=='__main__':run()
