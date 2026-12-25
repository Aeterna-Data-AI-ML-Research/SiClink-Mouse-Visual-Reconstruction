p='groups2.py'; s=open(p).read()
s=s.replace("lim = cap if float(Rm.amax(1).mean()) < .6 else 9.","c_ = float(Rm.amax(1).mean())\n            lim = cap if c_ < .35 else cap * 1.6 if c_ < .5 else cap * 2.5 if c_ < .7 else 9.",1)
s=s.replace("    wg, wi, wo = [float(q) for q in w]\n","    wg, wi, wo = [float(q) * float(opt.get('gain', 1)) for q in w]\n",1)
open(p,'w').write(s)
