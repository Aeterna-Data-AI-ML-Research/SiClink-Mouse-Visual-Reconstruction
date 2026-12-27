"""all sorts and programs of mixdiag.py again, with the mean of the block taken out (a separate test block has its own mean, see t1floor2.py), and with one free gain for the block as well. Diagnosis only."""
import sys; m=sys.argv[1]; H='/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp262_new/'; sys.path[:0]=[H,H+'../exp260_task4','/tmp/siclink262/gmod']
args=['programs:_pg:programs','poolpg2:_pg2:programs2','poolpg3:_pg3:programs3','poolpg4:_pg4:programs4','poolpg5:_pg5:programs5','poolgm:_gm:programsG','poolgh:_gh:programsH']; args[0]='poolpg:_pg:programs'; sys.argv=['mixdiag.py',m]+args
src=open(H+'mixdiag.py').read(); src=src[:src.index('K = list(G); S =')]; exec(src)
j=np.flatnonzero(lab==1)[:0]
def mm(a,b,s): k=lambda x,y:sum(np.exp(-sq(x,y)/(f*s)) for f in (.25,.5,1.,2.))/4; return 1e3*(off(k(a,a))+off(k(b,b))-2*k(a,b).mean())
q=q-np.load(f'/tmp/siclink262/gmod/s6_{m}.npy'); qc=q-q.mean(0); sp=qc.var(0).sum()-300; out=[]
for n,x in G.items():
    x=np.asarray(x)[:1500]; xc=x-x.mean(0); g=np.sqrt(max(sp,1)/xc.var(0).sum()); a=mm(q,x+no(len(x)),s0); b=mm(qc,xc+no(len(x)),s0); c=mm(qc,g*xc+no(len(x)),s0); sh=((q.mean(0)-x.mean(0))**2).sum(); out.append((c,b,a,sh,g,n,len(x)))
print(f'{m}: spread of the block beyond noise {sp:.1f}; {len(out)} sorts and programs'); 
print('  with the estimated shift taken out, best and reference:'); [print(f'    {a:5.1f}  {n}') for c,b,a,sh,g,n,k in sorted(out,key=lambda t:t[2])[:14]]; print('   ',' | '.join(f'{n} {a:.1f}' for c,b,a,sh,g,n,k in out if n in ('chars same strokes','font','rare','strokes','strokes out','framed','halves','GlyphWiki','G generated light','H two strokes added light','H plain light','24 families'))); sys.exit()
print('  best with mean and gain free:'); [print(f'    {c:5.1f} (mean only {b:5.1f}, gain {g:.2f})  {n}  [{k}]') for c,b,a,sh,g,n,k in sorted(out)[:12]]
print('  reference:'); [print(f'    {b:5.1f} free gain {c:5.1f} (as it is {a:5.1f}, gain {g:.2f})  {n}') for c,b,a,sh,g,n,k in out if n in ('chars same strokes','font','rare','strokes','strokes out','framed','halves','GlyphWiki')]
