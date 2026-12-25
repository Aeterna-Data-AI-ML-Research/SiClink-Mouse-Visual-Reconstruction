import numpy as np,sys,os
R='/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'; O=os.path.dirname(os.path.abspath(__file__))+'/'
NU={'mice1':134,'mice2':78}
def go(split,m,s):
    z=np.load(f'{R}{split}/{m}/session{s}.npz'); tp=z['trial_ptr']; n=len(tp)-1; nu=NU[m]
    tri=np.repeat(np.arange(n),np.diff(tp)); b=z['spike_samples']//150   # 5 ms bins, 50 bins
    C=np.bincount((tri*nu+z['unit_index'])*50+b,minlength=n*nu*50).reshape(n,nu,50); assert C.max()<256
    d=dict(C=C.astype(np.uint8),gp=z['group_ptr'],ids=z['sample_ids'])
    if 'target' in z.files: d['y']=z['target']
    np.savez(O+f'{split.replace("/","_")}_{m}_{s}.npz',**d)
if __name__=='__main__':
    for a in sys.argv[1:]:
        sp,m,s=a.split(':'); go(sp,m,s); print(a,flush=True)
