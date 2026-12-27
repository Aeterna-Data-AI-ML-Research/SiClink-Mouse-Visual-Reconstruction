import subprocess, re
P = '/Users/mz/.venvs/siclink/bin/python'
C = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2'
new = ['../exp259_overnight/newpass.py', 'mice2', '-']
for h in ('h0a+h1a,hr0a+hr1a', 'h8a+h8b,hr8a+hr8b', 'h0a+h1a,hr0a+hr1a,h8a+h8b,hr8a+hr8b'):
    o = subprocess.run([P, '-B', *new, f'halves={h}', 'a=auto', 'bias=0'] + (['save=t5'] if h.count(',') == 3 else []), cwd=C, capture_output=True, text=True).stdout
    r = [(-float(re.search(r'log2 (-[\d.]+)', l)[1]), l[:60]) for l in o.splitlines() if 'log2 -' in l]
    print(h, sorted(r)[:2], flush=True)
    if h.count(',') == 3:
        print('\n'.join(l[:220] for l in o.splitlines()[-2:]))
for f in ('t2', 't5'):
    o = subprocess.run([P, '-B', 'assign4.py', 'mice2', 'cf0P,crfP,cf2P,crf2P,gf0,grf,k8f,k9f', 'reh=p2', f'free={f}'], cwd=C, capture_output=True, text=True).stdout
    print('free =', f, [l[:210] for l in o.splitlines() if l.startswith('mice2')][-1:], flush=True)
