"""EXP256: name unknown trials from their place in the recovered order.  usage: passdec.py vec_tag iterations save [key=value ...]
hide=.2: repeat 3 of 20% of the characters is hidden in every recording (its spikes are removed from the solver) and decoded like a Task 3 trial.
Scores: order alone, decoder alone (post_f_all3, trained on repeats 0-2), both together. Every hidden trial is judged against all 2,748 characters."""
import sys, time, numpy as np, torch
from passchain import Chain, load, G, P, OUT, dev
T3 = OUT.parent / 'exp252_neuroclip_t3'
def hide(x, frac, seed):
    g = np.random.default_rng(seed).permutation(G)[:int(frac * G)]; h = torch.as_tensor(np.sort(g), device=dev); i = 4 * h + 3
    x['h'] = dict(true=h, a=x['a'][i].clone(), b=x['b'][i].clone(), u=x['u'][i].clone(), v=x['v'][i].clone(), ll=x['ll'][h, 3].clone())
    for k in 'abuv': x[k][i] = 0
    x['ll'][h, 3] = 0; x['neutral'] = torch.zeros(G, device=dev); x['neutral'][h] = 1
def decode(S, x, t):
    """log-likelihood [trial, character] of unknown trials t, from predecessor, successor and drift"""
    n = len(t['a']); N4 = 4 * G; post = x['post']; free = 1 - post.sum(1) + (post[:, 3] * x['neutral'][:, None] if 'neutral' in x else 0)  # [G, pass]: no known trial there
    own = S.links()  # [pass, G, G]
    Ea = (x['a'][:N4] @ t['b'].T + x['u'][:N4, None] + t['v']).clamp(-20, 14).exp().reshape(G, 4, n)          # known trial -> t
    Eb = (t['a'] @ x['b'][:N4].T + t['u'][:, None] + x['v'][:N4]).clamp(-20, 14).exp().reshape(n, G, 4)       # t -> known trial
    pr = torch.softmax(t['ll'], 1); out = torch.zeros(n, G, device=dev)
    for p in range(P):
        A = (Ea * x['F'][:, :, p, None]).sum(1) + (1 - x['F'][:, :, p].sum(1))[:, None]; B = (Eb * x['B'][:, :, p]).sum(2) + 1 - x['B'][:, :, p].sum(1)
        Q = own[p]; pre = A.T @ Q + (1 - Q.sum(0)).clamp_min(0); suc = B @ Q.T + (1 - Q.sum(1)).clamp_min(0); out += pr[:, p, None] * free[:, p].clamp_min(1e-4) * pre * suc
    return torch.log(out + 1e-12)
def acc(L, t): return float((L.argmax(1) == t).float().mean()), float((torch.log_softmax(L, 1)[torch.arange(len(t), device=dev), t]).mean() / np.log(2) + np.log2(G))
if __name__ == '__main__':
    tag, iters, save = sys.argv[1], int(sys.argv[2]), sys.argv[3]; opt = dict(a.split('=') for a in sys.argv[4:]); t0 = time.time(); torch.manual_seed(0); R = []
    for m in (1, 2):
        for j in range(1, 5):
            x = load(tag, f'mice{m}_{j}', float(opt.get('pw', 1)), opt.get('ctl', '')); hide(x, float(opt.get('hide', .2)), 10 * m + j); D = np.load(T3 / f'post_f_all3_mice{m}_{j-1}.npy', mmap_mode='r')[x['h']['true'].cpu().numpy()].astype('f4'); x['h']['em'] = torch.log(torch.as_tensor(D, device=dev) + 1e-7); R.append(x)
    S = Chain(R)
    for it in range(1, iters + 1):
        S.step(float(opt.get('damp', .4)))
        if it in (1, 3, 6, 10, 15, 20, 30, 40) or it == iters:
            S.report(it, t0); o = []
            for x in R: L = decode(S, x, x['h']); h = x['h']; o.append([*acc(L, h['true']), *acc(h['em'], h['true']), *acc(L + h['em'], h['true'])])
            o = np.array(o); print(f'     hidden trials named right: order {100*o[:,0].mean():.1f}% ({o[:,1].mean():.2f} bits) | decoder {100*o[:,2].mean():.1f}% ({o[:,3].mean():.2f}) | both {100*o[:,4].mean():.1f}% ({o[:,5].mean():.2f}) | both, by recording {np.round(100*o[:,4],1)}', flush=True)
