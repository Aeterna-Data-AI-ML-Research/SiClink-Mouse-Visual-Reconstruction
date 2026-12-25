"""EXP257: is the agreement of the Task 1 follow tables between recordings a shared order, or only pairs of characters that look alike to the neurons?
(1) control tables without the true neighbours of any pass; (2) tail test: a shared order puts the agreement into few strong pairs, look-alike pairs spread it evenly."""
import sys; sys.argv = ['x']; exec(open('../exp257_t1_clean/t1order2.py').read().split("J = np.load(OUT / 'joint_t1.npz')")[0])
JJ = np.load(OUT / 'joint_t1.npz'); c = [5]
while len(c) < 340: c.append(int(JJ['j'][0][c[-1]]))
c = np.array(c); rnd = np.random.default_rng(0).permutation(G)[:340]; link = np.zeros((340, 340), bool); pos = {g: k for k, g in enumerate(c)}
for p in range(5):
    for g in c:
        for d in range(1, 4):      # up to three steps away, activity is slow
            h = g
            for _ in range(d): h = int(JJ['j'][p][h])
            if h in pos: link[pos[g], pos[h]] = link[pos[h], pos[g]] = True
Kc, Kr = [], []
for m, j in (('mice1', 1), ('mice1', 2), ('mice2', 1), ('mice2', 4)):
    a, b, _ = vec(m, j, dict(mice1='h2', mice2='r1')[m], 0)
    for q, L in ((c, Kc), (rnd, Kr)): L.append(table(*(x[(q[:, None] * 4 + np.arange(4)).ravel()] for x in (a, b)), 340, 4)[0])
print('neighbour pairs masked', link.mean().round(3)); co = lambda X, k: np.round(np.corrcoef([x[k] for x in X]), 3).tolist()
print('known order, all pairs     ', co(Kc, np.ones((340, 340), bool))); print('known order, neighbours out', co(Kc, ~link)); print('random characters           ', co(Kr, np.ones((340, 340), bool)))
def tail(X, a, b):
    x, y = X[a].ravel(), X[b].ravel(); x, y = (x - x.mean()) / x.std(), (y - y.mean()) / y.std(); r = (x * y).mean(); o = np.argsort(-x); return [round(float(y[o[:int(len(x) * f)]].mean() / (r * x[o[:int(len(x) * f)]].mean())), 2) for f in (.001, .003, .01, .03, .1)]
Ks = np.load(R1 / 't1order2.npz')['Ks']; print('strongest .1/.3/1/3/10% of pairs: agreement relative to an even spread (1 = even)'); print(' Task 1 m1-m1', tail(Ks, 0, 1), 'm1-m2', tail(Ks, 0, 4), 'm2-m2', tail(Ks, 4, 7)); print(' known order m1-m1', tail(Kc, 0, 1), 'm1-m2', tail(Kc, 0, 2), 'm2-m2', tail(Kc, 2, 3))
