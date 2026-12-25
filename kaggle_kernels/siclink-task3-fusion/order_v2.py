# %% [markdown]
# # SiClink: decoding with the recovered presentation order
#
# **Public leaderboard: 91.54** (December 24, 2026). Copy the notebook and press *Run all* to get the same `submission.csv` in about six minutes on CPU.
#
# **The idea.** The experimenters showed the characters in one fixed order, and that order was the same in every recording and for both mice.
# The released trials are shuffled, but brain activity does not stop when a trial ends: the first milliseconds of a trial still carry the end of the trial before it.
# Matching ends to beginnings, over ten recordings at once, recovers the order. Once the order is known, a test trial can be named by
# *where it fits*, not only by what its own 250 ms look like.
#
# | Part | Source | What happens here |
# |---|---|---|
# | Task 1 (2,720 images) | Ours: the order, and the 340 unseen characters found from the recordings | Every group of 20 trials gets its character |
# | Task 2 (5,496 images) | Ours: the order | Every group of four trials is placed in the order, which names its character |
# | Task 3 (21,984 images) | Ours: the order and our decoders | Every trial is matched to the one gap its character has left |
#
# **Rules.** The hosts answered the question about the order in the
# [forum](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/770969): inferring the presentation order
# *solely from the released neural recordings* is permitted. They [confirmed](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/772036) on December 24 that nothing but the spike recordings may be used for it, and that
# everything must be reproducible. That is what we do: the order comes from the spikes and the labels of the training trials. File order, sample ids and timestamps are not used.
# No prediction of another team is submitted or used as evidence, nothing was labelled by hand, and every image below comes from our own models.
#
# **What is precomputed.** The order, the networks and the decoders were computed on a Mac, because they take hours. This notebook loads their results
# (the order, and for each test sample the probability of each character), checks the order on the competition data, draws the images,
# and writes and verifies `submission.csv`. It runs on CPU without internet. The [input dataset](https://www.kaggle.com/datasets/moranzavdi/siclink-presentation-order-data) explains every file and holds the source code of the precomputed steps (`source_code.zip.bin`, a zip file).
#
# **Credits.** Two of our decoders use network architectures published with the v10 Open Solution by AlexBingo. Please upvote the original. Full credits are in section 8.
#
# ## Contents
# 1. Setup and inputs
# 2. Task 1: the unseen characters
# 3. The presentation order, and a check on the raw recordings
# 4. How a trial is named from its neighbours
# 5. Draw the images
# 6. Write and verify `submission.csv`
# 7. What worked and what did not
# 8. Credits and licences

# %% [markdown]
# ## 1. Setup and inputs

# %%
import base64, csv, hashlib, io, json, math, os, time, zipfile
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from torch import nn
from torch.nn import functional as F

T0 = time.time()
ROOTS = [Path(p) for p in os.environ.get("SICLINK_INPUT", "/kaggle/input").split(":")]
WORK = Path(os.environ.get("SICLINK_WORK", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)
N = 2748
MICE = ("mice1", "mice2")


def find(name, ok=lambda p: True):
    hits = [p for r in ROOTS for p in sorted(r.rglob(name)) if not p.name.startswith("._") and ok(p)]
    assert hits, f"{name} not found. Attach the competition data and our dataset."
    return hits[0]


def full_set(p):
    with np.load(p) as z:
        return "images" in z and z["images"].shape == (N, 64, 64)


PICTURES = find("pictures.npz", full_set)
OURS = find("order_answers_task3.npz").parent
glyph_gray = np.load(PICTURES)["images"].astype("u1")
glyph = (glyph_gray >= 128).astype("f4")
print("characters :", PICTURES)
print("our results:", OURS)
print("torch", torch.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 2. Task 1: the unseen characters
#
# Task 1 shows 340 characters that are not in the training set, 20 trials each, in every recording. So there are two unknowns: *which* characters, and *which group shows which*.
#
# **Candidates.** The training characters are 2,748 of the first 3,048 entries of the standard table of common Chinese characters (Level 1). The 300 missing ones are the natural
# candidates, which leaves 40 unknown. For those we rendered all 1,414 rarer characters that consist of two parts which are both among the 300, with an open-licence font whose output matches the
# training pictures. The character table, the rule that the extra characters have two such parts, and the exact way to render them come from the
# [public post of Bowen1314](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/767161). The hosts [allow](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/767030) public character lists and fonts for Task 1. We did not use the 40 characters
# named in that post: the search below picks its own from the 1,414.
#
# **Which groups belong together: the order.** Task 1 is a separate block of 6,800 trials, 20 for each character, in one random order. That order is also the same in all eight recordings.
# So the groups of different recordings can be joined without looking at any picture: a group sits at the same 20 places of the block in every recording.
# With three recordings left out completely, the order still named 94 of 94 clear groups of mouse 1 correctly. For mouse 2, whose names always come from an order built without the recording in question, it was 191 of 194.
#
# **Which character a group shows: the pictures.** With all eight recordings joined, a character has 80 trials per mouse. Three models predict the response to any picture, also to characters nobody has shown before:
# our two image decoders, and a Gaussian-process regression from picture features to responses. The steps:
# 1. a first search assigns groups to characters one to one, refits how strongly each neuron follows the prediction (a group is always scored by a fit that has not seen it), and picks the 40 rare characters;
# 2. the order joins the groups of all recordings;
# 3. all 340 groups are named again at once, from all three models together. This corrected one early mistake that had survived every step before.
#
# **Controls.** All 300 known characters are ranked first among the 1,714 candidates by fits that have not seen them. When we hid 30 of them at a time among the rare candidates, all 300 were found again.
# Mouse 1 alone leads to the same 40 rare characters.
#
# No list of the 40 characters and no answer from anyone else goes into the search. As an outside check *after* the answers were final, we compared them with the public v10 images:
# the 40 characters are the same, and so are 99.6% of the 2,720 images.

# %%
images = {}
with np.load(OURS / "answers_task1.npz") as z:
    gallery, chars = z["images"], z["chars"].astype(str)  # the 340 characters, rendered from Source Han Sans SC
    for m in MICE:
        for s in range(1, 5):
            ids, P, choice = z[f"{m}_session{s}_ids"].astype(str), z[f"{m}_session{s}_p"].astype("f4"), z[f"{m}_session{s}_choice"].astype(int)
            assert P.shape == (340, 340) and len(set(choice)) == 340  # every character once
            images.update(zip(ids, gallery[choice]))
            print(f"Task 1 mouse {m[-1]} session {s}: mean certainty {P.max(1).mean():.3f}")
assert len(images) == 2720 and gallery.shape == (340, 64, 64) and set(np.unique(gallery)) == {0, 255}
training = {g.tobytes() for g in np.uint8(glyph_gray >= 128) * 255}
assert not any(g.tobytes() in training for g in gallery)
print("the 40 characters found by the search:", "".join(chars[300:]))

fig, ax = plt.subplots(2, 10, figsize=(12, 2.6))
for a, k in zip(ax.ravel(), np.random.default_rng(1).permutation(340)):
    a.imshow(gallery[k], cmap="gray", vmin=0, vmax=255)
    a.axis("off")
fig.suptitle("Some of the 340 characters", x=0.13, ha="left", fontsize=11)
plt.show()

# %% [markdown]
# ## 3. The presentation order, and a check on the raw recordings
#
# **What the data show.** Each recording consists of five passes. A pass shows all 2,748 training characters once, in its own fixed order, and those five orders are
# the same in all recordings. Four of the five repeats of a character are released as training trials. The fifth is its Task 3 trial.
# The Task 2 session follows the same five orders, with four trials per unlabelled character. The Task 1 trials are a block of their own at one end of the session (section 2).
#
# **How the order was found.**
# 1. A network learns, inside single trials, which late activity belongs to which following activity. It needs no order and no labels.
# 2. Applied between trials, it scores how well trial B follows trial A.
# 3. One link "character g is followed by character h" is supported by up to ten recordings from two animals. Added up, the evidence is overwhelming for nearly every link.
# 4. Networks trained on the links found so far sharpen the scores, and the whole thing is repeated.
#
# **The check below uses only the competition files and the order.** It compares the last 50 ms of a trial with the first 50 ms of the trial that comes
# 1, 2, 3, ... positions later. If the order were wrong, all distances would look alike.

# %%
with np.load(OURS / "order.npz") as z:
    NEXT, LINK_P, PASS_OF, PASS_P = z["next_character"].astype(int), z["certainty"], z["pass_of_trial"].astype(int), z["pass_certainty"]
print("links with certainty above 0.5:", (LINK_P > 0.5).sum(1), "of", N - 1, "in each pass")
follows = np.where(LINK_P > 0.5, NEXT, -1)
RECORDINGS = [(m, s) for m in MICE for s in range(1, 5)]
DISTANCES = [1, 2, 3, 5, 10, 20, 50, 100, 300]


def walk(p, k):
    c = np.arange(N)
    for _ in range(k):
        c = np.where(c >= 0, follows[p][c], -1)
    return c


def edges(path):
    """Square-root spike counts of the first and last 50 ms of every training trial, trials sorted by character."""
    with np.load(path) as z:
        ptr, t, u, y = z["trial_ptr"], z["spike_samples"], z["unit_index"], z["target"]
    n, units = len(ptr) - 1, int(u.max()) + 1
    assert n == 4 * N, f"{path} is not a full recording"
    trial = np.repeat(np.arange(n), np.diff(ptr))
    order = np.argsort(y, kind="stable")
    out = []
    for a, b in ((0, 1500), (6000, 7500)):  # 30 kHz samples
        k = (t >= a) & (t < b)
        x = np.sqrt(np.bincount(trial[k] * units + u[k], minlength=n * units).reshape(n, units) + 0.375)[order]
        out.append((x - x.mean(0)) / x.std(0))
    return out


curve = {}
for r, (m, s) in enumerate(RECORDINGS):
    first, last = edges(PICTURES.parent / m / f"session{s}.npz")  # next to the full pictures.npz, not the demo copy
    place = np.full((5, N), -1)  # which training trial sits where
    c, k = np.where(PASS_P[r] > 0.8)
    place[PASS_OF[r][c, k], c] = 4 * c + k
    row = []
    for d in DISTANCES + ["random"]:
        v = []
        for p in range(5):
            h = walk(p, d) if d != "random" else np.random.default_rng(p).permutation(N)
            i, j = place[p], np.where(h >= 0, place[p][h], -1)
            q = (i >= 0) & (j >= 0)
            v.append((last[i[q]] * first[j[q]]).mean(1))
        row.append(np.concatenate(v).mean())
    curve.setdefault(m, []).append(row)
curve = {m: np.mean(v, 0) for m, v in curve.items()}
for m, v in curve.items():
    print(m, " ".join(f"{d}: {x:.3f}" for d, x in zip(DISTANCES + ["random"], v)))
    assert v[0] > 5 * v[-1], "neighbours do not look alike: wrong order"

fig, ax = plt.subplots(figsize=(7, 3.2))
for m, color in zip(MICE, ("#2a78d6", "#c2571a")):
    ax.plot(DISTANCES, curve[m][:-1], marker="o", color=color, label=f"mouse {m[-1]}")
    ax.axhline(curve[m][-1], color=color, lw=1, ls=":")
ax.set_xscale("log")
ax.set_xticks(DISTANCES, [str(d) for d in DISTANCES])
ax.minorticks_off()
ax.set_xlabel("how many positions later (dotted: random pairs)")
ax.set_ylabel("correlation")
ax.set_title("End of one trial against the start of a later one", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(WORK / "order_check.png", dpi=80)
plt.show()

# %% [markdown]
# Neighbours are alike and the likeness fades smoothly with distance, as slow brain activity should.
#
# One caution: the links were chosen partly because neighbours look alike, so the first point is no independent proof. The independent proof is the
# rehearsal in the next section, where hidden trials are named through the order and compared with their true labels.
#
# ## 4. How a trial is named from its neighbours
#
# In each recording, every character has four known trials and one missing one. The four known trials fill four of its five places, which leaves **one gap per character**.
# A Task 3 trial must go into one of the 2,748 gaps. Four kinds of evidence say into which:
#
# | Evidence | What it measures |
# |---|---|
# | Previous trial | Networks: does this trial start the way the trial before the gap ended? |
# | Next trial | Networks: does the trial after the gap start the way this one ended? |
# | Context and response | Linear model: activity expected in the gap from up to 60 trials on either side, plus the usual response to the character |
# | The picture itself | Our image decoders (NeuroCLIP, CrossMouse, encoding models), as in our earlier version |
#
# The weights come from known trials that the models did not train on. All gaps are then filled together, one trial per gap. Because the neighbour of a gap can itself be unknown,
# this is repeated with the current beliefs about the neighbours.
#
# **Task 2** works the same way, except that the group of four trials is unknown as a whole: all four must fit the same character.
#
# **Rehearsal.** To know how well this works, we hid the labels of a fifth of the fourth repeats in every recording, treated them exactly like Task 3 trials, recovered the order
# without them, and compared the answers with the truth.

# %%
rehearsal = json.loads((OURS / "rehearsal.json").read_text())
print(rehearsal["title"])
print(f"{'recording':<18}{'named right':>12}{'OCF':>8}{'OCF, picture only':>20}")
for r in rehearsal["rows"]:
    print(f"{r['recording']:<18}{r['named_right']:>11.1%}{r['ocf']:>8.1f}{r['ocf_picture_only']:>20.1f}")
print(rehearsal["note"])


def load_answers(z, key):
    """Most likely characters and their probabilities back to a full table [trial, character]."""
    P = np.zeros((len(z[key + "_ids"]), N), "f4")
    np.put_along_axis(P, z[key + "_top"].astype(int), z[key + "_p"].astype("f4"), 1)
    return z[key + "_ids"].astype(str), P / P.sum(1, keepdims=True)


blocks = []
with np.load(OURS / "order_answers_task2.npz") as z:
    blocks += [("task2", f"Task 2 mouse {m[-1]}", k, *load_answers(z, m)) for k, m in enumerate(MICE)]
with np.load(OURS / "order_answers_task3.npz") as z:
    blocks += [("task3", f"Task 3 mouse {m[-1]} session {s}", MICE.index(m), *load_answers(z, f"{m}_session{s}")) for m, s in RECORDINGS]
for task, name, k, ids, P in blocks:
    print(f"{name}: {len(ids)} answers, mean certainty {P.max(1).mean():.3f}, different characters {len(set(P.argmax(1)))}")
assert len({i for b in blocks for i in b[3]}) == 5496 + 8 * N

# %% [markdown]
# ## 5. Draw the images
#
# When the answer is certain, we submit the character itself. When it is not, a wrong character scores little, but the metric (OCF) rewards overlapping strokes,
# so an image that keeps the strokes shared by the likely characters can do better. (In this version the gain is close to zero, see section 7.)
#
# A small U-Net (295k parameters) draws that image. Its inputs are the average pixels, stroke directions and edges of all characters, weighted by their probabilities;
# how certain the answer is; the best single character; and the average of the characters similar to it. It never saw a correct answer: its training targets
# are drawn from the probabilities themselves. The certainty above which the plain character is used was chosen in the rehearsal.

# %%
torch.set_grad_enabled(False)


def kernel(sigma, order):
    r = int(4 * sigma + 0.5)
    e = np.zeros(2 * r + 1, "f4")
    e[r] = 1
    return torch.tensor(gaussian_filter1d(e, sigma, order=order, mode="constant")[::-1].copy())


def blur(x, s, dy=0, dx=0):
    r = int(4 * s + 0.5)
    q = x.reshape(-1, 1, *x.shape[-2:])
    a, b = kernel(s, dy), kernel(s, dx)
    return F.conv2d(F.conv2d(q, a[None, None, :, None], padding=(r, 0)), b[None, None, None], padding=(0, r)).reshape(x.shape)


def stroke_directions(x, s):
    xx, yy, xy = blur(x, s, 0, 2), blur(x, s, 2, 0), blur(x, s, 1, 1)
    return torch.stack((xx, 0.5 * (xx + yy) + xy, yy, 0.5 * (xx + yy) - xy), -3)


G = torch.as_tensor(glyph)
SIMILARITY = torch.as_tensor(np.load(OURS / "similarity.npy").astype("f4")) / 100  # [output, truth], learned from exact OCF scores
maps = [G[:, None]]
for s in (1, 2, 4):
    f = torch.cat([stroke_directions(G[i:i + 256], s) for i in range(0, N, 256)])
    e = blur(f.square().sum(1), 2).clamp_min(0).add(1e-8).sqrt()[:, None]
    maps += [f / f.square().mean().sqrt(), e / e.square().mean().sqrt()]
CHANNELS = sum(x.shape[1] for x in maps)
MAPS = torch.cat(maps, 1).flatten(1).half().float()
del maps


def network_input(P):
    P = P / P.sum(1, keepdim=True)
    mean = (P @ MAPS).reshape(len(P), CHANNELS, 64, 64)
    px = mean[:, :1]
    wide = lambda v: v[:, None, None, None].expand_as(px)
    entropy = -(P * P.clamp_min(1e-9).log()).sum(1) / math.log(N)
    expected = P @ SIMILARITY.T
    best = expected.argmax(1)
    near = P * SIMILARITY[best] ** 3
    near = ((near / near.sum(1, keepdim=True)) @ MAPS).reshape(len(P), CHANNELS, 64, 64)
    return torch.cat([mean, px * (1 - px), wide(entropy), wide(P.amax(1)), G[best][:, None], wide(4 * expected.amax(1) - 1), near], 1), best


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.GELU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.GELU())


class Generator(nn.Module):
    def __init__(self, c=37, w=(32, 56, 80)):
        super().__init__()
        self.a, self.b, self.d = block(c, w[0]), block(w[0], w[1]), block(w[1], w[2])
        self.u1, self.u0 = block(w[2] + w[1], w[1]), block(w[1] + w[0], w[0])
        self.o = nn.Conv2d(w[0], 1, 3, padding=1)
        self.k = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        up = lambda z: F.interpolate(z, scale_factor=2, mode="nearest")
        a = self.a(x)
        b = self.b(F.avg_pool2d(a, 2))
        d = self.d(F.avg_pool2d(b, 2))
        y = self.u0(torch.cat([up(self.u1(torch.cat([up(d), b], 1))), a], 1))
        return (self.o(y) + self.k[0] * x[:, :1] + self.k[1] + self.k[2] * x[:, 19:20]).sigmoid()[:, 0]


net = Generator()
net.load_state_dict(torch.load(OURS / "generator.pt", map_location="cpu", weights_only=True))
net.eval()
CUT = rehearsal["draw_below_certainty"]  # one value per mouse
print("generator parameters:", sum(p.numel() for p in net.parameters()), "| drawn below certainty", CUT)

shown = []
for task, name, k, ids, P in blocks:
    sure = P.max(1) >= CUT[k]
    out = np.empty((len(P), 64, 64), "u1")
    out[sure] = glyph[P[sure].argmax(1)] * 255
    todo = np.flatnonzero(~sure)
    for i in range(0, len(todo), 64):
        q = todo[i:i + 64]
        x, b = network_input(torch.as_tensor(P[q]))
        out[q] = (net(x) * 255).round().byte().numpy()
        if task == "task3":
            shown += [(float(P[t].max()), t_id, int(g)) for t, t_id, g in zip(q, ids[q], b)]
    assert (out.max((1, 2)) >= 128).all()
    # Task 2 has one answer per group; each id is one image
    images.update(zip(ids, out))
    print(f"{name}: {sure.mean():.0%} plain characters, {1 - sure.mean():.0%} drawn, {time.time() - T0:.0f} s", flush=True)

# %% [markdown]
# Examples of uncertain Task 3 trials. Top row: best single character. Bottom row: the image we submit. Trials go from the least certain (left) to the most certain (right).

# %%
shown.sort()
pick = [shown[i] for i in np.linspace(0, len(shown) - 1, 12).astype(int)]
fig, ax = plt.subplots(2, 12, figsize=(15, 2.8))
for k, (c, i, g) in enumerate(pick):
    ax[0, k].imshow(glyph[g], cmap="gray", vmin=0, vmax=1)
    ax[1, k].imshow(images[i], cmap="gray", vmin=0, vmax=255)
    ax[0, k].set_title(f"{c:.2f}", fontsize=9)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.savefig(WORK / "examples.png", dpi=80)
plt.show()

# %% [markdown]
# ## 6. Write and verify `submission.csv`
#
# `reference.npz` describes the same package as made on the Mac: the character number of every plain image, and the mean gray level of 8 by 8 blocks of every drawn image. It is used only for this comparison.
# The two processors round differently, so a few gray levels may differ.

# %%
order = [f"test_{t}_pic{i}" for t, n in (("task1", 2720), ("task2", 5496), ("task3", 21984)) for i in range(n)]
assert set(order) == set(images) and len(order) == 30200
with np.load(OURS / "reference.npz") as z:
    character, blocks = z["character"], z["blocks"]  # in submission order, -1 for drawn images
ours = np.stack([images[i] for i in order])
plain = np.flatnonzero(character >= 0)
expected = np.stack([gallery[character[k]] if k < 2720 else (glyph[character[k]] * 255).astype("u1") for k in plain])
same = (ours[plain] == expected).all((1, 2))
gap = np.abs(ours[character < 0].reshape(-1, 8, 8, 8, 8).mean((2, 4)) - blocks)
check = dict(plain_images=len(plain), plain_identical=float(same.mean()), drawn_images=len(gap), drawn_mean_block_difference=float(gap.mean()), drawn_with_a_block_off_by_8=int((gap.max((1, 2)) > 8).sum()))
print("against the package made on the Mac (0-255 scale):", check)
assert check["plain_identical"] > 0.999 and check["drawn_mean_block_difference"] < 0.6, "the images do not reproduce the checked package"
del character, blocks, expected, gap, ours


def encode(x):
    b = io.BytesIO()
    Image.fromarray(x).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii")


with open(WORK / "submission.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_id", "prediction"])
    for i in order:
        w.writerow([i, encode(images[i])])

# Read the file back exactly as the scorer would
sha, seen = hashlib.sha256(), 0
with open(WORK / "submission.csv", newline="") as f:
    for r, i in zip(csv.DictReader(f), order):
        x = Image.open(io.BytesIO(base64.b64decode(r["prediction"])))
        assert r["sample_id"] == i and x.format == "PNG" and x.mode == "L" and x.size == (64, 64)
        x = np.asarray(x)
        assert (x == images[i]).all()
        sha.update(x.tobytes())
        seen += 1
assert seen == 30200
report = dict(rows=seen, pixel_sha256=sha.hexdigest(), check=check, seconds=round(time.time() - T0))
(WORK / "report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

# %% [markdown]
# ## 7. What worked and what did not
#
# **Leaderboard.** 63.18 with our earlier version without the order, **91.54** with this one. The best teams were above 98 on the same day, so more can be recovered. Our weak spot is Task 3 of mouse 2.
# The hosts were reviewing recent high scores at that time ([announcement](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/771660)).
#
# **Task 1.** An earlier attempt with older decoders found 6 of the 40 unknown characters. Better decoders and averaging the sessions of a mouse gave 38. The shared order and the third model gave all 40 with a clear lead,
# except for one pair of nearly identical characters.
#
# **Task 3 on hidden trials** (rehearsal of section 4; share named right, chance is 0.04%). OCF here is the approximate table score of the best single character.
#
# | Step | Mouse 1 | Mouse 2 | OCF, both mice |
# |---|---:|---:|---:|
# | Our image decoders alone, no order | | | 25.4 |
# | First decoder that uses the order | 75.7% | 34.1% | 61.7 |
# | + networks trained on the recovered neighbours, including the session's own known pairs and the Task 2 session | | 39.4% | |
# | + the pass of every known trial re-estimated, with its uncertainty kept | 81.9% | 44.0% | 68.2 |
# | + links re-estimated from ten recordings, networks retrained | | 48.3% | |
# | + a network that matches trials to gaps, on top of everything | 86.8% | 48.6% | **72.7** |
# | + drawn images for uncertain answers | | | **72.57** (official scorer) |
#
# **Task 2.** On mouse 1 the order names every group with near certainty. For mouse 2 we rehearsed on its weakest labelled session with the labels hidden: the order raised
# the share named right from 24% to 95%. On the real session, groups whose image evidence was hidden still got characters that agree with that evidence.
# With a shuffled order the method gains nothing. In this version a network that predicts the spikes of a trial from its neighbours (see Task 3) decides the uncertain groups of mouse 2:
# in the rehearsal 829 uncertain groups went from 84% to 98% right.
#
# **What mattered most**
# * One order for all recordings. A single recording cannot fix the order, ten together can.
# * Never calling a guess a fact. Unknown neighbours and uncertain passes enter as probabilities.
# * Going round again: better order, better networks, better answers, better order.
#
# **Did not work, or did not matter**
#
# | Idea | Result |
# |---|---|
# | Our first attempt at the order, one day earlier | Failed. It named the neighbours with a simple decoder that is right in 5 to 9% of trials. Matching spikes to spikes works without naming anything |
# | Adapting the image decoder to the Task 2 session | Worse |
# | Learning slow drift from the solver's own answers | It confirmed its own mistakes |
# | v10 images as extra evidence for Task 2 | No gain |
# | Estimating accuracy from the agreement of two decoders | Said 92%, the truth was 73% |
# | Finer time windows, bigger networks, longer training | No gain, or worse |
# | Drawing images for uncertain answers | Gained about 1 OCF in our earlier version without the order. Here it changes almost nothing (72.55 to 72.57), because the network mostly redraws the best character |
# | Averaging two decoding rounds | +0.3 on mouse 2, slightly worse on mouse 1. Not used |
#
# **Limits**
# * The rehearsal hides a fifth more trials than the real task, so it should be slightly pessimistic. It uses the same recordings that we developed the method on.
# * The heavy steps are precomputed and are not rerun here. Their source code is in the input dataset.
#
# ## 8. Credits and licences
#
# This notebook stands on work that others published. Thank you.
#
# ### SiClink v10 Open Solution, by Shipei Xing / Xing Lab (Kaggle: AlexBingo, `shipeixing`)
#
# [Notebook](https://www.kaggle.com/code/shipeixing/siclink-v10-open-solution-lb-63-03739) and
# [dataset](https://www.kaggle.com/datasets/shipeixing/siclink-v10-lb63-03739-open-solution). Code: Copyright 2026 Shipei Xing / Xing Lab, Apache License 2.0.
#
# What we took from it, all for the picture evidence of Tasks 1 to 3:
# * **NeuroCLIP**, the network that compares brain activity and pictures directly, with its training code and its OCF-based training loss.
# * **CrossMouse**, the visual model shared by both mice, with its calibrated likelihood score.
# * Correcting the shift of gaze between sessions, and averaging over small eye movements within a trial.
# * The idea of drawing uncertain answers with a small network trained on OCF. The network used here is our own.
#
# What we changed: the files `v10_blocks.py` and `v10_encoder.py` in our source code are copies of v10 functions, altered to run on Apple GPUs, to report their loss and to learn the image shifts.
# All weights are our own training. The licence notice and the notes on changes are in the source code archive of the input dataset.
#
# What we did not take: v10's predictions (CC BY 4.0). None is submitted here or used as evidence. We studied them during our research and compared our finished Task 1 with them.
# (Version 1 of this notebook, LB 63.18, did contain v10's Task 1 and Task 2 images, with credit.)
#
# ### Other participants
#
# **mufasasimon**, [SiClink | Identify, don't generate | LB 35.717](https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717).
# The idea that this task is about identifying characters. Our encoding-model decoders grew from this notebook.
#
# **Bowen1314**, [Full disclosure of our 59.31 solution](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/767161). Our Task 1 stands on this post. From it come:
# * which table the characters are from, and that 300 of them are missing from the training set;
# * that the other 40 consist of two of those 300, one beside or above the other;
# * the exact recipe that renders a character like the training pictures (font, size, centring, two LANCZOS steps).
#
# The post also lists its 40 characters. The Task 1 answers submitted here do not use that list. Some networks behind our Task 2 and Task 3 picture evidence do so indirectly:
# they were trained with an earlier Task 1 answer of ours that used it.
#
# ### Fonts and character lists
#
# | Asset | Author | Licence | Used for |
# |---|---|---|---|
# | [Source Han Sans SC 2.005](https://github.com/adobe-fonts/source-han-sans) | Adobe | SIL Open Font License 1.1 | Rendering the unseen characters |
# | [Table of common characters, Level 1](https://github.com/jaywcjlove/table-of-general-standard-chinese-characters) | jaywcjlove | MIT | The 300 characters missing from the training set |
# | [cjkvi-ids](https://github.com/cjkvi/cjkvi-ids) | CJKVI project, from CHISE data | GPLv2 | Listing the characters made of two parts |
#
# Built with PyTorch, NumPy, SciPy, Matplotlib and Pillow.
#
# ### Hosts
#
# **SiClink team**, for the dataset, the OCF metric, the example code, and the clear answer about the presentation order.
#
# Ours: recovering the order, the neighbour networks, the search for the unseen characters, the Task 2 and Task 3 decoders that use the order, the encoding-model decoders, the similarity table, the image generator in this form, and the checks.
#
# The input dataset holds our answers, the recovered order, generator weights and our own output images. It contains no competition files.
# Competition data stays under the competition rules.
