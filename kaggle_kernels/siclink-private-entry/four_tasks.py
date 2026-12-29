# %% [markdown]
# # SiClink: decoding with the recovered presentation order, and drawing characters nobody has seen
#
# **Public leaderboard: 110.87** (December 25, 2026, out of 150). This version answers all four tasks (30,800 images). An older version of this notebook, for Tasks 1 to 3 only, scored 91.54 on December 24.
# Copy the notebook and press *Run all* to get the same `submission.csv` in a few minutes on CPU.
#
# **The idea for Tasks 1 to 3.** The experimenters showed the characters in one fixed order, and that order was the same in every recording and for both mice.
# The released trials are shuffled, but brain activity does not stop when a trial ends: the first milliseconds of a trial still carry the end of the trial before it.
# Matching ends to beginnings, over ten recordings at once, recovers the order. Once the order is known, a test trial can be named by
# *where it fits*, not only by what its own 250 ms look like.
#
# **The idea for Task 4.** The new shapes are in no list, so there is nothing to name. We learn how the neurons respond to a picture, ask which pictures would explain the measured response,
# and draw the image with the best expected score over all of them.
#
# | Part | Source | What happens here |
# |---|---|---|
# | Task 1 (2,720 images) | Ours: the order, and the 340 unseen characters found from the recordings | Every group of 20 trials gets its character |
# | Task 2 (5,496 images) | Ours: the order | Every group of four trials is placed in the order, which names its character |
# | Task 3 (21,984 images) | Ours: the order and our decoders | Every trial is matched to the one gap its character has left |
# | Task 4 (600 images) | Ours: response models trained on training recordings, and drawings; since December 29 a stock of parts and a choice per shape learned from the unlabelled Task 4 recordings | The finished drawings are loaded and checked |
#
# **Rules.** The hosts answered the question about the order in the
# [forum](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/770969): inferring the presentation order
# *solely from the released neural recordings* is permitted. They [confirmed](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/772036) on December 24 that nothing but the spike recordings may be used for it, and that
# everything must be reproducible. That is what we do: the order comes from the spikes and the labels of the training trials. File order, sample ids and timestamps are not used.
# This permission names Tasks 1 to 3. For Task 4 the hosts' [FAQ of December 28](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/773616) allows learning from the unlabelled recordings of session 6 too. We use **no order** for Task 4. Its response models are trained on **training trials only**; two things are learned from the unlabelled Task 4 recordings (section 5).
# No prediction of another team is submitted or used as evidence, nothing was labelled or drawn by hand, and every image below comes from our own models.
#
# **What is precomputed.** The order, the networks, the decoders and the Task 4 drawings took hours on a Mac and on a rented GPU. This notebook loads their results
# (the order, for each test sample of Tasks 1 to 3 the probability of each character, and the 600 drawings), checks the order on the competition data, chooses the character with the best expected score,
# and writes and verifies `submission.csv`. It runs on CPU without internet. The [input dataset](https://www.kaggle.com/datasets/moranzavdi/siclink-four-tasks-data) explains every file and holds the source code of the precomputed steps (`source_code.zip.bin`, a zip file).
#
# **Credits.** Two of our decoders and our Task 4 response model use network architectures published with the v10 Open Solution by AlexBingo. Please upvote the original. Full credits are in section 8.
#
# ## Contents
# 1. Setup and inputs
# 2. Task 1: the unseen characters
# 3. The presentation order, and a check on the raw recordings
# 4. Tasks 2 and 3: how a trial is named from its neighbours
# 5. Task 4: drawing shapes nobody has seen
# 6. Write and verify `submission.csv`
# 7. What worked and what did not
# 8. Credits and licences

# %% [markdown]
# ## 1. Setup and inputs

# %%
import base64, csv, hashlib, io, json, os, time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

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
    if not (p.parent / "mice1" / "session1.npz").exists():
        return False
    with np.load(p) as z:
        return "images" in z and z["images"].shape == (N, 64, 64)


PICTURES = find("pictures.npz", full_set)
OURS = find("order_answers_task3.npz").parent
glyph_gray = np.load(PICTURES)["images"].astype("u1")
glyph = np.uint8(glyph_gray >= 128) * 255  # the characters as black and white images
print("characters :", PICTURES)
print("our results:", OURS)
print("numpy", np.__version__)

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
training = {g.tobytes() for g in glyph}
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
# ## 4. Tasks 2 and 3: how a trial is named from its neighbours
#
# In each recording, every character has four known trials and one missing one. The four known trials fill four of its five places, which leaves **one gap per character**.
# A Task 3 trial must go into one of the 2,748 gaps. Four kinds of evidence say into which:
#
# | Evidence | What it measures |
# |---|---|
# | Previous trial | Networks: does this trial start the way the trial before the gap ended? |
# | Next trial | Networks: does the trial after the gap start the way this one ended? |
# | Context and response | Linear model: activity expected in the gap from up to 60 trials on either side, plus the usual response to the character |
# | The spikes themselves | Recurrent networks predict the spikes of a trial from the gap it is put in (its neighbours, the trials around, the usual response). The gap that predicts best wins |
# | The picture itself | Our image decoders (NeuroCLIP, CrossMouse, encoding models), as in our earlier version |
#
# The weights come from known trials that the models did not train on. All gaps are then filled together, one trial per gap (belief propagation). Because the neighbour of a gap can itself be unknown,
# this is repeated with the current beliefs about the neighbours.
#
# **From probabilities to an image.** Above 50% certainty we submit the likeliest character. Below it, we submit the character with the best *expected* score: the metric (OCF) rewards overlapping strokes,
# so a character that resembles all likely ones can beat the likeliest one. The table of expected scores comes from the official scorer applied to the training characters.
#
# **Task 2** works the same way, except that the group of four trials is unknown as a whole: all four must fit the same character.
#
# **A clock in the recordings.** The screen signal marks every second character only, so the released windows come from stretches of two characters that were cut into two halves of at most 250 ms (`catalog.json`).
# Now and then a stretch is about 5 ms shorter (probably one screen frame), and then both halves lack their last 79 samples (2.6 ms): no spike can be recorded there. Along the recovered order these short stretches follow a rhythm: the next one comes
# 32 places later for mouse 1 and 36 for mouse 2, with irregular spells in between. A hidden Markov model, fitted without labels on the known trials, says for about 97% of the places whether they are short.
# A trial that fires up to its very end cannot sit in such a place, and one that falls silent probably does. This only uses spikes and the recovered order. It enters the one-to-one matching of trials and gaps.
#
# **The state of the brain.** What is left of a trial after the usual response to its character is taken away changes slowly from trial to trial. A ridge regression predicts this rest for every place from the known trials around it,
# and a trial fits a place better when its own rest looks like the prediction. The response to the character before also reaches into the next trial, so its average after-effect is a further clue. The regressions learn from known trials only;
# their weights in the matching are set on three recordings and tested on the fourth. As a control we gave every place the spikes of another trial, and the gain vanished.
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
    P = np.zeros((len(z[key + "_ids"]), N))
    np.put_along_axis(P, z[key + "_top"].astype(int), z[key + "_p"].astype("f8"), 1)
    return z[key + "_ids"].astype(str), P / P.sum(1, keepdims=True)


SCORE = np.load(OURS / "similarity.npy").astype("f8")  # [submitted character, true character], expected OCF


def choose(P):
    c, unsure = P.argmax(1), np.flatnonzero(P.max(1) <= 0.5)
    for i in range(0, len(unsure), 512):
        k = unsure[i:i + 512]
        c[k] = (P[k] @ SCORE.T).argmax(1)
    return c


blocks = []
with np.load(OURS / "order_answers_task2.npz") as z:
    blocks += [("task2", f"Task 2 mouse {m[-1]}", *load_answers(z, m)) for m in MICE]
with np.load(OURS / "order_answers_task3.npz") as z:
    blocks += [("task3", f"Task 3 mouse {m[-1]} session {s}", *load_answers(z, f"{m}_session{s}")) for m, s in RECORDINGS]
shown = []
for task, name, ids, P in blocks:
    c, best = choose(P), P.argmax(1)
    images.update(zip(ids, glyph[c]))  # Task 2 has one answer per group; each id is one image
    if task == "task3":
        shown += [(float(P[t].max()), int(best[t]), int(c[t])) for t in np.flatnonzero(c != best)]
    print(f"{name}: {len(ids)} answers, mean certainty {P.max(1).mean():.3f}, different characters {len(set(best))}, another character has the better expected score: {(c != best).mean():.1%}")
assert len({i for b in blocks for i in b[2]}) == 5496 + 8 * N

# %% [markdown]
# Examples of uncertain Task 3 trials. Top row: likeliest character. Bottom row: the character we submit. Trials go from the least certain (left) to the most certain (right).

# %%
shown.sort()
pick = [shown[i] for i in np.linspace(0, len(shown) - 1, 12).astype(int)]
fig, ax = plt.subplots(2, 12, figsize=(15, 2.8))
for k, (p, a, b) in enumerate(pick):
    ax[0, k].imshow(glyph[a], cmap="gray", vmin=0, vmax=255)
    ax[1, k].imshow(glyph[b], cmap="gray", vmin=0, vmax=255)
    ax[0, k].set_title(f"{p:.2f}", fontsize=9)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.savefig(WORK / "examples.png", dpi=80)
plt.show()

# %% [markdown]
# ## 5. Task 4: drawing shapes nobody has seen
#
# Each mouse saw 300 new shapes, 20 times each, in a new session. The shapes need not be in any dictionary, so there is no list to choose from.
#
# **How a shape is drawn.**
# 1. **Response model.** Networks learn to predict the response of the recorded neurons to any picture. They see the training trials of sessions 1 to 4 and 6 of both mice. Half of the prediction comes from the network,
#    half from a regression on its features. A second training stage teaches them to tell the shown picture from similar ones. We average four of them.
# 2. **Practice images.** About 1,966,000 images: the training characters, other characters of an open-licence font, 72,087 rare Unicode characters drawn with a second open-licence font, characters recombined from parts, loose strokes, and 24 further sorts of signs (Japanese kana, Korean syllables, Yi, Tangut, radicals, simple parts put together in new ways, and others). New in this version are 856,000 pictures of further kinds: characters with strokes left out, added or replaced, first and last strokes of characters, characters mixed from two (the stroke kinds in large numbers, 477,000 pictures), framed parts, new pairs of parts, 60,000 glyphs of GlyphWiki, and shapes built by 149 simple drawing programs.
#    For every new shape, each practice image gets a probability:
#    how well does its predicted response explain the measured average of the 20 repeats? The errors of the response model count too. They were measured on characters that the models had never seen.
# 3. **Evidence from the other direction.** A regression and small matching networks learn to go from the *measured response* to the picture. Every practice image gets extra points if they agree with it, with a correction so that ordinary-looking characters are not preferred.
# 4. **First drawing.** A network trained mostly on simulated responses turns the evidence into a first image.
# 5. **Adjustment.** The pixels are changed step by step (300 steps) until the *expected* score over the likely practice images is as high as possible. The practice images are turned, moved and bent onto the drawing in the way the official scorer does it. We do this from two starting images for mouse 1 and four for mouse 2, and keep the drawing with the best expected score.
#
# This is why the drawings look like a character with soft or doubled strokes: they hedge between the shapes that would explain the response.
# In a few cases the drawing ends up as exactly one of the practice images, in none of the 600 as a character we know. The new shapes should not be training characters,
# but in our test the training characters among the practice images still help, as stand-ins for the shapes close to them. Without them the believed images were a little less like the true ones.
#
# **New on December 29: pairs of font parts, with a stock learned from the unlabelled recordings.** Many of the new shapes look like one radical beside or above one simple part, drawn like the hosts' font. So a program cut the characters of the font into halves (left, right, upper, lower; 9,511 different halves) and scored every pair of a first and a second half, each left where it stands in its own character (11.4 million pairs). The predicted response of a pair is a weighted sum of the predicted responses of its two halves.
# The shapes of one mouse reuse a small stock of parts. We learn that stock from the unlabelled Task 4 recordings themselves: one share per half, estimated over all 300 shapes of a mouse, so that a part many shapes point to counts more for every shape. The two mice saw different shapes and still share the stock: shares learned on one mouse raise the evidence for the shapes of the other. So each mouse gets the shares learned from the other mouse, and no shape supports itself.
# For every shape the pictures of its 200 best pairs join the practice images (88,008 pictures for both mice) and get 30% of the belief, divided among them by the learned stock.
#
# **A gate per shape.** The pair pictures are used for a shape only if the best of them explains the measured response better than the best of the older practice images. That is so for 131 shapes of mouse 1 and 104 of mouse 2. The other 365 drawings are made without the pair pictures.
# The rule was written down before its numbers were read. Two tests, both with the official scorer: (1) 23 shapes of mouse 1 whose picture we believe we know, because one practice image explains their response far better than every other. With that picture and its near relatives taken out of the older practice images, the gated drawings score 4.7 ± 2.3 points higher. (2) 150 measured check characters per mouse (training characters kept out of every model, 5 repeats), where the older practice images already hold every relative: the gate costs nothing there (+0.2 ± 0.2 for mouse 1, +0.3 ± 0.2 for mouse 2). Without the gate the pair pictures lose 2.8 and 1.0 points on these characters.
#
# **What is learned from which recordings.** The response models, their error model and the evidence from the other direction are trained on training trials only. Until the version of December 27 that held for every weight and setting of Task 4, because the hosts' first permission to learn from unlabelled test recordings [named Tasks 1 to 3](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/771660). On December 28 the hosts' [FAQ on Task 4](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/773616) allowed training, parameter estimation and calibration on the unlabelled recordings of session 6 too. This version uses that for two things, the stock of parts and the gate per shape, and for the first test above. All of it is computed by programs from the spike recordings; no shape was named or drawn by hand.
# Otherwise the test recordings of session 6 only pass through the finished models. We also looked at them for diagnoses (do the shapes look like characters? how large is the unexplained part? do they reuse parts?), and fitted no further setting to them.
# One diagnosis led to a change: some shapes looked unlike anything in our first practice set. We then added the 24 further sorts of signs with weights fixed beforehand, and did not tune them to the test recordings. We did not try to recover the presentation order of session 6.
# The further kinds of this version were chosen without the test recordings: we left out whole kinds of invented shapes, simulated their responses, and kept an addition only if it improved the drawings of kinds it had not seen. A last test used real responses: the 343 check characters, with every near relative taken out of the practice images (a harder test than the one below). There the new practice images raised the score from 27.1 to 30.3 for mouse 1 and from 19.2 to 21.1 for mouse 2. For mouse 2 the new kinds then got eight times the weight of the older ones, which added about 3.3 points in the same test; for mouse 1 they now have four times the weight (+1.4 ± 0.4 in the same test). In the version of December 27 mouse 1 had stayed at equal weights, because more weight had not helped on simulated shapes (-0.35 ± 0.40). The leaderboard result of that version agreed with the test on measured responses and not with the simulated one, so we now follow the measured test.
#
# **Test of the method.** We kept 343 training characters out of every model, drew them from their five repeats and scored the drawings with the official scorer. Drawings of this kind score about 12 against *other* characters, so the models do read the shape.

# %%
print(rehearsal["task4_title"])
print(f"{'step':<72}{'mouse 1':>8}{'mouse 2':>9}")
for r in rehearsal["task4"]:
    print(f"{r['step']:<72}{r['mouse1']:>8.1f}{r['mouse2']:>9.1f}")
print(rehearsal["task4_note"])



def full_task4(p):  # the test recording, not the training one and not the small demo copy
    with np.load(p) as z:
        return "sample_ids" in z and len(z["sample_ids"]) == 300


with np.load(OURS / "answers_task4.npz") as z:
    ids4, drawn = z["ids"].astype(str), z["images"]
assert drawn.shape == (600, 64, 64) and drawn.dtype == np.uint8 and len(set(ids4)) == 600
for k, m in enumerate(MICE):  # every drawing belongs to a sample of the right mouse
    with np.load(find("session6.npz", lambda p: p.parent.name == m and full_task4(p))) as z:
        assert set(z["sample_ids"].astype(str)) == set(ids4[300 * k:300 * k + 300])
known = {g.tobytes() for g in glyph} | {g.tobytes() for g in gallery}
print("drawings that ended up as exactly a known character:", sum((np.uint8(x >= 128) * 255).tobytes() in known for x in drawn))
images.update(zip(ids4, drawn))
print("600 drawings, 300 per mouse, all different:", len({x.tobytes() for x in drawn}) == 600)

fig, ax = plt.subplots(4, 12, figsize=(15, 5.4))
for r, a in enumerate(ax):
    for q, k in zip(a, np.random.default_rng(r).permutation(300)[:12]):
        q.imshow(drawn[300 * (r // 2) + k], cmap="gray", vmin=0, vmax=255)
        q.axis("off")
fig.suptitle("Some Task 4 drawings (upper two rows: mouse 1, lower two: mouse 2)", x=0.13, ha="left", fontsize=11)
plt.savefig(WORK / "task4_examples.png", dpi=80)
plt.show()

# %% [markdown]
# ## 6. Write and verify `submission.csv`
#
# `reference.npz` holds the character number of every image of Tasks 1 to 3 as chosen on the Mac. It is used only to check that this run gives the same package.

# %%
order = [f"test_{t}_pic{i}" for t, n in (("task1", 2720), ("task2", 5496), ("task3", 21984), ("task4", 600)) for i in range(n)]
assert set(order) == set(images) and len(order) == 30800
with np.load(OURS / "reference.npz") as z:
    character = z["character"]
same = np.mean([(images[i] == (gallery if k < 2720 else glyph)[c]).all() for k, (i, c) in enumerate(zip(order, character))])
print(f"same image as in the package made on the Mac: {same:.2%} of {len(character)}")
assert same > 0.9999, "the images do not reproduce the checked package"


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
        assert (x == images[i]).all() and x.max() >= 128
        sha.update(x.tobytes())
        seen += 1
assert seen == 30800
report = dict(rows=seen, pixel_sha256=sha.hexdigest(), same_as_package=float(same), seconds=round(time.time() - T0))
(WORK / "report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

# %% [markdown]
# ## 7. What worked and what did not
#
# **Leaderboard.** 63.18 with our first version without the order, 91.54 with the order (December 24, Tasks 1 to 3), 111.71 with newer Task 4 drawings (December 26), 115.04 with clues about the state of the brain, learned from the training trials, rescored networks (Task 3) and many more kinds of practice images (Task 4; December 27). This version changes Task 4 only: more weight for the newer practice images of mouse 1, and pairs of font parts with a stock learned from the unlabelled recordings for 235 of the 600 shapes. 404 of the 600 drawings differ from those of December 27; Tasks 1 to 3 are the same.
# **110.87** was the version of December 25, which added Task 4 (up to 50 points on top of 100) and a better Task 3. Kaggle shows only the total. Our tests suggest that about 17 of the new points come from Task 4 and 2 to 3 from Task 3.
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
# | + a network that matches trials to gaps, on top of everything (scored 91.54) | 86.8% | 48.6% | 72.7 |
#
# New in this version, all with the official scorer (OCF):
#
# | Step | Mouse 1 | Mouse 2 | Both mice |
# |---|---:|---:|---:|
# | The version that scored 91.54 | 88.9 | 56.2 | 72.6 |
# | + recurrent networks that predict the spikes of a trial from the gap it is put in | 91.6 | 61.7 | 76.7 |
# | + an own weight per network, belief propagation, unknown neighbours filled in from the last round, passes of the known trials judged again | 93.0 | 68.2 | 80.6 |
# | + networks with a part of their own per recording, 32 trials around, and a second training stage against convincing wrong gaps | 93.5 | 69.3 | 81.4 |
# | + the rhythm of the short stretches | 93.9 | 70.4 | 82.2 |
# | + the state of the brain around a place, and the after-effect of the character before | 94.7 | 72.0 | 83.3 |
# | + all networks score once more, with the unknown neighbours filled in from this last round | **95.0** | **72.2** | **83.6** |
#
# That is 94.0% (mouse 1) and 67.6% (mouse 2) of the hidden trials named right.
#
# **Task 2.** On mouse 1 the order names every group with near certainty. For mouse 2 we rehearsed on its weakest labelled session with the labels hidden: the order raised
# the share named right from 24% to 95%. On the real session, groups whose image evidence was hidden still got characters that agree with that evidence.
# With a shuffled order the method gains nothing. A network that predicts the spikes of a trial from its neighbours (see Task 3) decides the uncertain groups of mouse 2:
# in the rehearsal 829 uncertain groups went from 84% to 98% right.
#
# **Task 4** (test of section 5, 343 characters kept out). The biggest single step was to stop asking for the most likely image and to adjust the pixels for the best expected score: +2 to +3 points.
# The limit is the response model. It explains about half of the repeatable response of characters it has not seen, and other kinds of network, more training characters and a network pretrained on other mice all end at the same level.
# An early test gave 42.5 and 33.0. That was wrong: the errors of the response model had been measured on the same characters that we then scored. The numbers in section 5 are free of this.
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
# | Drawing images for uncertain Task 3 answers | Gained about 1 OCF in our version without the order. Now it changes 0.01, so this version submits plain characters |
# | More Task 3 networks of the same or another kind | The mixture is full after eight networks |
# | Task 4: searching for new images around the best practice images | No gain in two attempts. Many odd images explain a response equally well |
# | Task 4: more copies of the response model, other architectures, Gabor features | At most a tenth of a point |
# | Task 4: a network pretrained on natural images ([sinzlab/sensorium](https://github.com/sinzlab/sensorium), MIT) | Predicts these mice surprisingly well, but adds nothing to our own networks. Not used |
# | Task 4: averaging finished drawings | Worse: averages blur the strokes |
# | Task 4: 210,000 glyphs of GlyphWiki at full weight | Worse for real characters, better for unusual shapes. 60,000 of them are part of this version |
# | Task 4: the pair pictures for every shape, without the gate | Loses 1 to 3 points on check characters, where no pair picture fits better than the older practice images. Used only behind the gate |
# | Task 4: the likeliest pairs under the learned stock alone, frames of the font with new insides, the stock learned again with the networks' fit | No gain. Not used |
# | Task 3: a time shift of the response along the rhythm, steady rhythms in single neurons | Too small to use, or not there |
#
# **Limits**
# * The rehearsal hides a fifth more trials than the real task, so it should be slightly pessimistic. It uses the same recordings that we developed the method on.
# * Many settings were compared on the same 343 characters, so the last few tenths of the Task 4 test are optimistic.
# * The Task 4 test uses real characters with 5 repeats. The real shapes have 20 repeats, which helps, but shapes unlike any character would score lower.
# * The stock of parts and the gate were tested on 23 real shapes of mouse 1 and on 150 check characters per mouse. The gain on the real shapes is only two standard errors, and mouse 2 has no test on real shapes of its own.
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
# What we took from it, for the picture evidence of Tasks 1 to 3 and the response model of Task 4:
# * **NeuroCLIP**, the network that compares brain activity and pictures directly, with its training code and its OCF-based training loss.
# * **CrossMouse**, the visual model shared by both mice, with its calibrated likelihood score. The Task 4 response model has the same architecture. We trained it from nothing on ten recordings, the new session 6 included.
# * Correcting the shift of gaze between sessions, and averaging over small eye movements within a trial.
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
# | [Source Han Sans SC 2.005](https://github.com/adobe-fonts/source-han-sans) | Adobe | SIL Open Font License 1.1 | Rendering the unseen characters of Task 1 and most practice images of Task 4 |
# | [Plangothic 2.9.5795](https://github.com/Fitzgerald-Porthmouth-Koenigsegg/Plangothic_Project) (built on Source Han Sans) | The Plangothic Project | SIL Open Font License 1.1 | Practice images of Task 4: rare characters of the Unicode extensions |
# | [Noto fonts](https://github.com/google/fonts) (Sans Yi, Miao, Vai, Lisu, Linear A, Linear B, Cuneiform and others, Nushu, Serif Tangut, Serif Khitan Small Script) | The Noto project authors | SIL Open Font License 1.1 | Practice images of Task 4 from other scripts |
# | [NomNaTong 5.20](https://github.com/nomfoundation/font) | Vietnamese Nôm Preservation Foundation | MIT | Practice images of Task 4: Chữ Nôm characters |
# | [GlyphWiki](https://glyphwiki.org/), data file of December 26, 2026 | The GlyphWiki contributors | Free use, copying and distribution, with or without changes | Practice images of Task 4: glyphs, and stroke skeletons for the invented shapes |
# | [Table of common characters, Level 1](https://github.com/jaywcjlove/table-of-general-standard-chinese-characters) | jaywcjlove | MIT | The 300 characters missing from the training set |
# | [cjkvi-ids](https://github.com/cjkvi/cjkvi-ids) | CJKVI project, from CHISE data | GPLv2 | Listing the characters made of two parts |
#
# Built with PyTorch, NumPy, SciPy, Matplotlib and Pillow. The networks of Tasks 3 and 4 were partly trained on a rented GPU (one or two RTX 4090).
#
# ### Hosts
#
# **SiClink team**, for the dataset, the OCF metric, the example code, and the clear answers in the forum. They also publish a
# [baseline](https://github.com/SiClink/mouse-visual-reconstruction-baseline). None of its code is in this notebook or its dataset.
#
# Ours: recovering the order, the neighbour networks, the search for the unseen characters, the Task 2 and Task 3 decoders that use the order, the encoding-model decoders, the table of expected scores, the training of the Task 4 response model, its second training stage and error model, the Task 4 drawings, and the checks.
#
# The input dataset holds our answers, the recovered order and our own drawings. It contains no competition files.
# Competition data stays under the competition rules.
