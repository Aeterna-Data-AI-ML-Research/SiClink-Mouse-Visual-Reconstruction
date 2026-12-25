# %% [markdown]
# # SiClink: Task 3 decoder fusion and image generator (LB 63.180)
#
# This notebook rebuilds the submission that scored **63.18019** on the public leaderboard on 2026-12-23.
#
# | Part | Source | What happens here |
# |---|---|---|
# | Tasks 1 and 2 (8,216 images) | [v10 Open Solution](https://www.kaggle.com/code/shipeixing/siclink-v10-open-solution-lb-63-03739) by AlexBingo (`shipeixing`), LB 63.03739 | Rebuilt from the author's public dataset, pixels unchanged |
# | Task 3 (21,984 images) | Our decoders, plus the v10 images as weak extra evidence | Decoder scores are fused, then a small network draws each output image |
#
# Only Task 3 differs from v10. The leaderboard rose by 0.143, so Task 3 rose by about 0.43 points.
#
# **What is precomputed.** The decoders were trained on a Mac, not here. This notebook loads their scores for the test trials
# and does everything after that: fusion, image generation, packaging and checks. It runs on CPU without internet.
#
# **Credits.** This work stands on other people's public solutions, above all v10. Please upvote the originals. Full credits are in section 7.
#
# ## Contents
# 1. Setup and inputs
# 2. Rebuild v10 and check its fingerprint
# 3. Fuse the Task 3 decoders
# 4. Draw the images
# 5. Compare with the scored package, write and verify `submission.csv`
# 6. What worked and what did not
# 7. Credits and licences

# %% [markdown]
# ## 1. Setup and inputs
#
# Task 3 gives one 250 ms recording per character. There are 2 mice x 4 sessions, and each session shows all 2,748 training characters once.
# So every test trial has one correct answer among 2,748 known characters, and each character is used once per session.

# %%
import base64, csv, hashlib, io, json, math, os, time, zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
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
    assert hits, f"{name} not found. Attach the competition data and both datasets."
    return hits[0]


def full_set(p):
    with np.load(p) as z:
        return "images" in z and z["images"].shape == (N, 64, 64)


PICTURES = find("pictures.npz", full_set)
V10 = find("predictions_index.csv").parent
OURS = find("similarity.npy").parent
glyph_gray = np.load(PICTURES)["images"].astype("u1")
glyph = (glyph_gray >= 128).astype("f4")
print("characters :", PICTURES)
print("v10 release:", V10)
print("our scores :", OURS)
print("torch", torch.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 2. Rebuild v10 and check its fingerprint
#
# The v10 release stores each prediction either as an index into the training characters or as its own pixels.
# The author published a SHA-256 of all 30,200 images. The rebuild must match it before we continue.

# %%
V10_SHA = "b41c259ab337671394ea604a7e72ce3508b89a1e2da490625effceb06524ed61"
with np.load(V10 / "own_pixels.npz", allow_pickle=False) as z:
    own = dict(zip(z["sample_ids"].astype(str), z["images"].astype("u1")))
rows = list(csv.DictReader(open(V10 / "predictions_index.csv", encoding="utf-8")))
images, digest = {}, hashlib.sha256()
for r in rows:
    if r["kind"] == "pixels":
        x = own[r["sample_id"]]
    else:
        g = glyph_gray[int(r["char_idx"])]
        x = np.uint8(g >= 128) * 255 if r["form"] == "bin" else g
    images[r["sample_id"]] = x
    digest.update(x.tobytes())
assert len(images) == len(rows) == 30200
assert digest.hexdigest() == V10_SHA, "v10 rebuild does not match the author's fingerprint"
print("v10 rebuilt, fingerprint matches")

v10_task3 = np.stack([images[f"test_task3_pic{i}"] for i in range(8 * N)])
known = {g.tobytes() for g in glyph.astype(bool)}
v10_is_character = np.array([(x >= 128).tobytes() in known for x in v10_task3])
print(f"v10 Task 3: {v10_is_character.mean():.1%} are training characters, the rest are prototypes or generated images")

# %% [markdown]
# ## 3. Fuse the Task 3 decoders
#
# Each decoder gives every test trial a score for each of the 2,748 characters.
#
# | Group | What it is |
# |---|---|
# | `exp70` | Our earlier Task 3 decoder |
# | `cnn5`, `cnn10` | Our earlier CNN encoding models, with 5 ms and 10 ms bins |
# | `neuroclip` | Three models that place spikes and characters in one shared space. Architecture by the v10 author |
# | `crossmouse` | Two models that predict spikes from characters, trained on both mice together. Architecture by the v10 author |
#
# **Fusion.** The weights were learned on training data: models saw repeats 1 to 3 and decoded repeat 4.
#
# **v10 images as evidence.** We do not have the v10 scores, only the output images. A character that resembles the v10 image of a trial
# gets a small bonus. How much to trust such images was learned with a stand-in decoder on training data.
#
# **One character per trial.** Each session shows every character once. Alternating row and column normalisation (Sinkhorn) uses that.

# %%
GROUPS = ("exp70", "cnn5", "cnn10", "neuroclip", "crossmouse")
WEIGHTS = {  # decoder weights, in the order of GROUPS
    "mice1": [0.214, 0.136, 0.127, 0.416, 0.181],
    "mice2": [0.104, 0.099, 0.116, 0.373, 0.268],
}
IMAGE_WEIGHTS = {  # weight of the fused score, then of the similarity to the v10 image: 4 for characters, 3 for generated images
    "mice1": [0.972, 0.125, -0.077, 0.096, 0.130, 0.029, 0.076, -0.053],
    "mice2": [0.991, 0.125, -0.226, 0.350, 0.078, 0.038, -0.022, -0.139],
}


def blurred_unit(x, s):
    y = gaussian_filter(np.pad(x, ((0, 0), (4, 4), (4, 4))), (0, s, s)).reshape(len(x), -1)
    y -= y.mean(1, keepdims=True)
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-6)


BANK = [blurred_unit(glyph, s) for s in (1, 2, 4)]


def image_evidence(x, is_character):
    """Similarity of each v10 image to each character at three blur levels, with separate channels for generated images."""
    c = [torch.as_tensor(8 * blurred_unit(x, s) @ b.T) for s, b in zip((1, 2, 4), BANK)]
    c = torch.stack(c + [(c[0] / 8 > 0.97).float()])
    k = torch.as_tensor(is_character).float()[None, :, None]
    return torch.cat([c * k, c[:3] * (1 - k)])


def sinkhorn(L, n=40):
    v = torch.zeros(L.shape[1])
    for _ in range(n):
        u = -torch.logsumexp(L + v, 1)
        v = -torch.logsumexp(L + u[:, None], 0)
    return torch.softmax(L + v, 1)


posterior, trial_ids = [], []
for m in MICE:
    for s in range(1, 5):
        with np.load(OURS / f"scores_{m}_session{s}.npz") as z:
            ids = z["ids"].astype(str)
            L = [torch.as_tensor(z[g].astype("f4")) for g in GROUPS]
        q = sum(w * (l - torch.logsumexp(l, 1, keepdim=True)) for w, l in zip(WEIGHTS[m], L))
        pos = np.array([int(i.split("pic")[1]) for i in ids])
        e = image_evidence(v10_task3[pos].astype("f4") / 255, v10_is_character[pos])
        w = IMAGE_WEIGHTS[m]
        p = sinkhorn(w[0] * q + sum(a * b for a, b in zip(w[1:], e)))
        assert abs(float(p.sum(0).mean()) - 1) < 1e-3
        posterior.append(p.numpy().astype("f2"))
        trial_ids.append(ids)
        print(f"{m} session {s}: mean confidence in the first choice {float(p.amax(1).mean()):.3f}", flush=True)
assert len({i for x in trial_ids for i in x}) == 8 * N

# %% [markdown]
# ## 4. Draw the images
#
# The first choice is often wrong: on training data the decoder names the right character in about 8% of single trials.
# The metric (OCF) rewards overlapping strokes, so an image that keeps the strokes shared by the likely characters scores better than a wrong guess.
#
# A small U-Net (295k parameters) draws that image. Its inputs are:
# * the average pixels, stroke directions and edges of all characters, weighted by the posterior;
# * how certain the posterior is;
# * the best single character, and the average of the characters similar to it.
#
# It was trained on posteriors only and never saw a correct answer: training targets are drawn from the posterior itself.
# When the decoder is confident it returns a clean character.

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
print("generator parameters:", sum(p.numel() for p in net.parameters()))

task3, first_choice = {}, {}
for r, (P, ids) in enumerate(zip(posterior, trial_ids)):
    out, best = [], []
    for i in range(0, N, 64):
        x, b = network_input(torch.as_tensor(P[i:i + 64].astype("f4")))
        out.append((net(x) * 255).round().byte().numpy())
        best.append(b.numpy())
    out = np.concatenate(out)
    assert out.shape == (N, 64, 64) and (out.max((1, 2)) >= 128).all()
    task3.update(zip(ids, out))
    first_choice.update(zip(ids, np.concatenate(best)))
    print(f"recording {r + 1}/8 drawn, {time.time() - T0:.0f} s", flush=True)

# %% [markdown]
# Examples from the test set. Top row: best single character. Bottom row: the image we submit. Trials go from the least certain (left) to the most certain (right).

# %%
import matplotlib.pyplot as plt

conf = np.concatenate([p.max(1) for p in posterior]).astype("f4")
flat = np.concatenate(trial_ids)
pick = flat[np.argsort(conf)[np.linspace(0, len(conf) - 1, 12).astype(int)]]
fig, ax = plt.subplots(2, 12, figsize=(15, 2.8))
for k, i in enumerate(pick):
    ax[0, k].imshow(glyph[first_choice[i]], cmap="gray", vmin=0, vmax=1)
    ax[1, k].imshow(task3[i], cmap="gray", vmin=0, vmax=255)
    ax[0, k].set_title(f"{conf[np.flatnonzero(flat == i)[0]]:.2f}", fontsize=9)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.savefig(WORK / "examples.png", dpi=80)
plt.show()

# %% [markdown]
# ## 5. Compare with the scored package, write and verify `submission.csv`
#
# The scored package was made on an Apple GPU. This notebook runs on another processor, so a few gray levels can differ by rounding,
# and in a handful of near-ties another character wins. In our test run on a second processor, 99.5% of the pixels were identical and 6 of 21,984 images differed visibly.
# `reference_task3.npz` holds the scored Task 3 pixels. It is used only for this comparison and is not copied into the output.

# %%
reference = np.load(OURS / "reference_task3.npz")["images"]
ours = np.stack([task3[f"test_task3_pic{i}"] for i in range(8 * N)])
diff = np.abs(ours.astype(int) - reference.astype(int))
check = dict(pixels_identical=float((diff == 0).mean()), pixels_within_2=float((diff <= 2).mean()), mean_difference=float(diff.mean()),
             images_with_a_gap_above_32=int((diff.max((1, 2)) > 32).sum()), largest_difference=int(diff.max()))
print("Task 3 against the scored package (0-255 scale):", json.dumps(check, indent=1))
assert check["mean_difference"] < 0.5, "Task 3 does not reproduce the scored package"
del reference, diff

for i in range(8 * N):
    images[f"test_task3_pic{i}"] = ours[i]
order = [f"test_{t}_pic{i}" for t, n in (("task1", 2720), ("task2", 5496), ("task3", 21984)) for i in range(n)]
assert set(order) == set(images) and len(order) == 30200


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
sha, sha12, seen = hashlib.sha256(), hashlib.sha256(), 0
with open(WORK / "submission.csv", newline="") as f:
    for r, i in zip(csv.DictReader(f), order):
        x = Image.open(io.BytesIO(base64.b64decode(r["prediction"])))
        assert r["sample_id"] == i and x.format == "PNG" and x.mode == "L" and x.size == (64, 64)
        x = np.asarray(x)
        assert (x == images[i]).all()
        sha.update(x.tobytes())
        if "task3" not in i:
            sha12.update(x.tobytes())
        seen += 1
assert seen == 30200
report = dict(rows=seen, pixel_sha256=sha.hexdigest(), tasks_1_2_pixel_sha256=sha12.hexdigest(), task3_check=check, seconds=round(time.time() - T0))
(WORK / "report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

# %% [markdown]
# ## 6. What worked and what did not
#
# Scores are Task 3 OCF on training data (repeats 1 to 3 decode repeat 4, 21,984 trials). Rows marked * use an approximate scorer.
#
# **Worked**
#
# | Step | Score after it |
# |---|---:|
# | Our earlier decoders (`exp70` + CNNs) * | 23.18 |
# | + NeuroCLIP * | 24.40 |
# | + CrossMouse * | 24.77 |
# | + better glyph similarity table for choosing outputs * | 24.90 |
# | + second NeuroCLIP model, trained with the Task 1 trials as extra characters * | 25.17 |
# | + second CrossMouse model | 25.23 |
# | + image generator instead of the best character | 26.17 |
# | + fine-tuned generator | **26.28** |
#
# The v10 author reports 25.64 for the Task 3 inside v10, on their own validation.
#
# **Did not work**
#
# | Idea | Result |
# |---|---|
# | Correcting v10 in Task 1 | Our other recordings supported v10 in nearly every disagreement. Two likely corrections in 2,720 |
# | Adding our Task 2 scores to the v10 Task 2 answers | 0.6 points worse, on 8 of 8 held-out days |
# | Estimating accuracy without labels by comparing two decoders | Said 94%, the truth was 10 to 37%. Both read the same spikes, so they make the same mistakes |
# | First image generator, without the best character as input | 0.15 points worse than the best character. It blurred trials that were already clear |
# | Recovering the order in which characters were shown | The order is the same in every session and for both mice, but our simple decoder could not recover it |
# | Forecasting the leaderboard | We expected 63.3 to 63.6 and got 63.18. We had applied another team's validation-to-leaderboard ratio to our own gain |
#
# **Limits**
# * The packaged Task 3 also uses NeuroCLIP models trained on all four repeats, and the v10 images. Neither can be scored on training data.
# * The Task 1 trials used as extra training characters are test recordings with our own predicted labels.
# * Tasks 1 and 2 are another team's predictions. The hosts have said that reusing predictions one cannot reproduce does not meet the prize
#   standard ([discussion](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/767644)).
#
# ## 7. Credits and licences
#
# **AlexBingo (`shipeixing`), SiClink v10 Open Solution.**
# [Notebook](https://www.kaggle.com/code/shipeixing/siclink-v10-open-solution-lb-63-03739) and
# [dataset](https://www.kaggle.com/datasets/shipeixing/siclink-v10-lb63-03739-open-solution). This is the foundation of the notebook:
# * all Task 1 and Task 2 predictions, licensed CC BY 4.0, pixels unchanged;
# * the Task 3 predictions, CC BY 4.0, used as evidence. Every Task 3 image here is new;
# * the NeuroCLIP and CrossMouse architectures, training code and gaze-shift alignment, Apache-2.0. We ported them to Apple GPU, added the
#   Task 1 trials as extra classes, and trained our own weights;
# * the idea of drawing low-confidence outputs with a small OCF-trained network.
#
# **mufasasimon**, [SiClink | Identify, don't generate | LB 35.717](https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717).
# The idea that this task is about identifying characters, which our earlier decoders grew from.
#
# **SiClink team**, for the dataset, the OCF metric and the example code.
#
# Ours: the `exp70` and CNN decoders, the fusion, the similarity table, the image generator in this form, and the checks.
#
# The input dataset holds decoder scores, generator weights and our own output images. It contains no competition files.
# Competition data stays under the competition rules.
