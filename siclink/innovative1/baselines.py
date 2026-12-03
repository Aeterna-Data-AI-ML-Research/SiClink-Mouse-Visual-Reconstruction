"""Rebuild the locked decoder inputs and nested held-day and repeat inputs."""

import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import prepare_stimuli, read_recording
from scripts.exp40_portable import pair_utility_matrix
from scripts.exp69_contrastive_retrieval import corrected_utility, episodes, train_model
from scripts.exp70_union_reranker import inner_net, ranker, rescore
from scripts.exp76_t2 import evidence
from scripts.exp74_t2 import time_bank
from scripts.exp79_font_raster import render
from siclink.validation import make_fold_splits


ROOT = Path("data/official_dataset")
RUNS = Path("runs")
CACHE = Path(".cache_tmp")
MICE = ("mice1", "mice2")


@dataclass
class Block:
    values: np.ndarray
    truth: np.ndarray
    probabilities: bool = False
    input_counts: np.ndarray | None = None
    shortlist: np.ndarray | None = None
    fit: tuple = ()
    mouse: str = ""
    day: str = ""

    def incumbent(self, tau):
        return self.values if self.probabilities else posterior(self.values, tau)


@lru_cache(maxsize=1)
def catalog_data():
    images = np.load(ROOT / "train/pictures.npz", allow_pickle=False)["images"]
    entries = json.loads((ROOT / "catalog.json").read_text())["blocks"]
    return images, entries, make_fold_splits(images, seed=0)


@lru_cache(maxsize=8)
def recording(mouse, day):
    _, entries, _ = catalog_data()
    entry = next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, day))
    raw, _ = read_recording(ROOT, entry)
    assert raw.shape[0:2] == (2748, 4)
    return raw


def exp85(fold):
    archive = json.loads((RUNS / "exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    with np.load(CACHE / f"exp84_v3/cache_decode_f{fold}.npz", allow_pickle=False) as data:
        data = dict(data)
    ids = data["unseen"]
    images, _, _ = catalog_data()
    codes = np.load(RUNS / "exp56_render_transfer/mapping.npz", allow_pickle=False)["code"]
    config = json.loads((RUNS / "exp79_font_raster/high_resolution/config.json").read_text())["config"]
    raster = (render(codes[ids], config) >= 128).astype("B") * 255
    folder = "exp40_expected_utility" if fold == 0 else "exp44_unseen_utility"
    gallery = raster
    if fold in (4, 5):
        gallery = np.load(RUNS / "exp56_render_transfer/rendered.npz", allow_pickle=False)["published"].reshape(2, 340, 64, 64)[fold - 4]
    with np.load(RUNS / folder / f"forest_f{fold}.npz", allow_pickle=False) as forest:
        utility = pair_utility_matrix(gallery, dict(forest))
    base = data["logits"]
    neural = np.load(CACHE / f"exp85_stage1/L84_f{fold}_cpu.npy", allow_pickle=False)

    def standard(logits):
        x = logits.astype("d")
        return (x - x.mean(1, keepdims=True) - x.mean(0) + x.mean()).astype("f").std()

    neural = (neural.astype("d") * (np.mean([standard(x) for x in base]) /
              max(np.mean([standard(x) for x in neural]), 1e-6))).astype("f")
    blocks = []
    for old, addition, (m, _), truth in zip(base, neural, data["msi"], data["truth"]):
        alpha = archive["selects"]["iso"][MICE[m]]["alpha"]
        mix = ((1 - alpha) * old.astype("d") + alpha * addition.astype("d")).astype("f").astype("d")
        fused = (mix * (old.astype("d").std() / (mix.std() + 1e-6))).astype("f")
        blocks.append(Block(fused, truth, mouse=MICE[m]))
    assert len(blocks) == 8 and len(ids) == 340
    expected = next(r["mean_ocf"] for r in archive["table"] if r["task"] == f"T1_f{fold}" and r["arm"] == "Arm_B_iso")
    return blocks, utility, raster, images[ids], expected


@dataclass
class ClosedFold:
    fold: int

    @cached_property
    def split(self):
        return catalog_data()[2][self.fold]

    @cached_property
    def ids(self):
        assert (len(self.split.seen_targets), len(self.split.unseen_targets)) == (2408, 340)
        return self.split.seen_targets

    @cached_property
    def pixels(self):
        return (catalog_data()[0][self.ids] >= 128).astype("B") * 255

    @cached_property
    def kernel(self):
        return prepare_stimuli(self.pixels, catalog_data()[0][self.split.unseen_targets])[0]

    @cached_property
    def utility2(self):
        return np.load(RUNS / "exp40_expected_utility" / f"utility_f{self.fold}.npy", mmap_mode="r")

    @cached_property
    def utility3(self):
        with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{self.fold}.npz") as f:
            return corrected_utility(self.utility2, dict(f))

    @cached_property
    def ink(self):
        x = self.pixels.reshape(len(self.ids), 16, 4, 16, 4).mean((2, 4)).reshape(len(self.ids), -1).astype("f")
        x -= x.mean(0)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        return torch.from_numpy(x * 16)

    def t2(self, inner, skip=0):
        days = [*self.split.train_sessions, self.split.heldout_session]
        for i, mouse in enumerate(MICE):
            raw = [recording(mouse, day)[self.ids] for day in days]
            for k in (range(3) if inner else (3,)):
                if inner and i*3 + k < skip:
                    continue
                ix = [j for j in range(3) if j != k]
                train = tuple(raw[j][:, :3] for j in ix)
                trial = raw[k]
                if not inner:
                    with np.load(CACHE / f"exp91_t2_4fold/L76_{mouse}_f{self.fold}.npz") as saved:
                        logits = saved["L_match"]
                else:
                    path = CACHE / "inn1_t2_oof" / f"{mouse}_f{self.fold}_hold{k}.npy"
                    if path.exists():
                        logits = np.load(path, allow_pickle=False)
                    else:
                        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
                        fit, filters = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
                        # Both pairs come from the inner target day, absent from encoder fitting.
                        q, y = time_bank(trial, np.mean(profiles, axis=0))
                        _, logits = evidence(fit, filters, q, y, self.kernel, train, trial, self.pixels,
                                             1600 + 20*self.fold + 3*i + k)
                        path.parent.mkdir(exist_ok=True, parents=True)
                        tmp = path.with_suffix(".partial")
                        with tmp.open("wb") as handle:
                            np.save(handle, logits)
                        tmp.replace(path)
                assert logits.shape == (2408, 2408)
                yield Block(logits, np.arange(2408), fit=train, input_counts=trial, mouse=mouse, day=days[k])

    def t3(self, inner):
        days = self.split.train_sessions
        for i, mouse in enumerate(MICE):
            raw = [recording(mouse, day)[self.ids] for day in days]
            outer_train = [x[:, :3] for x in raw]
            seed = 690 + 2*self.fold + i + 1
            if not inner:
                reranker = ranker(outer_train, self.kernel, self.ink, seed+1000)
                net, _ = train_model(outer_train, self.kernel, self.ink, seed)
            for k in (range(3) if inner else (3,)):
                train = tuple(np.delete(x, k, axis=1) for x in outer_train) if inner else tuple(outer_train)
                queries = [x[:, k:k+1] for x in raw]
                if inner:
                    net = inner_net(train, self.ink, seed+1000+k)
                for j, (q, g, base) in enumerate(episodes(train, queries, self.kernel)):
                    with torch.no_grad():
                        other = posterior(net(q, g, self.ink).numpy(), 0.36)
                    if inner:
                        logs = [np.log(np.maximum(p, 1e-30)) for p in (base, other)]
                        probs = softmax(0.85*logs[0] + 0.15*logs[1], axis=1)
                    else:
                        probs, _ = rescore(reranker, base, other, q.numpy(), g.numpy())
                    assert probs.shape == (2408, 2408)
                    merged = np.concatenate([np.argpartition(p, -200, axis=1)[:, -200:] for p in (base, other)], axis=1)
                    indices = merged[np.arange(len(merged))[:, None], np.argsort(
                        -probs[np.arange(len(probs))[:, None], merged], axis=1, kind="stable")]
                    # Rank each unique member of the original union by the final posterior.
                    distinct = np.zeros_like(probs, dtype=bool)
                    distinct[np.arange(len(indices))[:, None], indices] = True
                    ranked = np.argpartition(np.where(distinct, probs, -1), -200, axis=1)[:, -200:]
                    yield Block(probs, np.arange(2408), probabilities=True, input_counts=queries[j],
                                shortlist=ranked, fit=train, mouse=mouse, day=days[j])
