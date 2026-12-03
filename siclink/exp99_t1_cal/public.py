"""Recover exp85's public half logits with NumPy, checking against its frozen picks."""

import io
import json
import pickle
import sys
import zipfile
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit

from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp99_t1_cal.audit import (
    CACHE, MICE, OUT, READ, ROOT, RUNS, array, assignments, atomic, centered,
    exact, hi_res, posterior, scaled,
)

BAG = READ / "exp85_refit2748_local"
WINDOWS = ((2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25))


def load_parameters(path):
    """Read just the named checkpoint tensors without importing the training runtime."""
    with zipfile.ZipFile(path) as archive:
        index = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        folder = index.removesuffix("data.pkl")

        def rebuild(storage, offset, shape, stride, _grad, _hooks):
            return np.ndarray(shape, dtype="f4", buffer=storage, offset=offset*4,
                              strides=tuple(s*4 for s in stride))

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                allowed = {
                    ("collections", "OrderedDict"): OrderedDict,
                    ("torch._utils", "_rebuild_tensor_v2"): rebuild,
                    ("torch", "FloatStorage"): "float32",
                    ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
                    ("numpy", "ndarray"): np.ndarray,
                    ("numpy", "dtype"): np.dtype,
                    ("_codecs", "encode"): lambda value, encoding: value.encode(encoding),
                }
                return allowed[module, name]

            def persistent_load(self, obj):
                kind, dtype, key, device, count = obj
                assert (kind, dtype) == ("storage", "float32") and key.isdecimal()
                data = archive.read(f"{folder}data/{key}")
                assert len(data) == count * 4
                return data

        return Reader(io.BytesIO(archive.read(index))).load()["state"]


def conv(x, filters):
    channels = filters.shape[0]
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    patches = sliding_window_view(padded, (3, 3), axis=(1, 2))
    product = patches.reshape(-1, filters[0].size) @ filters.reshape(channels, -1).T
    return product.reshape(*x.shape[:3], channels)


def norm(x, weight, bias):
    view = x.reshape(*x.shape[:3], 8, 6)
    dims = (1, 2, 4)
    zero = view - view.mean(dims, keepdims=True)
    value = zero / np.sqrt(np.mean(zero**2, axis=dims, keepdims=True) + 1e-5)
    return value.reshape(x.shape) * weight + bias


def core(images, weights):
    def layer(x, conv_name, norm_name):
        return norm(conv(x, weights[conv_name+".weight"]),
                    weights[norm_name+".weight"], weights[norm_name+".bias"])

    x = layer(images, "core.stem.0", "core.stem.1")
    x *= expit(x)
    x = x.reshape(len(x), 24, 2, 24, 2, 48).mean((2, 4))
    for i in range(3):
        name = f"core.blocks.{i}"
        y = layer(x, name+".conv1", name+".n1")
        y *= expit(y)
        x += layer(y, name+".conv2", name+".n2")
    return x


def readout(feature, weights, mouse, session):
    prefix = f"readouts.{mouse}.{session}."
    p = {name:weights[prefix+name] for name in ("xy", "log_sig", "channel", "proj_a", "proj_b")}
    axis = 2 * (np.arange(24, dtype="f")+0.5)/24 - 1
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    center = np.tanh(p["xy"]).clip(-.98, .98)
    sig = (np.logaddexp(0, p["log_sig"]) + .05).clip(.05, .8)[:, None]
    g = np.exp(-.5 * (((xx.ravel()-center[:, :1])/sig)**2 +
                      ((yy.ravel()-center[:, 1:])/sig)**2))
    g /= g.sum(1, keepdims=True) + 1e-8
    spatial = ((feature.reshape(len(feature), 576, 48).transpose(0, 2, 1) @ g.T)
               .transpose(0, 2, 1) * p["channel"])
    spatial -= spatial.mean(2, keepdims=True)
    spatial /= np.sqrt(np.mean(spatial**2, 2, keepdims=True) + 1e-5)
    mid = np.einsum("buc,ucr->bur", spatial, p["proj_a"])
    delta = np.einsum("bur,urw->buw", mid, p["proj_b"]).clip(-4, 4)
    return np.exp((weights[f"log_mu_base.{mouse}"][session] + delta).clip(-9, 4))


def save_cache(path, **values):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.savez(out, **values)
    tmp.replace(path)


def averaged_rates():
    gallery = array(BAG/"g16_pub_hires.npy").transpose(0, 2, 3, 1)
    assert gallery.shape == (340, 48, 48, 16)
    rates = []
    for f in range(5):
        path = CACHE / f"public_rates_f{f}.npz"
        if not path.exists():
            weights = load_parameters(BAG/f"fold{f}.pt")
            values = {}
            for start in range(0, len(gallery), 16):
                block = core(gallery[start:start+16], weights)
                for mouse in MICE:
                    for s in range(4):
                        values.setdefault(f"{mouse}_{s}", []).append(readout(block, weights, mouse, s))
            save_cache(path, **{k:np.concatenate(v) for k,v in values.items()})
            print(f"CPU checkpoint: exp85 bag member {f+1}/5", flush=True)
        with array(path) as z:
            rates.append(dict(z))
    return {key:np.mean([fold[key] for fold in rates], 0) for key in rates[0]}


def likelihood(raw, rates, unit_weight):
    counts = np.stack([raw[..., a:b].sum(-1) for a,b in WINDOWS], axis=-1).astype("d")
    mu = np.maximum(rates.astype("d"), 1e-4)
    count_weighted = (counts * unit_weight[:, None]).reshape(len(counts), -1)
    flat_mu = mu.reshape(len(mu), -1)
    expected = (mu * unit_weight[:,None]).sum((1,2))
    total = count_weighted.sum(1, keepdims=True)
    gain = (total/expected).clip(.25, 4)
    return (count_weighted @ np.log(flat_mu).T + total*np.log(gain) - gain*expected).astype("f")


def fused_logits(rates, stored):
    root = ROOT / "data/official_dataset"
    catalog = json.loads((root/"catalog.json").read_text())["blocks"]
    ref = json.loads((RUNS/"exp85_v4_audit/stage1/REPORT_stage1.json").read_text())["selects"]["iso"]
    lead = [array(BAG/f"public_L79_R10{x}.npy") for x in "ab"] + [stored["logits"]]
    output = [[], [], []]
    with array(BAG/"rel_2748_power05.npz") as rel:
        for i, (m, s) in enumerate(stored["msi"]):
            mouse = MICE[int(m)]
            key = f"session{1+int(s)}"
            entry = next(e for e in catalog if e.get("task")=="task1" and
                         e["mouse"]==mouse and e["session"]==key)
            d = load_block(root/entry["path"], entry["n_units"], [(a,a+1) for a in range(25)])
            np.testing.assert_array_equal(np.diff(d["gp"]), 20)
            raw = d["X"].reshape(340, 20, entry["n_units"], 25)
            alpha = ref[mouse]["alpha"]
            for j, trial in enumerate((slice(0,10), slice(10,20), slice(0,20))):
                l = lead[j][i]
                twin = likelihood(raw[:,trial].mean(1), rates[f"{mouse}_{s}"], rel[mouse].astype("d"))
                twin = (twin.astype("d") * (centered(l).std()/(centered(twin).std()+1e-6))).astype("f")
                mix = ((1-alpha)*l.astype("d") + alpha*twin.astype("d")).astype("f").astype("d")
                output[j].append((mix*l.astype("d").std()/(mix.std()+1e-6)).astype("f"))
            print(f"CPU checkpoint: public block {mouse}/{key}", flush=True)
    return np.asarray(output)


def choose(l, u, tau, strength, weight, n, seed, pool):
    p = posterior(l, tau)
    if n:
        work = scaled(l).astype("d")
        a = assignments(work, strength*tau, n, seed, pool)
        p = (1-weight)*p + weight*a
    return (p @ u.T).argmax(1)


def run():
    assert "torch" not in sys.modules
    report_path = OUT / "REPORT_t1_gumbel_cal.json"
    report = json.loads(report_path.read_text())
    prior = json.loads((RUNS/"innovative1/INN1_A_t1_audit.json").read_text())
    with array(BAG/"public_L79_R20.npz") as z:
        stored = {k:z[k] for k in ("logits", "util", "msi")}
    path = CACHE/"public_exp85_logits.npz"
    if not path.exists():
        save_cache(path, logits=fused_logits(averaged_rates(), stored))
    with array(path) as z:
        fused = z["logits"]
    with array(BAG/"public_bundle_meta.npz") as z:
        pix_path = CACHE/"public_png_bank.npz"
        if not pix_path.exists():
            save_cache(pix_path, pixels=hi_res(z["codes"]))
    with array(pix_path) as z:
        pixels = z["pixels"]
    u = stored["util"]
    names = ("shipped_sk_0.22", "tuned_sinkhorn", "gumbel_blend_r4_k64", "gumbel_blend_r16_k256")
    base = np.asarray([[(posterior(l,.22)@u.T).argmax(1) for l in blocks] for blocks in fused])
    old_report = json.loads((RUNS/"exp85_refit2748/REPORT_split_half_R20_n2748.json").read_text())
    with array(BAG/"public_R20_choices.npz") as z:
        previous_rows = int(np.sum(base[2] == z["Arm_B_iso"].reshape(8,340)))
        old_l79 = z["exp79_base"].reshape(8,340)
    def r20_fingerprint(picks, original):
        return {"unique":int(len(np.unique(picks))),"changed_vs_exp79":int((picks!=original).sum())}
    half = {m:float((base[0,i*4:(i+1)*4]==base[1,i*4:(i+1)*4]).mean()) for i,m in enumerate(MICE)}
    expected = {m:old_report["table"]["Arm_B_iso"][m]["split_half_agree"] for m in MICE}
    observed_r20 = {m:r20_fingerprint(base[2,4*i:4*i+4], old_l79[4*i:4*i+4]) for i,m in enumerate(MICE)}
    packaged = json.loads((RUNS/"exp85_refit2748/REPORT_package.json").read_text())["gate_vs_exp79_task1"]
    expected_r20 = {m:{"unique":packaged[f"task1/{m}"]["unique_glyphs"],
                      "changed_vs_exp79":packaged[f"task1/{m}"]["n_changed"]} for m in MICE}
    report["public"]["parity"] = {"r20_matching_rows_vs_older_bag":previous_rows, "r20_rows":2720,
                                  "r20_package_fingerprint":observed_r20,
                                  "expected_r20_package_fingerprint":expected_r20,
                                  "r10_agreement":half,"expected_r10_agreement":expected}
    with array(BAG/"public_R20_choices.npz") as z:
        assert previous_rows < 2720 and old_l79.shape == z["Arm_B_iso"].shape
    report["public"]["status"] = "validated_n2748_decoder_pending_exact_pairs"
    atomic(report_path, report)
    assert expected_r20 == observed_r20 and expected == half, report["public"]["parity"]

    memo = np.full((340,340), np.nan)
    def public_metrics(decisions, base, executor):
        result = {}
        for i,m in enumerate(MICE):
            rows = slice(4*i,4*i+4)
            a,b,c = decisions[:,rows].reshape(3,-1)
            old = base[2,rows].ravel()
            half_ocf = exact([a], b, pixels, pixels, memo, executor).mean()
            agreement = float((a==b).mean())
            flips = float((c!=old).mean())
            all_ocf = exact([c], old, pixels, pixels, memo, executor).mean()
            result[m] = {"agreement_10v10":agreement,"ocf_10v10":float(half_ocf),
                         "unique_r20":int(len(np.unique(c))),"r20_flip_pct":100*flips,
                         "r20_ocf_vs_shipped":float(all_ocf),
                         "r20_changed_only_ocf":float(memo[c[c!=old],old[c!=old]].mean()) if flips else None}
        return result

    with ThreadPoolExecutor(max_workers=4) as ap, ProcessPoolExecutor(max_workers=4) as cp:
        results = {names[0]:public_metrics(base,base,cp)}
        # Public has no labels. Combine the two frozen R16 rules at the posterior level.
        for name in names[1:]:
            decisions = []
            for j, blocks in enumerate(fused):
                picks = []
                for i,l in enumerate(blocks):
                    if name == names[1]:
                        picked = choose(l,u,.08,0,0,0,2026,ap)
                    elif name == names[2]:
                        _, scale, strength, weight = prior["frozen_blend"]
                        tau = scale*.22
                        seed = 23800+10*j+i
                        # Historical assignments used float32 scaled logits.
                        a = assignments(scaled(l)*np.float32(1/tau), strength, 64, seed, ap)
                        picked = (((1-weight)*posterior(l,tau)+weight*a)@u.T).argmax(1)
                    else:
                        work = scaled(l).astype("d")
                        z = []
                        for f in ("4", "5"):
                            tau, strength, weight = report["r16"][f]["gumbel"]
                            a = assignments(work, round(tau*strength,9), 256, 2026+i, ap)
                            z.append((1-weight)*posterior(l,tau)+weight*a)
                        picked = ((.5*(z[0]+z[1]))@u.T).argmax(1)
                    picks.append(picked)
                decisions.append(picks)
            results[name] = public_metrics(np.asarray(decisions), base, cp)
            print(f"CPU checkpoint: {name} public exact OCF", flush=True)
            report["public"]["decoders"] = results
            atomic(report_path,report)
    assert "torch" not in sys.modules
    report["public"].update({"status":"completed_n2748_cpu_numpy","reason":None,
        "gumbel_r16_public_rule":"Equal mean of the two frozen f4/f5 posterior rules, K=256 per rule.",
        "ocf_direction":"half-A prediction against half-B; R20 new prediction against shipped"})
    for f, block in report["r16"].items():
        recorded = prior["r16"][f]["f0_frozen"]["base"]["ocf"]
        recomputed = block["decoders"]["shipped_sk_0.22"]["mean"]
        block["shipped_baseline_parity"] = {"archived_ocf":recorded, "abs_delta":abs(recorded-recomputed)}
        assert abs(recorded-recomputed)<1e-4
    atomic(report_path,report)


if __name__ == "__main__":
    run()
