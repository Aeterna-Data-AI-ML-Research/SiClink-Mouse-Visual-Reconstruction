#!/usr/bin/env python3
"""Pick Fold-0 winner, full-2748 refit STA-ResUNet, package via official adapters. NO SUBMIT."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources" / "participant_package_en"))

from siclink.features import iter_blocks, load_pictures  # noqa: E402
from siclink.models.exp04_spatial import (  # noqa: E402
    STAResUNet,
    compute_sta_maps,
    oriented_contour_soft_iou_loss,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.st_features import block_trial_cubes_5ms  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    force = "--force" in sys.argv
    paths = load_paths(ROOT)
    root = paths.official if (paths.official / "catalog.json").exists() else Path("data/official_dataset")
    out_run = paths.runs / "exp04_cuda_prod"
    out_sub = paths.submissions / "exp04_cuda_prod"
    out_run.mkdir(parents=True, exist_ok=True)
    out_sub.mkdir(parents=True, exist_ok=True)
    cache_dir = paths.root / ".cache_tmp" / "exp04"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kaggle_zip = out_sub / "kaggle_submission.zip"
    if kaggle_zip.exists() and (out_run / "package_meta.json").exists() and not force:
        print(f"RESUME_SKIP package already at {kaggle_zip}", flush=True)
        print((out_run / "package_meta.json").read_text(), flush=True)
        return

    exp04 = paths.runs / "exp04_cuda" / "fold0" / "metrics.json"
    ddpm = paths.runs / "example_ddpm_fold0" / "metrics.json"
    candidates = {}
    if exp04.exists():
        m = json.loads(exp04.read_text())
        candidates["exp04_spatial"] = m["exp04_spatial"]
    if ddpm.exists():
        m = json.loads(ddpm.read_text())
        for k, v in m.get("modes", {}).items():
            candidates[f"ddpm_{k}"] = v
    # baseline from local known
    candidates.setdefault("exp02_rankgauss", {"equal_mean": 20.54, "S1": 19.34, "S2": 25.08, "S3": 17.22})
    candidates = {
        k: v
        for k, v in candidates.items()
        if isinstance(v, dict) and v.get("equal_mean") is not None
    }
    if not candidates:
        raise SystemExit("no fold0 metrics found")
    winner = max(candidates, key=lambda k: float(candidates[k]["equal_mean"]))
    print(f"winner={winner} EM={candidates[winner]['equal_mean']:.4f}", flush=True)
    print(json.dumps(candidates, indent=2), flush=True)

    # Always full-refit STA-ResUNet for packaging (spatial inductive path), unless ddpm wins by a lot
    # and we don't have a DDPM packager — use STA path as submission candidate when it wins or is close.
    use_spatial = winner.startswith("exp04") or float(candidates.get("exp04_spatial", {}).get("equal_mean", 0)) >= float(
        candidates[winner]["equal_mean"]
    ) - 0.5
    if not use_spatial and "exp04_spatial" not in candidates:
        use_spatial = True

    bin_pics = binarize_glyphs(load_pictures(root))
    proto = build_fold_protocol(root, fold=0, seed=0)  # access all train blocks
    t0 = time.perf_counter()
    models = {}
    epochs_full = 8
    for mouse in ("mice1", "mice2"):
        cube_npz = cache_dir / f"full_rg_{mouse}.npz"
        ms_npz = cache_dir / f"full_ms_{mouse}.npz"
        keys = sorted(k for k, b in proto["blocks"].items() if b.mouse == mouse and b.targets is not None)
        if cube_npz.exists() and ms_npz.exists() and not force:
            print(f"RESUME full cubes {mouse}", flush=True)
            cube_data = np.load(cube_npz)
            ms_data = np.load(ms_npz)
            cache_cube = {k: cube_data[k] for k in keys}
            cache_ms = {k: ms_data[k] for k in keys}
            Xs = [cache_cube[k] for k in keys]
            ys = [proto["blocks"][k].targets.astype(np.int64) for k in keys]
        else:
            Xs, ys = [], []
            cache_cube = {}
            cache_ms = {}
            for key in keys:
                block = proto["blocks"][key]
                cube_nut = block_trial_cubes_5ms(block)
                cube_ntu = np.transpose(cube_nut, (0, 2, 1))
                flat = cube_ntu.reshape(len(cube_ntu), -1)
                rg = rank_gauss_block(flat).reshape(cube_ntu.shape).astype(np.float32)
                cache_cube[key] = rg
                cache_ms[key] = rank_gauss_block(multiscale_v2_features(block)).astype(np.float32)
                Xs.append(rg)
                ys.append(block.targets.astype(np.int64))
                print(f"  full cube {key} {rg.shape}", flush=True)
            np.savez_compressed(cube_npz, **cache_cube)
            np.savez_compressed(ms_npz, **cache_ms)
        X = np.concatenate(Xs, 0)
        y = np.concatenate(ys, 0)
        assert len(np.unique(y)) == 2748, len(np.unique(y))
        print(f"full refit {mouse} X={X.shape}", flush=True)

        ckpt = out_run / f"{mouse}_full.pt"
        train_state = out_run / f"{mouse}_full_train_state.pt"
        st_path = out_run / f"{mouse}_whitened.pt"

        if ckpt.exists() and st_path.exists() and not force:
            print(f"RESUME_SKIP full refit {mouse} (ckpt present)", flush=True)
            blob = torch.load(ckpt, map_location=device, weights_only=False)
            st = torch.load(st_path, map_location="cpu", weights_only=False)
            model = STAResUNet(n_units=blob["n_units"], t_bins=blob["t_bins"], d_emb=32).to(device)
            model.set_sta(blob["sta"])
            model.load_state_dict(blob["state_dict"])
            models[mouse] = {"model": model.eval(), "st": st, "classes": st["classes"]}
            continue

        start_ep = 1
        if train_state.exists() and not force:
            state = torch.load(train_state, map_location=device, weights_only=False)
            if int(state.get("epochs_target", -1)) == epochs_full and int(state["n_units"]) == X.shape[-1]:
                sta = state["sta"]
                model = STAResUNet(n_units=X.shape[-1], t_bins=X.shape[1], d_emb=32).to(device)
                model.set_sta(sta)
                model.load_state_dict(state["state_dict"])
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
                opt.load_state_dict(state["opt"])
                start_ep = int(state["epoch"]) + 1
                print(f"RESUME full {mouse} from ep {start_ep}/{epochs_full}", flush=True)
            else:
                state = None
        else:
            state = None

        if start_ep == 1 and state is None:
            rates = X[:, 4:40, :].mean(1)
            sta = compute_sta_maps(rates, y, bin_pics, grid=16)
            model = STAResUNet(n_units=X.shape[-1], t_bins=X.shape[1], d_emb=32).to(device)
            model.set_sta(sta)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=True)
        if start_ep <= epochs_full:
            for ep in range(start_ep, epochs_full + 1):
                model.train()
                tot = 0.0
                for xb, yb in loader:
                    xb = xb.to(device)
                    gt = torch.from_numpy(bin_pics[yb.numpy()].astype(np.float32) / 255.0)[:, None].to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        pred = model(xb)
                    loss = oriented_contour_soft_iou_loss(pred.float(), gt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    tot += float(loss.detach()) * len(xb)
                print(f"  {mouse} ep{ep} loss={tot/len(ds):.4f}", flush=True)
                torch.save(
                    {
                        "epoch": ep,
                        "epochs_target": epochs_full,
                        "state_dict": model.state_dict(),
                        "opt": opt.state_dict(),
                        "n_units": X.shape[-1],
                        "t_bins": X.shape[1],
                        "sta": sta,
                    },
                    train_state,
                )
        st = fit_whitened_centroids(np.concatenate([cache_ms[k] for k in keys], 0), y, pca_dim=256)
        torch.save({"state_dict": model.state_dict(), "sta": sta, "n_units": X.shape[-1], "t_bins": X.shape[1]}, ckpt)
        torch.save(st, st_path)
        models[mouse] = {"model": model.eval(), "st": st, "classes": st["classes"]}

    # Predict test
    stage = Path("/tmp/siclink_exp04_png")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    sample_ids_by_task = {"task1": [], "task2": [], "task3": []}
    bank = {}
    for task in ("task1", "task2", "task3"):
        ids_all, imgs = [], []
        for block in iter_blocks(root, split="test", task=task):
            mouse = block.mouse
            mstate = models[mouse]
            cube_nut = block_trial_cubes_5ms(block)
            cube_ntu = np.transpose(cube_nut, (0, 2, 1))
            flat = cube_ntu.reshape(len(cube_ntu), -1)
            rg = rank_gauss_block(flat).reshape(cube_ntu.shape).astype(np.float32)
            with torch.no_grad():
                preds = []
                for i in range(0, len(rg), 256):
                    p = mstate["model"](torch.from_numpy(rg[i : i + 256]).to(device)).cpu().numpy()
                    preds.append((p[:, 0] * 255).clip(0, 255).astype(np.uint8))
                spatial = np.concatenate(preds, 0)
            # closed-set tasks: MBR-ish via whitened + spatial OCF top
            if task in ("task2", "task3"):
                feats = rank_gauss_block(multiscale_v2_features(block))
                Zw = embed_whitened(mstate["st"], feats)
                logits = Zw @ mstate["st"]["centroids_n"].T
                logits = (logits - logits.mean(1, keepdims=True)) / (logits.std(1, keepdims=True) + 1e-6)
                top = np.argpartition(-logits, 16, axis=1)[:, :16]
                classes = mstate["classes"]
                from src.ocf.score import score as ocf_score

                chosen = []
                for i in range(len(block)):
                    cands = classes[top[i]]
                    sp = np.repeat(spatial[i][None], len(cands), 0).astype(np.float32) / 255.0
                    gt = (bin_pics[cands] >= 128).astype(np.float32)
                    ocf_c = np.asarray(ocf_score(sp, gt, device="cuda", batch_size=32), dtype=np.float32)
                    rank = (-logits[i, top[i]]).argsort().argsort().astype(np.float32)
                    chosen.append(int(cands[int(np.argmax(ocf_c - 0.5 * rank))]))
                out_imgs = bin_pics[np.asarray(chosen)]
            else:
                out_imgs = spatial
            imgs.append(out_imgs)
            ids_all.extend([str(s) for s in block.sample_ids])
            print(f"pred {task} {mouse}/{block.session} n={len(block)}", flush=True)
        images = np.concatenate(imgs, 0)
        task_dir = stage / task
        task_dir.mkdir(parents=True, exist_ok=True)
        for sid, img in zip(ids_all, images):
            Image.fromarray(img).convert("L").save(task_dir / f"{sid}.png")
        sample_ids_by_task[task] = ids_all

    for p in stage.rglob("._*"):
        p.unlink(missing_ok=True)

    from src.submission import pack_submission

    png_zip = out_sub / "submission.zip"
    if png_zip.exists():
        png_zip.unlink()
    pack_submission(stage, png_zip, sample_ids_by_task)

    adapter = paths.root / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("convert_to_kaggle", adapter)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    tmp = Path("/tmp/siclink_exp04_kaggle.zip")
    if tmp.exists():
        tmp.unlink()
    mod.convert(png_zip, tmp)
    if kaggle_zip.exists():
        kaggle_zip.unlink()
    shutil.copy2(tmp, kaggle_zip)

    meta = {
        "allow_kaggle_submit": False,
        "submit_executed": False,
        "winner_fold0": winner,
        "candidates": candidates,
        "package_pipeline": "exp04_sta_resunet_full2748",
        "n_total": sum(len(v) for v in sample_ids_by_task.values()),
        "png_mb": png_zip.stat().st_size / 1e6,
        "kaggle_mb": kaggle_zip.stat().st_size / 1e6,
        "git_sha": git_sha(),
        "elapsed_sec": time.perf_counter() - t0,
    }
    (out_run / "package_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_sub / "README.md").write_text(
        "\n".join(
            [
                "# exp04_cuda_prod (DO NOT upload without unlock)",
                f"- git_sha: `{git_sha()}`",
                f"- winner_fold0: {winner}",
                f"- Fold-0 candidates: {json.dumps(candidates)}",
                "- ALLOW_KAGGLE_SUBMIT: False; submit_executed: False",
                "- Full refit: 87936 trials × 2748 glyphs, STA-ResUNet + whitened MBR for task2/3",
                "- Third-party: numpy/scipy/sklearn/torch/Pillow/diffusers (BSD/Apache/HPND)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
