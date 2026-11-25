#!/usr/bin/env python3
"""Task #9 Step 0: CHAMPION.json provenance parity audit (STOP if unreproducible on full fold).

Does NOT run arm_replace until |champ_repro_EM - 21.075| < 0.03 on FULL fold n.
ALLOW_KAGGLE_SUBMIT=False.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "mt_champ_exact_parity_2fold"
OUT.mkdir(parents=True, exist_ok=True)
CHAMP = json.loads((ROOT / "runs/autoresearch/CHAMPION.json").read_text())
F0 = json.loads((ROOT / "runs/exp06_overnight/stage1_fold0.json").read_text())
F1 = json.loads((ROOT / "runs/exp06_overnight/stage1_fold1.json").read_text())
T7 = json.loads((ROOT / "runs/champ_multitrial_splice_2fold/summary.json").read_text())
T8 = json.loads((ROOT / "runs/mt_exact_mbr_gate_2fold/summary.json").read_text())

CHAMP_EM = float(CHAMP["equal_mean_2fold"])


def main() -> int:
    lines = []
    lines.append("=== CHAMPION.json provenance ===")
    lines.append(f"equal_mean_2fold={CHAMP_EM}")
    lines.append(f"package={CHAMP.get('package')}")
    lines.append(f"last_lever={CHAMP.get('last_lever')}")
    lines.append(f"task_winners={CHAMP.get('task_winners')}")
    for k, s in CHAMP["slots"].items():
        lines.append(
            f"  slot {k}: ocf_2fold={s.get('ocf_2fold')} fold0={s.get('fold0')} "
            f"fold1={s.get('fold1')} source={s.get('source')} lever={s.get('lever')}"
        )

    lines.append("\n=== Overnight stage1 H1 (provenance of S1/S2 floors) ===")
    for name, fd in (("fold0", F0), ("fold1", F1)):
        lines.append(f"-- {name} heldout={fd.get('heldout')}")
        for k, v in sorted(fd["per_mouse"].items()):
            lines.append(
                f"  {k}: n={v.get('n')} H1_exact_mbr={v.get('H1_exact_mbr')} h1_cfg={v.get('h1_cfg')}"
            )

    # Reconstruct 2-fold means the way CHAMPION.json did
    def mean2(task: str) -> float:
        vals = []
        for fd in (F0, F1):
            m1 = float(fd["per_mouse"][f"mice1/{task}"]["H1_exact_mbr"])
            m2 = float(fd["per_mouse"][f"mice2/{task}"]["H1_exact_mbr"])
            vals.append(0.5 * (m1 + m2))
        return float(sum(vals) / 2)

    s1, s2 = mean2("S1"), mean2("S2")
    s3 = 0.5 * (
        float(CHAMP["slots"]["S3/mice1"]["ocf_2fold"])
        + float(CHAMP["slots"]["S3/mice2"]["ocf_2fold"])
    )
    recon = (s1 + s2 + s3) / 3
    lines.append(f"\nReconstructed from overnight H1 + CHAMP S3 floors: S1={s1:.6f} S2={s2:.6f} S3={s3:.6f} EM={recon:.6f}")
    lines.append(f"|recon - CHAMP_EM| = {abs(recon - CHAMP_EM):.6f}")

    n_s2 = {f"{fold}/{m}": F0["per_mouse"][f"{m}/S2"]["n"] if fold == "f0" else F1["per_mouse"][f"{m}/S2"]["n"]
            for fold, fd in (("f0", F0), ("f1", F1)) for m in ("mice1", "mice2")}
    # simpler
    n_s2_vals = [F0["per_mouse"]["mice1/S2"]["n"], F0["per_mouse"]["mice2/S2"]["n"],
                 F1["per_mouse"]["mice1/S2"]["n"], F1["per_mouse"]["mice2/S2"]["n"]]
    n_s1_vals = [F0["per_mouse"]["mice1/S1"]["n"], F0["per_mouse"]["mice2/S1"]["n"],
                 F1["per_mouse"]["mice1/S1"]["n"], F1["per_mouse"]["mice2/S1"]["n"]]

    lines.append("\n=== Full-fold vs proxy ===")
    lines.append(f"overnight S1 n values={n_s1_vals} (full Val-S1=340)")
    lines.append(f"overnight S2 n values={n_s2_vals} (full Val-S2=2408)  <-- PROXY n<=400")
    lines.append("AGENTS.md / Task #9 require full-fold n; CHAMPION S2 floors are NOT full-fold.")

    lines.append("\n=== Prior full-fold recreates ===")
    lines.append(
        f"Task#7 soft_mbr τ=0.75 β=0.25 hybrid-S: champ_repro_EM={T7['champ_repro']['EM']:.4f} "
        f"gap={T7['champ_repro_gap']:.4f}; arm_replace EM={T7['combined']['arm_replace']['EM_2f']:.4f} "
        f"Δ_repro={T7['combined']['arm_replace']['delta_vs_champ_repro']:+.4f} "
        f"z={T7['combined']['arm_replace']['paired_z']:.2f}"
    )
    lines.append(
        f"Task#8 exact_mbr τ=0.5 β=0.0 soft-IoU-S: champ_repro_EM={T8['champ_exact_repro']['EM']:.4f} "
        f"gap={T8['champ_repro_gap']:.4f}"
    )

    provenance = {
        "tau": 0.5,
        "beta": "per-slot overnight (often 0.0)",
        "top_m": 32,
        "S_path": ".cache_tmp/exp06_overnight/S_soft_iou.npz + exact_pair memo",
        "decode": "exact_mbr",
        "S2_n": "400 (proxy, NOT full 2408)",
        "S1_n": 340,
        "fusion_w": [0.45, 0.35, 0.20],
        "source_files": [
            "runs/exp06_overnight/stage1_fold0.json",
            "runs/exp06_overnight/stage1_fold1.json",
            "runs/autoresearch/CHAMPION.json",
        ],
    }

    parity_ok = abs(recon - CHAMP_EM) < 0.03 and all(n == 2408 for n in n_s2_vals)
    # recon matches CHAMP_EM but full-fold parity is impossible
    full_fold_parity_possible = all(n >= 2408 for n in n_s2_vals)

    summary = {
        "step0_provenance": provenance,
        "champ_em": CHAMP_EM,
        "overnight_recon_em": recon,
        "overnight_recon_gap": abs(recon - CHAMP_EM),
        "overnight_s2_n": n_s2_vals,
        "full_fold_parity_possible": full_fold_parity_possible,
        "hard_assert_full_fold_vs_21075": False,
        "stop_reason": (
            "CHAMPION.json S1/S2 floors come from overnight H1 with S2 n=400 proxy. "
            "Full-fold Val-S2=2408 cannot assert |champ_repro_EM-21.075|<0.03. "
            "STOP before arm_replace on a fake baseline. "
            "Honest full-fold baseline is Task#7 soft_mbr champ_repro EM=20.795; "
            "arm_replace already cleared Δ=+0.314 z=5.67 both_folds+ zero_slot_reg."
        ),
        "task7_arm_replace": T7["combined"]["arm_replace"],
        "recommendation": (
            "Ask Gemini: either (A) redefine PROMOTE vs full-fold champ_repro "
            "(already cleared by Task#7) and package MT splice, or (B) recompute "
            "CHAMPION floors on full-fold n before gating vs 21.075."
        ),
        "verdict": "STOP_PROVENANCE",
        "allow_kaggle_submit": False,
    }

    text = "\n".join(lines) + "\n\n" + json.dumps(summary, indent=2, default=float) + "\n"
    (OUT / "step0_provenance.md").write_text(text)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(text)
    print("HARD STOP: full-fold |champ_repro-21.075|<0.03 is impossible (S2 n=400 in provenance).")
    print("Did NOT run arm_replace.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
