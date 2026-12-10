# SiClink live-stack notebook (submit vehicle)

Kaggle notebook (public): `moranzavdi/siclink-identify-self-train-lb-48-144`, title "SiClink | Identify + Self-Train | LB 48.144"
(slug history: `siclink-live-stack-submit` to v7, `siclink-identify-self-train-lb-47-976` v8-v9, current from v10; public from v11).
Inputs: competition data (supplies the official adapter) + public dataset `moranzavdi/siclink-identify-self-train-data`
(documented in `dataset/README.md`; built from the bundle without the competition adapter). The older private dataset
`moranzavdi/siclink-live-stack` is kept private and unchanged because its versions include the adapter.

Rebuilds the live submission on Kaggle CPU (~3 min, no GPU, no internet) and writes `/kaggle/working/submission.csv`
(30,200 rows, `sample_id`,`prediction`), so a submit can be made from the notebook output instead of a file upload.

| `STACK` | What it rebuilds | LB |
|---|---|---|
| `exp121` | EXP121 package (T1/T3 + T2 LDA fusion) | 47.89296 |
| `exp168` (default in v8) | + EXP168 T2 Poisson self-training on session5 | 47.97608 |
| `exp182` (default in v6-v7) | + EXP182 T2 LDA-template self-training | not submitted alone |
| `exp192` (default from v9) | + EXP192 5-shift window test-time averaging | **48.14393** (live) |

## What runs where

* **Mac** (`scripts/export_kaggle_live_stack.py`, siclink-bci venv): replays the EXP121 T2 metric nets on MPS
  exactly as `run_exp182_package.py` does, checks EXP121/EXP168/EXP182 parity, and freezes per mouse the fused logits
  (`L_ship`, `L_base`), the LDA view (`P`, `A`, `q`) and the pseudo-label sets of every self-training round. Bundle goes
  to `.cache_tmp/kaggle_live_stack/bundle` (gitignored; competition-derived, Kaggle-private only).
* **Kaggle**: loads raw spikes from the competition data, rebuilds the stimulus kernel and day rates, reruns every
  self-training solve and MBR decode, replaces T2 rasters in the EXP121 base package, converts with the official adapter.

Two things are frozen because they do not reproduce across machines:

1. **Net outputs**: MPS vs CPU logits keep the EXP121 argmax but flip 31 mice1 rows after EXP168 self-training.
2. **Pseudo-label sets**: on Kaggle x86 the float32 posterior differs in the last ulp, one row at the rho cutoff
   swaps (inputs agree to 1e-14) and one mice1 decode flips. The notebook recomputes each set and reports how many
   match (`pseudo_sets_same_as_mac`, typically 2/3 on mice1, 3/3 on mice2), then uses the Mac's.

## Parity check

`stack_report.json` carries `pixel_sha256` over (sample_id, decoded raster) in CSV order and compares it to the Mac
package. CSV bytes always differ (the adapter re-encodes PNGs with the local Pillow/zlib), pixels must not.
With `STRICT=True` (default) a mismatch stops the run before `submission.csv` is written.

Verified 2026-12-09: v6 (`exp182`) and v5 (`exp168`) are 30,200/30,200 pixel-identical to
`submissions/exp182_t2_lda_selftrain` and `submissions/exp168_t2_selftrain`.

## Updating for a new stack

1. Add the stage to `scripts/export_kaggle_live_stack.py` (freeze anything device-sensitive or chaotic, add the package
   to `PACKAGES` and the manifest), run it, then `kaggle datasets version -p <upload dir>` with a tar of the bundle
   (`COPYFILE_DISABLE=1 tar --no-xattrs --exclude '._*'`; keep the base zip named `.zip.bin`, Kaggle extracts `.zip`).
2. Add the stage to `siclink_live_stack.py`, run `python build_notebook.py`, `kaggle kernels push -p .`.
3. Check `stack_report.json` shows `matches_package: true` before using the notebook output for a submit.
   Submits still follow `docs/submission_log.md` (1/day, write the entry first).

## Credits

Built on the public notebook [SiClink | Identify, don't generate | LB 35.717](https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717)
by [mufasasimon](https://www.kaggle.com/mufasasimon) (identification framing, KRR encoding model, Poisson likelihood with
reliability weights, embedded Task-1 candidate glyphs; ported in `siclink/exp28_krr_assign`). Inherited assets:
Noto Sans CJK SC (SIL OFL 1.1) and table-of-general-standard-chinese-characters (MIT). The notebook's last section
carries the full credits, licenses and compliance notes. Kaggle version 7 is the first with them (still
pixel-identical to EXP182).
