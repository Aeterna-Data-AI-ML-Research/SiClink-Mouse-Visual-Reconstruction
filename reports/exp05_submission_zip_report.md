# exp05_inductive — submission zip structure audit

**Verdict: structure READY to upload** (`kaggle_submission.zip` only).  
**Policy: do NOT submit** while `ALLOW_KAGGLE_SUBMIT = False`.

Machine-readable twin: [`reports/exp05_submission_zip_audit.json`](exp05_submission_zip_audit.json)  
14-pt verifier: [`submissions/exp05_inductive/verification_report.json`](../submissions/exp05_inductive/verification_report.json) → **14/14 PASS**

Rules checked against: `docs/evaluation.md`, `docs/submission.md`, `AGENTS.md`.

---

## What to upload

| Artifact | Role | Upload? |
|---|---|---|
| `submissions/exp05_inductive/kaggle_submission.zip` | Kaggle container (`submission.csv`) | **YES — only this** |
| `submissions/exp05_inductive/submission.zip` | Official PNG tree for local/OCF | **NO** (adapter input only) |

```text
SHA256(kaggle_submission.zip) =
  2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b
Size: 7.151 MB (7,151,385 bytes)
```

```text
SHA256(submission.zip) =
  30a2ffc6c542a31e6faf136b73d9ccdecfe413602f9005d66d42f8e2ffcce825
Size: 12.805 MB (12,804,489 bytes)
```

Content note: Pareto winners were all `exp03`, so this package is the **exp03 inductive floor** re-packed through `convert_to_kaggle.py`. Zip SHA differs from `exp03_inductive/kaggle_submission.zip` (`c4ec0997…`) because the CSV/zip container was regenerated; PNG↔CSV pixel parity is bit-exact (max abs diff **0** on 500 paired samples).

---

## A — `submission.zip` (PNG archive)

### Required layout (host)

```text
submission.zip
├── task1/   # 2,720 × test_task1_pic{0..2719}.png
├── task2/   # 5,496 × test_task2_pic{0..5495}.png
└── task3/   # 21,984 × test_task3_pic{0..21983}.png
```

### Observed

| Check | Required | Observed | Pass |
|---|---|---|:---:|
| Top-level dirs only | `task1`,`task2`,`task3` | exact | ✓ |
| No nested parent folder | none | none | ✓ |
| Entry count | 30,200 PNGs | 30,200 | ✓ |
| Mac junk (`._*`, `.DS_Store`) | 0 | 0 | ✓ |
| All paths under tasks | yes | yes | ✓ |

### Per-task ID & image stats

| Task | N | IDs `pic0..N-1` | Mode (n=200) | Size | Ink frac ≥128 (sample mean) | Unique MD5 |
|---|---:|---|---|---|---:|---:|
| task1 | 2720 | contiguous, 0 missing/extra | L | 64×64 | 0.196 | 940 |
| task2 | 5496 | contiguous, 0 missing/extra | L | 64×64 | 0.204 | 1715 |
| task3 | 21984 | contiguous, 0 missing/extra | L | 64×64 | 0.202 | 2484 |
| **Total** | **30200** | | | | | |

Duplicates among MD5s are expected for closed-set retrieval (same glyph predicted for many trials). Diversity gates still pass (`task1` unique ≥ expected verifier threshold).

Example paths present:

- `task1/test_task1_pic0.png`
- `task2/test_task2_pic0.png`
- `task3/test_task3_pic0.png`
- … through last index of each task

---

## B — `kaggle_submission.zip` (upload container)

### Required (host)

- Zip contains **only** `submission.csv`
- CSV columns: `sample_id`, `prediction`
- **30,200** data rows
- `prediction` = standard base64 of 64×64 mode-`L` PNG
- IDs exact match `sample_submission.csv` / test catalog

### Observed

| Check | Required | Observed | Pass |
|---|---|---|:---:|
| Zip members | `["submission.csv"]` | exact | ✓ |
| BOM | none | none | ✓ |
| Fields | `sample_id`,`prediction` | exact | ✓ |
| Data rows | 30,200 | 30,200 | ✓ |
| Lines (header+rows) | 30,201 | 30,201 | ✓ |
| Duplicate IDs | 0 | 0 | ✓ |
| ID order vs `sample_submission.csv` | exact | exact | ✓ |
| Task cardinalities | 2720 / 5496 / 21984 | exact | ✓ |
| Base64→PIL decode | 30,200 OK | 30,200 OK / 0 bad | ✓ |
| Mode | `L` | 30,200 × `L` | ✓ |
| Geometry | 64×64 | 30,200 × (64,64) | ✓ |
| All-black | 0 | 0 | ✓ |
| All-white | 0 | 0 | ✓ |
| Invert heuristic | 0 | 0 | ✓ |
| PNG zip ↔ CSV pixel parity | bit-exact | max‖Δ‖=0 (n=500) | ✓ |

### Ink / content health (all 30,200 decoded)

| Stat | Value |
|---|---:|
| Ink fraction (≥128) min | 0.078 |
| p01 | 0.125 |
| mean | 0.203 |
| p99 | 0.257 |
| max | 0.263 |
| Train pictures ref mean (verifier) | ~0.195 |

White-on-black stroke density is in a healthy band (not blank placeholders).

---

## C — 14-point local verifier scorecard

| # | Check | Pass |
|---|---|:---:|
| 1 | `submission.zip` layout | ✓ |
| 2 | Kaggle zip = adapter output | ✓ |
| 3 | CSV schema + linecount | ✓ |
| 4 | ID parity vs sample CSV + PNG zip | ✓ |
| 5 | Task cardinalities | ✓ |
| 6 | Full base64 PIL decode | ✓ |
| 7 | Bit-exact PNG↔CSV parity | ✓ |
| 8 | No degenerate (black/white/invert) | ✓ |
| 9 | Closed-set diversity | ✓ |
| 10 | Task1 diversity | ✓ |
| 11 | Spotcheck grid written | ✓ |
| 12 | Pareto ≥ exp02 / ≥18 | ✓ |
| 13 | Repro README (`git_sha` + Reproduce) | ✓ |
| 14 | Upload lock (`ALLOW_KAGGLE_SUBMIT=False`) | ✓ |

**Overall: 14/14 PASS**

---

## D — Rules compliance summary

| Host rule | Status |
|---|---|
| Upload `kaggle_submission.zip` only | Ready (PNG zip kept local) |
| 30,200 public samples, no private holdout | Full coverage |
| 64×64 mode-`L` white-on-black | Verified on all rows |
| Exact `sample_id` strings | Verified vs adapter sample CSV |
| No post-edit of CSV after `convert_to_kaggle.py` | Package from adapter; SHA recorded |
| Equal-mean OCF scoring | Scoring is host-side; package is format-valid |
| Submit gate | Locked — **do not upload until unlock** |

---

## E — Ready-to-run submit command (WAIT for unlock)

```bash
kaggle competitions submit \
  -c siclink-mouse-visual-reconstruction-bci-challenge \
  -f submissions/exp05_inductive/kaggle_submission.zip \
  -m 'exp05_inductive Pareto-floor=exp03 Fold0=21.57'
```

Quota reminder: **1 submission / team / day (UTC)**.
