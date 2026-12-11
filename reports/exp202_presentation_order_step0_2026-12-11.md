# EXP202 Step 0: can the continuous presentation sequence be recovered? (2026-12-11)

**Verdict: NO. EXP202 (lagged next-trial windows, carry-over removal) is infeasible and was not run.**

## Motivation

The host note "[Official] Experimental Setup and Visual Stimulus Paradigm" says characters are shown for 250 ms
back-to-back with no blank, and spike times are photodiode-aligned. If trials could be placed in presentation
order, trial n's response would spill into window n+1, and window n would start with the tail of character n−1.

## Checks (`scripts/exp202_order_probe.py`)

1. **No absolute time.** Session NPZs hold `trial_ptr`, `spike_samples` and `unit_index`. `spike_samples` is
   relative to each trial's own onset (0–7,499 at 30 kHz = 0–250 ms). There is no onset or session-clock field.
2. **Row order is not presentation order.** The test is a leave-one-out template correlation. Each slice of row
   n's response is compared with the mean slice over all other rows sharing a glyph label: its own label, the
   previous row's or the next row's. A random label gives about ±0.003. Results over all 8 training sessions
   (2 mice × 4):

| Window | Own glyph | Previous row's glyph | Next row's glyph |
|---|---:|---:|---:|
| 0–20 ms | ≈0.000 | ≈0.000 | ≈0.000 |
| 20–40 ms | ≈0.000 | ±0.002 | ±0.002 |
| 40–60 ms | +0.004 … +0.014 | ≈0 | ≈0 |
| 200–225 ms | +0.015 … +0.032 | ≈0 | ≈0 |
| 225–250 ms | +0.016 … +0.030 | ≈0 | ≈0 |

* The response to a character is still strong at 225–250 ms, so it must spill into the next *presented* window.
  The next *row* shows no trace of it in any session for either mouse, so rows are shuffled relative to
  presentation.
* The 2,748-row blocks are not repeat-ordered either: about 1,850–1,900 unique glyphs per block.
3. **Recovering the order by stitching tails to heads is not realistic.** Single-trial carry-over evidence is far
   below the noise needed to order 10,992 rows per session.

## By-product

The first ~40 ms of each window carries no stimulus information (V1 latency). The shipped T3 features already
start at 30 ms.

Data stays local; only aggregate statistics are reported here.
