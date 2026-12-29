# Source code: how the pieces fit together

This is research code, shared as it was used. It ran on a Mac with an Apple GPU (PyTorch MPS), Python 3.11, and partly on a rented RTX 4090 (steps 8 and 11). Paths were replaced by `/path/to/...`, so set them before you run anything.
You need the competition data and, for Tasks 1 and 4, the font and character lists named in the dataset description.

`this_work/` holds the scripts written for this solution, `earlier_work/` the older pipeline they import from. Every script starts with a short description of what it does and how to call it.

| Step | Folder | Scripts | Result |
|---|---|---|---|
| 1. Picture decoders | `exp252_neuroclip_t3` | `nc.py`, `cross.py`, `mg.py`, `final3.py` | Probability of each character from a trial's own activity |
| 2. Event files | `exp256_order_v2` | `prep.py`, `prep_s5.py` | One spike file per recording |
| 3. Networks inside trials | `exp256_order_v2` | `nce5.py` | How well one stretch of activity follows another |
| 4. First order | `exp256_order_v2` | `passchain.py`, `joint.py`, `relearn.py`, `joint2.py` | Which character follows which, in five passes |
| 5. Networks across trials | `exp256_order_v2` | `bnet.py`, `bnet2.py` | Sharper scores, trained on the recovered neighbours |
| 6. Task 2 | `exp256_order_v2` | `groups2.py`, `t2final.sh` | Character of each group of four trials |
| 7. Task 3 and refinement | `exp256_order_v2` | `gen.sh`, `ctxdec7.py`, `links7.py`, `oneway.py` | Character of each trial, better order; run twice |
| 8. Task 3, networks that predict spikes | `exp256_order_v2`, `exp259_overnight` | `arnet.py`, `arnet4b.py`, `arnet6.py`, `newpass.py`, `assign4.py` (weights and belief propagation), `job6.sh` | Final character probabilities of Task 3 |
| 8b. Task 3, rhythm of the short stretches | `exp263_clock`, `exp256_order_v2` | `cut2.py`, `cutseq.py`, `cuthmm.py`, `assign5.py` (`assign4.py` with `cut=hmm`) | Better Task 3 probabilities |
| 8c. Task 3, state of the brain and after-effects | `exp256_order_v2` | `state_clues.sh` runs `clues8.py`, `clues9.py`, `afterk.py`, `afterk2.py` and `assign6.py` (`assign5.py` with `add=`) | The Task 3 probabilities of this version |
| 9. Task 1 | `exp257_t1_clean`, `exp259_overnight` | `gallery.py`, `refine.py`, `finish.py`, `t1seq.py`, `t1third.py`, `t1swap.py`, `t1pick.py` | The 340 unseen characters and their groups |
| 10. Expected scores | `exp252_neuroclip_t3`, `exp256_order_v2` | `table2.py`, `imgs2.py` | Expected-OCF table, official score on hidden trials |
| 11. Task 4, response model | `exp260_task4` | `pool.py`, `pool2.py` (practice images), `clean.py`, `core.py` (training), `disc.py` (second stage), `rg.py`, `predict.py`, `oof.py` (honest errors) | Predicted response to every practice image, and its error |
| 12. Task 4, drawings | `exp260_task4` | `dec2.py` (drawing network), `mbr.py` (adjustment for the best expected score), `final_g.sh` | The 600 drawings |
| 12b. Task 4, wider practice set and evidence from the other direction | `exp262_new`, `exp260_task4` | `widepool2.py`, `normalise.py`, `plango.py`, `plango2.py`, `addpool.py` (practice images), `regev.py`, `clip6.py`, `clipfull.py` (evidence), `post.py` (belief), `mbr.py test=1 states=` | The drawings of December 26 and 27 |
| 12c. Task 4, pairs of font parts with a learned stock | `exp262_new`, `exp271_parts`, `exp260_task4` | `fonthalves.py`, `fonthalves2.py` (halves of the font characters, sum rule), `partem.py` (stock of parts, from the unlabelled Task 4 recordings), `mkpool.py`, `fastpred.py`, `pairstates.py` (belief with the pair pictures), `mbr.py test=1 states=u`, `gatemix.py` (gate per shape), `pairtest.py` (tests) | The drawings of December 29 |
| 13. Task 4, checks | `exp260_task4` | `honest.py`, `perm.py`, `rep16.py`, `ood.py` | Honest scores, exchanged images, repeats, unusual shapes |

`finish.sh` in `exp256_order_v2` chains steps 6 and 7 as they were on December 24. Folders `exp251`, `exp253`, `exp254` and `exp255` hold earlier attempts and controls that later steps partly import.

**Rehearsal.** Most scripts take a setting that hides the labels of 20% of the training trials and treats them exactly like Task 3 trials. All accuracies we report come from those hidden trials.
For Task 4, 343 training characters are left out of every model (`hold=8`) and drawn as if they were new. The final models use all characters (`hold=0`).

**Data used.** Tasks 1 to 3 also learn from the unlabelled test recordings, which the hosts allow for these tasks. The Task 4 response models learn from training trials only. The test trials of session 6 are read by `mbr.py test=1` and `dec2.py load=1`, which draw the shapes; since December 29 by `partem.py`, `pairstates.py` and `gatemix.py`, which learn the stock of parts and the gate per shape from them (allowed by the hosts' FAQ of December 28); and by a few diagnosis scripts (`kinds.py`, `drift.py`, `realfit.py`, `unknown.py`) whose results are not fed back.

**Licence.** Our code is under Apache-2.0. `v10_blocks.py` and `v10_encoder.py` contain functions of the SiClink v10 Open Solution, Copyright 2026 Shipei Xing / Xing Lab, Apache-2.0, changed to run on Apple GPUs,
to report the loss and to learn the image shifts. The licence notice is in `LICENSE_APACHE2_for_v10_architectures.txt`. `earlier_work/siclink/exp28_krr_assign` ports ideas of the public notebook by mufasasimon.
