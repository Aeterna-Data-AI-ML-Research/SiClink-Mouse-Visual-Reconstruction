# Source code: how the pieces fit together

This is research code, shared as it was used. It ran on a Mac with an Apple GPU (PyTorch MPS), Python 3.11. Paths were replaced by `/path/to/...`, so set them before you run anything.
You need the competition data and, for Task 1, the font and character lists named in the dataset description.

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
| 8. Task 1 | `exp257_t1_clean` | `gallery.py`, `refine.py`, `finish.py`, `t1use.py`, `fuse.py` | The 340 unseen characters and their groups |
| 9. Images | `exp252_neuroclip_t3`, `exp256_order_v2` | `table2.py`, `synth.py`, `imgs.py` | Expected-OCF table, image generator, official score on hidden trials |

`finish.sh` in `exp256_order_v2` chains steps 6, 7 and 9. Folders `exp251`, `exp253`, `exp254` and `exp255` hold earlier attempts and controls that later steps partly import.

**Rehearsal.** Most scripts take a setting that hides the labels of 20% of the training trials and treats them exactly like Task 3 trials. All accuracies we report come from those hidden trials.

**Licence.** Our code is under Apache-2.0. `v10_blocks.py` and `v10_encoder.py` contain functions of the SiClink v10 Open Solution, Copyright 2026 Shipei Xing / Xing Lab, Apache-2.0, changed to run on Apple GPUs,
to report the loss and to learn the image shifts. The licence notice is in `LICENSE_APACHE2_for_v10_architectures.txt`. `earlier_work/siclink/exp28_krr_assign` ports ideas of the public notebook by mufasasimon.
