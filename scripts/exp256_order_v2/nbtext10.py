"""Text changes of the private notebook, its dataset README and run guide for the file of December 29 (EXP271: pairs of font parts with a stock learned from the unlabelled Task 4 recordings, gate per shape;
mouse 1 with four times the weight for the newer practice images). Also adds scripts/exp271_parts to the source bundle of pack7.py. Every passage must be found exactly once.
usage: nbtext10.py [write=1]"""
import sys
K = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/kaggle_kernels/siclink-private-entry/'; FAQ = 'https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/773616'
T = {}


def r(f, a, b):
    s = T.setdefault(f, open(f).read()); assert s.count(a) == 1, (f[-20:], a[:70], s.count(a)); T[f] = s.replace(a, b)


N = K + 'four_tasks.py'
r(N, "| Task 4 (600 images) | Ours: response models and drawings, training recordings only |", "| Task 4 (600 images) | Ours: response models trained on training recordings, and drawings; since December 29 a stock of parts and a choice per shape learned from the unlabelled Task 4 recordings |")
r(N, "This permission names Tasks 1 to 3. So for Task 4 we use **no order** and train on **training trials only**.",
  f"This permission names Tasks 1 to 3. For Task 4 the hosts' [FAQ of December 28]({FAQ}) allows learning from the unlabelled recordings of session 6 too. We use **no order** for Task 4. Its response models are trained on **training trials only**; two things are learned from the unlabelled Task 4 recordings (section 5).")
r(N, "# **Only training recordings are used for learning.** The hosts' permission to learn from unlabelled test recordings [names Tasks 1 to 3](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/771660). For Task 4 every model, weight and setting comes from training trials.\n",
  "# **New on December 29: pairs of font parts, with a stock learned from the unlabelled recordings.** Many of the new shapes look like one radical beside or above one simple part, drawn like the hosts' font. So a program cut the characters of the font into halves (left, right, upper, lower; 9,511 different halves) and scored every pair of a first and a second half, each left where it stands in its own character (11.4 million pairs). The predicted response of a pair is a weighted sum of the predicted responses of its two halves.\n"
  "# The shapes of one mouse reuse a small stock of parts. We learn that stock from the unlabelled Task 4 recordings themselves: one share per half, estimated over all 300 shapes of a mouse, so that a part many shapes point to counts more for every shape. The two mice saw different shapes and still share the stock: shares learned on one mouse raise the evidence for the shapes of the other. So each mouse gets the shares learned from the other mouse, and no shape supports itself.\n"
  "# For every shape the pictures of its 200 best pairs join the practice images (88,008 pictures for both mice) and get 30% of the belief, divided among them by the learned stock.\n"
  "#\n"
  "# **A gate per shape.** The pair pictures are used for a shape only if the best of them explains the measured response better than the best of the older practice images. That is so for 131 shapes of mouse 1 and 104 of mouse 2. The other 365 drawings are made without the pair pictures.\n"
  "# The rule was written down before its numbers were read. Two tests, both with the official scorer: (1) 23 shapes of mouse 1 whose picture we believe we know, because one practice image explains their response far better than every other. With that picture and its near relatives taken out of the older practice images, the gated drawings score 4.7 ± 2.3 points higher. (2) 150 measured check characters per mouse (training characters kept out of every model, 5 repeats), where the older practice images already hold every relative: the gate costs nothing there (+0.2 ± 0.2 for mouse 1, +0.3 ± 0.2 for mouse 2). Without the gate the pair pictures lose 2.8 and 1.0 points on these characters.\n"
  "#\n"
  f"# **What is learned from which recordings.** The response models, their error model and the evidence from the other direction are trained on training trials only. Until the version of December 27 that held for every weight and setting of Task 4, because the hosts' first permission to learn from unlabelled test recordings [named Tasks 1 to 3](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/771660). On December 28 the hosts' [FAQ on Task 4]({FAQ}) allowed training, parameter estimation and calibration on the unlabelled recordings of session 6 too. This version uses that for two things, the stock of parts and the gate per shape, and for the first test above. All of it is computed by programs from the spike recordings; no shape was named or drawn by hand.\n")
r(N, "# The test recordings of session 6 only pass through the finished models. We also looked at them for a few diagnoses (do the shapes look like characters? how large is the unexplained part?), but fitted no setting to them.\n",
  "# Otherwise the test recordings of session 6 only pass through the finished models. We also looked at them for diagnoses (do the shapes look like characters? how large is the unexplained part? do they reuse parts?), and fitted no further setting to them.\n")
r(N, "for mouse 1 more weight did not pass our rule.", "for mouse 1 they now have four times the weight (+1.4 ± 0.4 in the same test). In the version of December 27 mouse 1 had stayed at equal weights, because more weight had not helped on simulated shapes (-0.35 ± 0.40). The leaderboard result of that version agreed with the test on measured responses and not with the simulated one, so we now follow the measured test.")
r(N, "111.71 with newer Task 4 drawings (December 26). This version adds clues about the state of the brain, learned from the training trials, and rescored networks (Task 3), and many more kinds of practice images (Task 4).",
  "111.71 with newer Task 4 drawings (December 26), 115.04 with clues about the state of the brain, learned from the training trials, rescored networks (Task 3) and many more kinds of practice images (Task 4; December 27). This version changes Task 4 only: more weight for the newer practice images of mouse 1, and pairs of font parts with a stock learned from the unlabelled recordings for 235 of the 600 shapes. 404 of the 600 drawings differ from those of December 27; Tasks 1 to 3 are the same.")
r(N, "which helps, but shapes unlike any character would score lower.\n", "which helps, but shapes unlike any character would score lower.\n# * The stock of parts and the gate were tested on 23 real shapes of mouse 1 and on 150 check characters per mouse. The gain on the real shapes is only two standard errors, and mouse 2 has no test on real shapes of its own.\n")
r(N, "60,000 of them are part of this version |\n", "60,000 of them are part of this version |\n"
  "# | Task 4: the pair pictures for every shape, without the gate | Loses 1 to 3 points on check characters, where no pair picture fits better than the older practice images. Used only behind the gate |\n"
  "# | Task 4: the likeliest pairs under the learned stock alone, frames of the font with new insides, the stock learned again with the networks' fit | No gain. Not used |\n")
D = K + 'README.md'
r(D, "The Task 4 models learn from training trials only and use no order.", f"The Task 4 response models learn from training trials only and use no order. Since December 29 a stock of parts and a choice per shape are learned from the unlabelled Task 4 recordings, which the hosts' [FAQ of December 28]({FAQ}) allows.")
r(D, "24 of the 600 ended up as exactly a character we know (16 training characters, 8 characters of Task 1), which cannot be right for a new shape.", "None of the 600 is exactly a character we know.")
H = K + 'HOW_TO_RUN.md'
r(H, "| The drawings of December 26 and 27 |\n", "| The drawings of December 26 and 27 |\n| 12c. Task 4, pairs of font parts with a learned stock | `exp262_new`, `exp271_parts`, `exp260_task4` | `fonthalves.py`, `fonthalves2.py` (halves of the font characters, sum rule), `partem.py` (stock of parts, from the unlabelled Task 4 recordings), `mkpool.py`, `fastpred.py`, `pairstates.py` (belief with the pair pictures), `mbr.py test=1 states=u`, `gatemix.py` (gate per shape), `pairtest.py` (tests) | The drawings of December 29 |\n")
r(H, "Task 4 learns from training trials only; the test trials of session 6 are read by `mbr.py test=1` and `dec2.py load=1`, which draw the shapes, and by",
  "The Task 4 response models learn from training trials only. The test trials of session 6 are read by `mbr.py test=1` and `dec2.py load=1`, which draw the shapes; since December 29 by `partem.py`, `pairstates.py` and `gatemix.py`, which learn the stock of parts and the gate per shape from them (allowed by the hosts' FAQ of December 28); and by")
P = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2/pack7.py'
r(P, "'exp262_new', 'exp263_clock')", "'exp262_new', 'exp263_clock', 'exp271_parts')")
if 'write=1' in sys.argv:
    for f, s in T.items(): open(f, 'w').write(s)
    print('written', len(T), 'files')
else: print('all passages found, nothing written')
