# Ideas from: Grok 4.7
Idea 1: Read Task 4 glyph family from unlabeled responses, then draw in that family

* Task: 4
* Idea: The 600 Task 4 responses can be compared with training-character responses without seeing the hidden pictures. Rate, sparsity, repeat reliability, and distance to the training response cloud tell whether the glyphs are character-like, sparse strokes, dense ink, or another family. Then enlarge the practice set and the drawing prior only for the family the responses actually occupy.
* New information or assumption: Unlabeled Task 4 responses carry the stimulus family even when the pictures are unknown. A missing family costs 15 to 25 points, so identifying the family is worth more than adding more of the families already in the practice set.
* Closest thing already tried: "If a kind of shape is missing from the practice set, it costs 15 to 25 points on that kind.", and why this is different: that fact was measured on simulated kinds; this reads the real Task 4 family from the recordings before drawing.
* How: For each mouse, average the 20 repeats of each Task 4 sample and the 5 repeats of each training character in the same recording. Compare population rate, fraction of silent units, trial-to-trial reliability, and nearest-neighbour distance to training responses. Also push synthetic families (stroke-edited characters, sparse stroke graphs, dense blobs, other scripts) through the current encoding model and see which family lands in the same response region as Task 4. Rebuild the practice set and the drawing prior around the matching family, then rerun the current belief-and-draw pipeline.
* Expected gain: 2 to 8 points of the total, as a guess, and only if Task 4 is outside the families already covered.
* Confidence: medium, because a missing family is already known to be expensive, and the cheap test can show whether Task 4 sits outside the training cloud.
* Cheapest test: On held-out training characters, the same statistics should look like training. On Task 4, compute the same statistics and the nearest training response. If Task 4 samples are no farther from training than held-out characters are, stop.
* Give up if: Task 4 responses sit inside the training-character cloud, and synthetic out-of-family pictures do not match Task 4 any better than held-out characters do.
* Cost: less than 1 hour on a Mac for the statistics; 2 to 4 hours on a graphics card if a new family must be added and the drawing rerun.
* Rules: Uses only released Task 4 spikes, training labels, and training pictures. Does not recover Task 4 order and does not train on Task 4 labels. No hand labelling.
* Sources: none

Idea 2: Draw Task 4 as a short stroke program, not as a candidate picture

* Task: 4
* Idea: Search a small generative program: a handful of strokes with width, junctions, and ink amount like the training pictures, rendered to 64 x 64 white on black. The encoding model scores the rendered picture against the averaged Task 4 response, and the submitted image is the render with the best expected official score. This can invent a glyph that is in no candidate list, while staying inside the family of drawn marks.
* New information or assumption: Host glyphs are white strokes on black, somewhat more unusual than ordinary characters, and likely share the training pictures' centering, stroke width, and downsample. A stroke program is a stronger prior than a pixel walk or a finite list.
* Closest thing already tried: "Searching for new pictures around the best ones, random walks through pictures", and why this is different: those walks left the space of drawn glyphs and found metamers; this search never leaves a stroke renderer.
* How: Fit stroke width, typical ink, and bounding-box statistics on the 2,748 training pictures. Represent a glyph as 2 to 12 strokes, each a short polyline or arc. Optimise stroke parameters by cross-entropy or MCMC: render, predict the response, score the match to the 20-repeat average, keep the renders with high expected official score. Use Idea 1 to set the allowed stroke count and density. Start the search from the current best drawing so the present method is the fallback.
* Expected gain: 1 to 5 points of the total, as a guess, mostly from mouse 1 if the response still separates nearby stroke programs.
* Confidence: low, because mouse 2 is already limited by the response, and a wrong stroke prior can draw clean but incorrect glyphs.
* Cheapest test: Hold out 50 training characters from every model. Hide their pictures. Run the stroke search on their averaged responses and score against the true pictures. Also run it on simulated responses to stroke-edited characters that are in no candidate list.
* Give up if: On held-out characters the stroke search scores below the current candidate method, or on stroke-edited shapes it recovers ink but not contour overlap.
* Cost: 3 to 6 hours on a graphics card with 24 GB for a first full Task 4 pass; the held-out test is about 1 hour.
* Rules: Training pictures and Task 4 spikes only. No dictionary lookup of the hidden glyphs. No order recovery.
* Sources: none

Idea 3: Encode Task 4 with a constrained V1 model, judged on out-of-family shapes

* Task: 4
* Idea: Fit each session-6 unit with a small visual model: a local filter or Gabor energy stage, a static nonlinearity, and normalisation, plus a short temporal kernel. Train it on the 2,748 characters, then use it as the response model for Task 4. Flexible vision networks can memorise character stroke statistics; a constrained V1 model cannot, so it may predict unusual glyphs better even if it is slightly worse on held-out characters.
* New information or assumption: Mouse V1 units are orientation- and spatial-frequency selective, with simple-like or complex-like summation and contrast normalisation. Those constraints are unused if the current models are generic vision networks plus regression.
* Closest thing already tried: "A public network pretrained on the visual cortex of other mice (Sensorium)", and why this is different: Sensorium is other animals, calcium imaging, and natural images; this model is fit to these spikes and these pictures, with V1 structure as the prior.
* How: For each unit, fit a spatial mask, preferred orientation and frequency or a free local filter, linear vs energy pooling, and a power-law or divisive output. Share the temporal kernel across units if that helps. Measure explained repeatable variance on held-out characters and on held-out out-of-family pictures. Keep the new model only as an extra likelihood if it wins on out-of-family shapes; do not replace a better character encoder for Tasks 1 to 3.
* Expected gain: 1 to 4 points of the total, as a guess, if out-of-family variance explained rises by a clear margin.
* Confidence: low, because 2,748 characters may already pin down the filters, and the current models may already have learned the same constraints.
* Cheapest test: Hold out 200 characters and 200 non-character shapes from training. Fit the V1 model and the current model on the rest. Compare explained repeatable variance on both held-out sets, mouse by mouse.
* Give up if: The V1 model is worse on out-of-family shapes, or better by less than the noise of the reliability estimate.
* Cost: 2 to 4 hours on a Mac or a graphics card.
* Rules: Session-6 training trials and pictures only. Public papers are background, not extra recordings. No Task 4 order.
* Sources: Niell and Stryker, Highly Selective Receptive Fields in Mouse Visual Cortex, Journal of Neuroscience, 2008, https://doi.org/10.1523/JNEUROSCI.0623-08.2008. Carandini and Heeger, Normalization as a canonical neural computation, Nature Reviews Neuroscience, 2012, https://doi.org/10.1038/nrn3136. No extra dataset.

Idea 4: Match the four Task 3 trials of one character across the four recordings together

* Task: 3 mouse 2
* Idea: Each recording has one Task 3 trial of each training character. After the present per-recording matching, the four trials placed on the same character should look like four repeats of that character. Add that repeat-consistency as a second matching stage across the four recordings of mouse 2.
* New information or assumption: The four Task 3 trials of one character are four noisy views of the same picture. The current matcher compares each trial with a template, not with the other three Task 3 trials of that character.
* Closest thing already tried: "Same missing repeat in several recordings", and why this is different: that idea asked whether the same repeat index is missing; this uses the four held-out trials as a group, whatever repeat index each recording hid.
* How: Keep the current per-recording assignment as the start. For each character, collect the four assigned Task 3 trials and score how well they agree with each other after the usual session alignment. Then rematch with a cost that adds template fit, neighbour fit, slow-activity fit, and this four-trial agreement. A practical form is: for each recording, the candidate set of a hole is reweighted by how well that trial agrees with the trials currently assigned to the same character in the other three recordings. Iterate a few times.
* Expected gain: 0.3 to 1.5 points of the total, as a guess. Mouse 2 Task 3 is about 69, and Task 3 is one third of 100, so a few placement points become about one total point.
* Confidence: low, because a clean template from many training trials may already beat a comparison of four noisy mouse-2 trials.
* Cheapest test: Build a fake Task 3 by hiding one labelled repeat per character in each of the four mouse-2 training recordings. Score whether the four hidden trials of one character are more similar to each other than to hidden trials of runner-up characters. Then add the agreement term to the current matcher on that fake Task 3.
* Give up if: Four-trial agreement does not rank the true character above the current runner-up more often than the template already does, or placement on the fake Task 3 does not rise.
* Cost: less than 1 hour on a Mac for the cheap test; 2 to 3 hours if the full matcher is rerun.
* Rules: Tasks 1 to 3 allow unlabeled test recordings and joint decoding. Uses spikes, training labels, and the recovered order. No file order or sample numbers.
* Sources: none

Idea 5: Use solved Task 1 trials as known neighbours if they sit in the same timeline

* Task: 3 mouse 2
* Idea: Task 1 is nearly solved, and those trials were recorded in the same sessions as Task 3. If Task 1 trials sit between the five passes of the 2,748 characters, their decoded pictures are known neighbours. Filling those neighbours should move some mouse-2 Task 3 trials from the "one neighbour unknown" group toward the "both neighbours known" group.
* New information or assumption: Carry-over from a Task 1 trial into a Task 3 trial is usable once the Task 1 character is named. The current neighbour term may treat any non-training neighbour as unknown.
* Closest thing already tried: "how well its beginning continues the trial before it, and its end leads into the trial after it", and why this is different: that term is already used for training neighbours; this asks whether Task 1 trials are being left as holes in the same chain.
* How: From the recovered timeline, list Task 3 holes whose previous or next trial is a Task 1 trial. If there are none, stop. If there are some, insert the already decoded Task 1 picture as the neighbour identity, predict that neighbour's usual response, and rerun the neighbour term and belief propagation for mouse 2 only.
* Expected gain: 0 to 1.5 points of the total, as a guess. The gain is zero if Task 1 is a separate block.
* Confidence: low, because the brief describes each recording as five passes through the 2,748 characters and does not say that Task 1 is interleaved.
* Cheapest test: After order recovery, count Task 3 holes that touch a Task 1 trial. If the count is large, recompute mouse-2 placement on held-out trials with those neighbours filled from Task 1 decodes versus left unknown.
* Give up if: Almost no Task 3 hole touches a Task 1 trial, or filling those neighbours does not raise held-out placement.
* Cost: less than 1 hour on a Mac.
* Rules: Task 1 identities must come from the automatic decoder, not from looking at pictures. Order recovery stays on spikes, training labels, and training pictures. Allowed for Tasks 1 to 3.
* Sources: none

Conclusions of yours that I doubt

* "Models of different kinds make nearly the same errors. That points to the data and not to the type of network." All of those models were trained on the same 2,748 characters, so they share the same coverage hole. Check by scoring the same models on held-out non-character shapes, not only on held-out characters.
* "Learning also from the four older recordings: nothing for the matching model." Older recordings have other units, so a matching model cannot reuse them directly. A fair test is a picture encoder trained on sessions 1 to 4, frozen, with only a linear readout fit on session 6.
* "Better estimate of the usual response of a character: the prediction from the picture is best; averages only add noise." A raw average can be noisy while a shrink of the session average toward the picture prediction is not. Check empirical-Bayes templates on fake Task 3 for mouse 2 only.
* Mouse 2 at 64 percent placed may already be close to the single-trial limit. Check with a fake Task 3 on labelled mouse-2 trials, true neighbours given: if that ceiling is near 68 to 72 percent, further decoder work on mouse 2 is small. Also rerun mouse 1 with only 78 units; if mouse 1 then still beats mouse 2, mouse 2 is limited by more than unit count.
* If mouse 2's recovered order is less stable than mouse 1's, some Task 3 errors are order errors. Check by comparing the two mice's recovered character sequences, which the brief says are the same.

Questions

* Are Task 1 trials interleaved with the five passes of the 2,748 characters, or stored as a separate block in each recording?
* On fake Task 3 with true neighbours, what placement and bits do mouse 1 and mouse 2 reach?
* Do Task 4 responses look like training-character responses on rate, reliability, and nearest-neighbour distance, or like a different family?
