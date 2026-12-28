# Ideas from: GLM-5.4

## Idea 1: Place the Task 1 trials in time and use them as anchors
- Task: 3 mouse 2
- Idea: Each of the four recordings also holds the Task 1 trials (340 characters times 20 repeats, about 6,800 trials beside the 13,740 known-character trials). If they are interleaved in time, place them into the sequence with the same drift and continuity evidence (each has only 20 possible slots, all of the same character) and use them as known neighbours and as extra points of the slow trajectory when the Task 3 trials are placed.
- New information or assumption: The spikes of the Task 1 test trials as time anchors. If one third of all slots are Task 1 slots, the share of Task 3 trials with two known neighbours rises from about 28% to about 74%.
- Closest thing already tried: "Pairs of unknown neighbours scored together" (no gain). This adds thousands of labelled anchors instead of coupling two unknown trials.
- How: (1) Check for gaps: in the recovered order, the share of consecutive labelled pairs without carry-over should be about one third. (2) Give every pair of consecutive labelled trials a gap count (0, 1 or 2 Task 1 trials in between), probably the same in all eight recordings because the sequence is the same. (3) For each recording, score every Task 1 trial against its 20 slots by drift fit and by continuity with the trials before and after, and match one to one with your belief propagation, alternating with the Task 3 placement. (4) Keep the anchors as posterior weights, not as fixed. Output: a new placement of the Task 3 trials.
- Expected gain: 0.5 to 2.5
- Confidence: medium, because known neighbours are worth a lot in your own numbers (68% against 36%) and a third of the slots would become anchors; low if the Task 1 trials are in a separate block or are already placed.
- Cheapest test: In one mouse 2 recording hide all four labelled repeats of 300 characters, so that each has four trials for five slots (the fifth is the Task 3 slot). Place them with the time evidence alone and count how often all four are right; then place the neighbouring pseudo Task 3 trials with and without them and compare.
- Give up if: the carry-over check shows no gaps; or fewer than 80% of the hidden characters get all four trials right; or the pseudo Task 3 accuracy rises by less than 1 point.
- Cost: 10 to 16 hours on the Mac, reusing the matching code.
- Rules: For Tasks 1 to 3 learning from the unlabelled test recordings is allowed. The characters come from your own Task 1 answers and the slots from your own order recovery, both from the spikes.
- Sources: none

## Idea 2: Measure the hosts' shape family with two submissions, then weight the prior
- Task: 4
- Idea: Submit once with the belief restricted to real signs (fonts and other scripts) and once with only made shapes: recombinations, random strokes, and cheap transforms of characters (mirror, turn by 90 or 180 degrees, permuted 3 x 3 pieces, two characters overlaid). The two differences to the present score say which family the 300 shapes come from; then move the prior mass to that family and enlarge it.
- New information or assumption: The public score as a measurement of how the hosts made the shapes. Today every candidate has the same prior, so a shape's belief is shared with odd candidates that fit equally well.
- Closest thing already tried: "400,000 more recombined characters: no gain, dense enough". This takes families away or weighs them down instead of adding, and it tests the belief that the shapes are more unusual than characters.
- How: Run the unchanged pipeline three times: (a) all families, the present submission; (b) signs only; (c) made shapes only, with the transforms added. Signs above and made shapes below (a): the shapes are signs. The other way round: they are made shapes that are in your list. Both below (a): they are mixed, or of a kind that is in neither list, which is the case for Idea 3. Then keep the winning family, or give it most of the prior weight, and add more candidates of it. Output: new Task 4 images.
- Expected gain: 0 to 3
- Confidence: medium for the information, because two numbers cannot be had any other way; low for the size of the gain.
- Cheapest test: On held-out characters with the truth in the list, score the belief with the full list and with a signs-only list. If knowing the family does not raise the score by about 3 points on Task 4, the prior is not the lever.
- Give up if: the held-out test gains less than 1 point; or both probe submissions differ from (a) by less than 0.3 points of the total, then the response does not separate families.
- Cost: two submissions on two days; about 2 hours for the extra runs of the belief.
- Rules: Uses only the public score and released pictures; no training on test trials. If the hosts dislike probing the leaderboard, ask them instead whether the family may be read from the test responses.
- Sources: none

## Idea 3: Make candidates next to the truth instead of a longer list
- Task: 4
- Idea: A shape that is in no list can only be drawn if candidates are produced near it. Train a small generative model (diffusion or VAE) on the 1.04 million practice pictures and sample new glyph-like pictures; then refine the top believed candidates in stroke space (a few smooth strokes with a soft pen) under the response model, with a penalty for number and length of strokes. The results go into the candidate pool, and the final picture is still the expected-score optimum.
- New information or assumption: The assumption that the hosts' shapes are made of a few smooth strokes, like all known characters, and a complexity prior that pixel random walks do not have.
- Closest thing already tried: "Searching for new pictures around the best ones, random walks through pictures: finds odd pictures that fit equally well" and "Networks that draw directly from the response". Here the search stays on glyph-like shapes, and the results enter the expected-score step, so an odd picture that fits equally well pays with prior and loses.
- How: (1) Generative model on the practice set; sample about 200,000 pictures and add them to the list. (2) Skeletonise the top 10 candidates of each shape and keep 3 to 6 control points per stroke; render I(x) = max over strokes of sigmoid((w/2 − d(x, stroke)) / tau). (3) Maximise log p(mean response | I) − lambda times number of strokes − mu times total length by gradient on the control points; add a stroke along the ridge of d log p / d I where the response is under-explained, delete strokes that do not pay their penalty. (4) Keep the 5 to 10 best distinct results as candidates with prior exp(− penalty), then belief and expected-score drawing as now.
- Expected gain: 0 to 4
- Confidence: low to medium, because the response model explains only half of the response, so many stroke sets fit. It helps mouse 1, where search is the limit, more than mouse 2, and only if the shapes are not in the list.
- Cheapest test: Take 100 held-out training characters. Remove the truth and every candidate with contour overlap above 0.8 with it, so they stand for shapes outside the list. Compute the best score that any remaining candidate reaches (the ceiling of every list method) and the score of the present pipeline on the same reduced list. A ceiling far above the pipeline means search is the problem; a low ceiling means coverage.
- Give up if: on the reduced list the pipeline is within 3 points of the ceiling and the ceiling is below 40, because then only the speculative half (new candidates) is left; or the stroke refinement gains less than 3 points on the first 20 characters.
- Cost: about 20 hours on the Mac to build, then about 5 hours on the graphics card.
- Rules: The generative model is trained only on your own practice pictures (public fonts and scripts, with their licences); test responses are used for inference only, as now. Check the licence before using outside stroke data instead of skeletonising.
- Sources: none

## Idea 4: Measure the ceiling for mouse 2
- Task: 3 mouse 2
- Idea: Four measurements on held-out trials, each about an hour: mouse 1 with mouse 2's number of spikes; each evidence alone with the other given; identity evidence with measured instead of predicted templates; and synthetic test trials made from your own response model.
- New information or assumption: None; it turns the open question into numbers.
- Closest thing already tried: none of the lines measures a ceiling.
- How: (1) Run mouse 1's pipeline on 20 random sets of 78 neurons and on sets picked to give mouse 2's spikes per trial. (2a) Time evidence alone: restrict each held-out trial to the slots of its own character. (2b) Identity evidence alone: restrict it to the true slot plus the 20 slots the time evidence ranks next. (3) Replace the predicted template by the mean of the other repeats in all recordings. (4) Generate spikes from the fitted model at the true slots and run the unchanged pipeline on them. The smaller of (2a) and (2b) is the bottleneck. A synthetic accuracy clearly above the real 64% means the model is misspecified and better modelling can gain; equal means the limit is the data under that model class.
- Expected gain: 0 by itself; it says whether the 1 to 4 points exist and where.
- Confidence: high, because every part is a held-out run of code you already have.
- Cheapest test: (1) alone.
- Give up if: mouse 1 at mouse 2's spikes per trial also lands near 64% and (4) equals the real accuracy; then the limit is the number of spikes under a model that is not misspecified, and only anchors (Idea 1) are left.
- Cost: about 6 hours on the Mac.
- Rules: Uses labelled trials only.
- Sources: none

## Idea 5: Predict a new picture's response from the measured templates it overlaps
- Task: 4
- Idea: Keep the measured responses to the 2,748 training characters (exact, unlike any fitted model) and predict a candidate's response as a weighted sum of them, with weights from the overlap between the candidate and each training character inside the neuron's receptive field. For a shape assembled from parts of characters this is nearly exact for a neuron whose field lies inside one part, which is where the present models are weakest.
- New information or assumption: The assumption that a neuron adds up the parts inside its receptive field, and that the fields are smaller than the whole character (check with the spread of your pixel regression).
- Closest thing already tried: "a regression" from picture to response, and "models of different kinds make nearly the same errors". Here nothing is fitted between picture and response except the field position, so it interpolates between exact templates and fails differently on shapes made of parts.
- How: (1) Centre and width of each neuron's field from a ridge regression on pixels. (2) Template T(i, c): measured mean response of neuron i to character c. (3) For a candidate k: weights w(i, c) proportional to exp(−d(i, c) / tau), with d the contour distance between k and c inside the field; prediction = sum of w times T, divided by sum of w. (4) Use it as one more response model in the belief, or gated by the best overlap. Output: belief and images as now.
- Expected gain: 0 to 3
- Confidence: low to medium, because on ordinary characters it will be worse than your networks; it can only gain on shapes made of parts, and only if its errors are not the networks' errors.
- Cheapest test: On held-out characters, compute its explained repeatable variance and the correlation of its errors with those of the best network.
- Give up if: the error correlation is above 0.9, or the explained variance is below 15%.
- Cost: 3 to 4 hours on the Mac.
- Rules: Uses training trials and training pictures only.
- Sources: none

## Conclusions of yours that I doubt
- "Models of different kinds make nearly the same errors, so it is the data and not the network." If the best teams kept their Tasks 1 to 3 score, their Task 4 is about 44 (twice 120.5 minus 98.3), above your simulated 42 and 32 for characters from fonts. So the step from picture to response probably has room. Check: a learning curve at 25, 50, 75 and 100% of the characters (still rising at 100% means too few pictures; flat means the model class), and the Task 4 score on held-out characters when measured templates are mixed into the predictions, which tells what 10% more explained variance is worth.
- "The new shapes seem somewhat more unusual than ordinary characters." This is read from the top candidates under a flat prior over 1.04 million pictures, many of them recombinations and random strokes; an odd candidate that fits as well as the truth will always be on top. Check: the signs-only list of Idea 2, first on held-out characters.
- "Interaction of a character with the one before it: nothing." A parametric one-back test is weak, and the sequence is the same in all four recordings of a mouse, so any context effect repeats at every slot. Check: for labelled trials, correlate each trial's residual (response minus the character's usual response) with the mean residual of the same slot in the other three recordings of that mouse, with the slow state regressed out. A correlation clearly above zero gives a slot-specific correction for free.
- "The four older recordings have other neurons." 125 of 134 and 68 of 78 are compatible with the same units surviving into the later session. Check: correlate each Task 4 unit's response over the 2,748 characters with every unit of the older recordings of the same mouse; identical neurons stand out far above a shuffled maximum. If so, the 340 Task 1 characters with 20 repeats become extra training pictures for those neurons.

## Questions
- Are the Task 1 trials interleaved in time among the known characters in the four recordings, and does your recovered order contain their slots, or do they count as unknown neighbours today?
- Which four kinds of response models did you try, and does any use a shared convolutional core with one Gaussian readout per neuron (the Sensorium design)? What is the Task 4 score on held-out characters when measured templates replace the predicted ones?
- For mouse 2, what are the held-out accuracies of the identity evidence alone and of the time evidence alone, and how were the 68, 53 and 36% measured: are "unknown" neighbours only Task 3 trials or also Task 1 trials?
