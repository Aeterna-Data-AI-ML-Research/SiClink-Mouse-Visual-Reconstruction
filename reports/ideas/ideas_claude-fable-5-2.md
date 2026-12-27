# Ideas from: Claude Fable 5.2 (claude-fable-5-2)

## Idea 1: Eye position as a hidden variable per trial
- Task: 4 and 3 mouse 2
- Idea: Treat the position of the eye as an unknown shift of the picture on the retina and estimate it from the spikes. The response model then predicts the response to the shifted picture, not to the picture as drawn. Your "slow changes that last 8 to 12 trials" (2 to 3 seconds) have the time scale of the pauses between eye movements of a mouse, so part of that slow activity may be a shift and not a gain.
- New information or assumption: Knowledge about mouse vision: head-fixed mice move their eyes by several degrees, mostly sideways, and public response models gain clearly from a "shifter" fed by an eye camera. Here there is no camera, so the shift is inferred. Assumption: the shift is large compared with the stroke spacing as seen by the receptive fields.
- Closest thing already tried: "Full noise description" and the slow activity of the surrounding trials. Those add or scale activity; a shift changes which picture a neuron sees, so it interacts with the character and cannot be captured by an additive or gain state.
- How: (1) Take the present response model. For each training trial compute the likelihood of its spikes for the true picture shifted by each of a grid of offsets (for example plus or minus 6 pixels sideways, plus or minus 3 up and down). (2) In Tasks 1 to 3, where the order is known, smooth these likelihoods along time with a hidden Markov chain (stay with high probability, jump rarely). (3) Refit the response model on pictures shifted by the inferred offset, and repeat steps 1 to 3 two or three times. (4) Task 3: for a pair of trial and place, use the template of the place's character shifted by the offset inferred from the known neighbours. (5) Task 4: for each shortlisted candidate picture, sum over the offsets for each of the 20 repeats separately instead of comparing with the plain average.
- Expected gain: 0 to 3
- Confidence: low, because nothing in your file shows whether the eye moved enough; if it did, the effect is large and hits exactly the trials with unknown neighbours and the Task 4 averages.
- Cheapest test: Infer the offset per training trial twice, once from the odd-numbered neurons and once from the even-numbered ones, in one labelled recording of mouse 2. Correlate the two estimates, and check whether the offset of trial n predicts that of trial n+1.
- Give up if: the two half-population estimates do not agree (correlation below about 0.1) and the offsets show no persistence over neighbouring trials.
- Cost: 1 to 2 hours on the Mac for the test; about 2 hours on the graphics card for a full refit.
- Rules: Uses only spikes, training pictures and the recovered order in Tasks 1 to 3. In Task 4 it needs no order: each repeat is treated on its own.
- Sources: Lurz et al. 2021, "Generalization in data-driven models of primary visual cortex" (ICLR), for the shifter idea; no data or weights needed. Sizes of mouse eye movements: unknown to me in exact numbers, please check before relying on them.

## Idea 2: Let the Task 4 responses say which kind of shape the hosts made
- Task: 4
- Idea: Give every family of the practice set its own prior weight and estimate these few weights from all 600 Task 4 responses together, instead of fixing them by hand. Before that, add the families a host can make in one line of code and that your list does not mention: known characters mirrored, turned by 90 or 180 degrees, scaled or moved, with a stroke or a part removed, with thicker or thinner strokes, and rare characters of the extension blocks drawn in the hosts' own font.
- New information or assumption: The 600 shapes come from one generator. Each single shape says little about its family, but 600 together say a lot. You measured that a missing family costs 15 to 25 points on that family, so knowing the family is worth more than any model change.
- Closest thing already tried: "400,000 more recombined characters". That added more of a family you already had; this adds other families and learns how much to trust each.
- How: (1) Build the new families from the 2,748 training pictures and from the font you already identified for Task 1. (2) With the present belief, compute for each shape s and family f the evidence E[s,f] = sum over the pictures of f of the likelihood of the 20 repeats. (3) Find family weights w by the usual iteration: r[s,f] = w[f]·E[s,f] / sum_g w[g]·E[s,g], then w[f] = mean over s of r[s,f]. Do it per mouse and jointly. (4) Use w as the prior in the belief and draw as now. (5) Read w: a family with weight near zero can be dropped, a family with a large weight deserves a denser practice set.
- Expected gain: 0.5 to 4
- Confidence: medium, because the method is safe and cheap; the size depends entirely on whether the true family is among those tried.
- Cheapest test: Simulate 300 shapes from one family with the response model, hide the family, run step 3, and see whether the right family gets the weight. Then repeat on held-out real characters mixed with a family that is not present.
- Give up if: on simulated data the weights do not find the true family for mouse 1, or on the real Task 4 responses all families end up with weights near their share of the practice set.
- Cost: under 1 hour on the Mac, since the likelihoods exist already.
- Rules: Step 3 fits about 30 numbers on the unlabelled Task 4 responses. That is learning from the Task 4 test recording in a mild form, so it must be asked first or held back until the hosts answer. The new families alone need no permission.
- Sources: none

## Idea 3: Belief over parts of the picture instead of whole pictures
- Task: 4
- Idea: Neurons in the mouse visual cortex see only a patch of the screen. So infer the picture patch by patch: a belief over what is in each region, held together by a prior on how parts join, and draw from that. The candidate list then has to cover parts, not whole shapes, and shapes of three parts or of loose strokes are covered automatically.
- New information or assumption: The response is roughly a sum of local contributions, and the official score is local too (contours within a few pixels). Your simulated results (42 for font characters, 21 for three-part shapes, 10 for random strokes) show that the present whole-picture list fails exactly where shapes are new combinations of parts.
- Closest thing already tried: "Searching for new pictures around the best ones". That looked for one better picture and found odd ones; this keeps a full belief over many part combinations and lets the existing drawing step average over them, so equally good odd pictures cancel instead of winning.
- How: (1) Measure for each neuron which region of the picture changes its predicted response (cover a region, see the change). (2) Cut the practice pictures into overlapping regions (for example 32 x 32, step 16) and cluster each region's content into a few thousand parts. (3) Start from the present top pictures. Repeatedly pick a region, propose parts for it, paste them in, score the whole picture with the response model times a prior for part joins (learned from the practice set), and sample one. (4) Keep a few thousand sampled pictures per shape with their weights and feed them to the present drawing step in place of the practice list.
- Expected gain: 0 to 3
- Confidence: low, because you say that for mouse 2 the response is the limit almost everywhere; the gain would come mostly from mouse 1 and from shapes that are unlike any whole practice picture.
- Cheapest test: Your simulated three-part shapes and random strokes for mouse 1, with the true shapes kept out of the part clusters. Compare with the present 21 and 10 points.
- Give up if: the simulated three-part score for mouse 1 does not rise by at least 3 points, or step 1 shows that most neurons depend on the whole picture.
- Cost: about 1 hour on the graphics card for the test; 3 to 4 hours for all 600 shapes.
- Rules: Uses only the response model and the practice set; nothing is learned from the Task 4 recording.
- Sources: none

## Idea 4: Marks of the recording clock inside the spike times
- Task: 3 mouse 2
- Idea: Look for traces of the absolute time of the recording in the spike times themselves, left by the spike sorting and not by the brain. Spike sorters work through a recording in fixed blocks of about two seconds; if spikes are slightly rarer or doubled at block borders, a trial that contains a border shows it at a position inside the trial that depends on where the trial sat in the recording.
- New information or assumption: Assumption: the recordings were sorted in blocks whose length is not a multiple of 7,500 samples in a way that repeats too often, and trials are exactly 7,500 samples apart or drift smoothly. If the block is 60,000 samples, the mark only gives the place modulo 8 (3 bits); with other common lengths it narrows a trial with a visible mark to a handful of places.
- Closest thing already tried: "Mains hum, screen refresh, breathing or another rhythm". A spectrum does not show this: the mark is a dip of a millisecond or less every two seconds, far too narrow and rare to stand out as a rhythm.
- How: (1) For the training trials of one recording compute the absolute sample of every spike as place number times 7,500 plus the offset in the trial. (2) Fold these times with candidate periods (59,000 to 66,000 samples in fine steps, and half and double of them, also allowing a trial length slightly different from 7,500) and make a histogram with bins of 3 to 30 samples. (3) Look for a period at which a narrow dip or peak appears, tested against shuffled places. (4) If one exists, add to each pair of trial and place the likelihood of the trial's spikes given the predicted position of the mark.
- Expected gain: 0 to 4
- Confidence: low, because most sorters hide their block borders well; but the best teams' 98 points before Task 4 need about 90% of mouse 2 placed right, which is hard to explain by better decoding alone, so some structural source probably exists.
- Cheapest test: Steps 1 to 3 on the labelled trials of one recording; a few minutes on the Mac.
- Give up if: no folding period gives a dip or peak beyond what shuffled places give.
- Cost: under 1 hour on the Mac.
- Rules: Uses only the released spikes and the order recovered from them, no file order or sample numbers. It exploits a trace of the processing and not of the brain, as the shared order does; you may want to ask the hosts as you did there.
- Sources: none

## Idea 5: Measure the ceiling for mouse 2 with mouse 1
- Task: 3 mouse 2
- Idea: Before spending more on mouse 2, find out how far 78 such neurons can go. Run the whole present method on mouse 1 with only part of its neurons, chosen to match mouse 2 in number and firing rates, and compare. Then do the reverse inside mouse 2: remove neurons step by step and see how the bits per trial fall.
- New information or assumption: Mouse 1 is a system where the method is known to work (10.93 bits). If it drops to about 9 bits with 78 matched neurons, mouse 2 is at the limit of its data and the remaining gain must come from a new source of information, not from decoding.
- Closest thing already tried: none
- How: (1) Draw 5 random sets of 78 neurons of mouse 1 whose firing rates match those of mouse 2, retrain the cheapest version of the pipeline, and note bits per trial and the share placed right. (2) For mouse 2 use 78, 60, 45 and 30 neurons and plot bits against the number of neurons; a straight rise that has not flattened says the limit is the number of neurons. (3) As a third check, simulate trials from your own response and noise model for mouse 2 and decode them: if the simulated share is also near 64%, the decoder uses what the model knows; if it is far higher, the real trials contain variation the model does not describe.
- Expected gain: 0 (it decides where the remaining hours go)
- Confidence: high that the test is informative, because it needs no new method.
- Cheapest test: Step 1 with the statistical decoder only, without the networks: under an hour on the Mac.
- Give up if: not applicable; either result is useful.
- Cost: 1 hour on the Mac for the decoder only; 2 to 3 hours on the graphics card with the networks.
- Rules: Uses only labelled trials.
- Sources: none

## Conclusions of yours that I doubt
- "Models of different kinds make nearly the same errors. That points to the data." It points equally to something all models lack. All of them learned from the same 2,748 pictures and none of them knows where the eye was (Idea 1). Check: if the errors of the response model on unseen characters are correlated between neighbouring trials of different characters, a shared hidden state is missing, and the data are not the limit.
- "Averages only add noise" for the usual response of a character in Task 3. With 16 or more labelled repeats of each character on the same neurons, a weighted mix of the picture prediction and the average should never be worse than the prediction alone if the weight is fitted per neuron on held-out trials. If it is worse, the weight was probably one number for all neurons, or the average was not corrected for the slow activity of its trials.
- "64% may be close to the limit." If Tasks 1 and 2 are near 100 for the best teams, their 98.2 to 98.5 needs about 95 in Task 3, so more than 90 for mouse 2. Either they have a source of information you lack, or something not allowed. Idea 5 tells you which of the two to believe.
- "About 34 of 100 in Task 4." This comes from held-out font characters. If the hosts' shapes are of another family, the true value can be far lower or higher. The best teams' rise from about 98 to 120 or 121 implies roughly 44 for them. Idea 2 gives an estimate without looking at any answer.
- "400,000 more recombined characters: dense enough." Dense for recombined characters, but the practice set as listed has no mirrored, turned, scaled or stroke-reduced characters. Density in one family says nothing about a family that is absent.

## Questions
- How large is the picture in degrees of visual angle, and is it on the screen for the whole 250 ms? This decides whether an eye shift of a few degrees matters (Idea 1) and how local the neurons are (Idea 3).
- Does the Task 4 belief use only the spike count per trial, or the time course inside the trial as well? And is the response to a new shape that spills into the first 50 ms of the following trial unused because the order in that recording may not be recovered?
- Was the response model for Task 4 trained as one shared picture network with a separate read-out per recording (all older recordings and the 340 Task 1 characters included), or was "learning from the older recordings" tried only for the matching model?
