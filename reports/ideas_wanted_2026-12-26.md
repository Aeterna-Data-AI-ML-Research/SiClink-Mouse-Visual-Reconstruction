# Ideas wanted: reading Chinese characters from mouse brain recordings

Status of December 26, 2026. This file stands on its own. It contains no competition data and no code.

**Your job:** suggest ideas that could bring a real jump, not fine-tuning. We are stuck at the limit of our present methods. Read "Already tried" before you answer: most first ideas are in there. Section 7 has the template for your answer.

## 1. The problem

Two mice looked at pictures of Chinese characters while the firing of single neurons in their visual cortex was recorded. From the firing alone we must produce the picture that was shown, as a 64 x 64 greyscale image, white on black.

**Score of one image (0 to 100):** the drawn contours are compared with the true ones, in four directions and at three levels of blur. Overlap divided by union. Before comparing, the scorer may turn the true picture by up to 10 degrees, shift it by up to 2 pixels and bend it by up to 2 pixels. An exact match gives 100. A wrong character still gets about 12 to 15.

**Total:** average of Tasks 1, 2 and 3 (at most 100) plus half of Task 4 (at most 50).

| Task | What is asked | Images |
|---|---|---:|
| 1 | 340 characters that are not in the training set, 20 repeats each, in 8 recordings | 2,720 |
| 2 | The 2,748 training characters in a further recording per mouse, 4 repeats each | 5,496 |
| 3 | The 2,748 training characters, **one single repeat** each, in 8 recordings | 21,984 |
| 4 | **New shapes** that need not be in any dictionary, 20 repeats each, 300 per mouse, different ones for each mouse | 600 |

## 2. The data

- One trial is 250 ms long. Given are the spike times (30,000 steps per second) and the number of the neuron. Nothing else: no eye position, no running speed, no raw voltage.
- **Tasks 1 to 3:** 134 neurons for mouse 1 and 78 for mouse 2, the same ones in all recordings.
- **Task 4:** a recording of its own with 125 and 68 neurons. Training trials: the 2,748 known characters, 5 repeats each. The new shapes were mixed in between them.
- For Tasks 1 to 3 each mouse has 4 labelled recordings. Every known character was shown 5 times in each. Four repeats are training trials, the fifth is its Task 3 trial.
- **Trials follow each other without a pause.** Activity runs over from one trial into the next, and slow changes last 8 to 12 trials.
- **The order of the characters is the same in all these recordings, for both mice.** Each recording is five passes through all 2,748 characters, each pass in its own order. We recovered this order from the spikes. It was our biggest step: 63 to 91.5 points.
- Which of the five repeats is missing (the Task 3 trial) is random in every recording.

## 3. Where we stand

Public score **110.87**. The best teams have about 120 to 121. Kaggle shows only the total; the split below is estimated from our own tests on held-out trials.

| Part | Our tests | What is missing |
|---|---:|---|
| Tasks 1 and 2 | nearly solved (the unseen characters of Task 1 are named and redrawn exactly as the hosts draw them) | about 1 point of the total |
| Task 3, mouse 1 | 93.5 of 100 | about 1 point |
| **Task 3, mouse 2** | **69 of 100** | **about 3 to 5 points** |
| **Task 4** | **about 34 of 100** | up to 33 points, much of it probably out of reach |

The tests for Task 3 are a little harder than the real task, so the real values are probably higher.
Before Task 4 existed, the best teams already stood at 98.2 to 98.5 of 100. We estimate about 94 for us on the same tasks. We do not know how they did it, or whether every method they used was allowed.

## 4. Question A: Task 3, mouse 2

**What we do.** Since the order is known, each recording has exactly one open place per character, and one Task 3 trial belongs into each place. So the question is: which trial belongs into which of 2,748 places? The evidence for a pair of trial and place:

1. how well the trial fits the usual response to that character (also predicted from the picture),
2. how well its beginning continues the trial before it, and its end leads into the trial after it,
3. how well it fits the slow activity of the surrounding 64 to 120 trials.

Recurrent networks (5 ms steps, forwards and backwards in time, a second stage trained on convincing wrong places) add to a statistical decoder. Then all trials and places are matched one to one by belief propagation.

**Result on held-out trials**

| | Mouse 1 | Mouse 2 |
|---|---:|---:|
| Put in the right place | 92.4% | 64.0% |
| Information per trial (11.4 bits would be certainty) | 10.93 bits | 8.94 bits |

**What we know about the errors of mouse 2** (measured with a slightly older version, 58% right):

- The right place is first in 58%, second in 10%, third to fifth in 11%, sixth to twentieth in 10%, later in 10%.
- 68% are right if both neighbouring trials are known, 52 to 54% if one is unknown, 36% if both are.
- 49% right for the quietest fifth of the trials, 72% for the busiest fifth.
- The stated certainty is honest.

**What we would like to know**

- Is there a source of information about a trial's place that we have not used at all?
- Is there a clearly better way to use 78 neurons in single 250 ms trials than networks trained on about 11,000 labelled trials per recording?
- How would you find out whether 64% is close to the limit of the data?

**Already tried**

| Idea | Result |
|---|---|
| The same spikes stored in two neighbouring trials | no: windows do not overlap |
| Refractory gap of a neuron across the border of two trials | real, but worth only 0.02 bits |
| Mains hum, screen refresh, breathing or another rhythm running through the trials | nothing above 20 Hz; below it is the slow activity we already use |
| Finer time steps (2.5 ms) | no gain |
| More, larger or different networks, both mice in one network, a transformer | the mixture is full, 0.00 to 0.01 bits more |
| Confident answers used as new training trials | no gain |
| Pairs of unknown neighbours scored together | the scores are right, but no gain in the end |
| Better estimate of the usual response of a character | the prediction from the picture is best; averages only add noise |
| Mouse 1's response to the same character as a help for mouse 2 | worse |
| Same missing repeat in several recordings | no: it is random |
| Interaction of a character with the one before it | nothing |
| Drawing a mixture of the likeliest characters instead of the best one | no gain |

## 5. Question B: Task 4, new shapes

**What we do**

1. **Response model.** Vision networks and a regression learn, from the 2,748 known characters, which response a picture causes. On characters they never saw they explain about **49% (mouse 1) and 55% (mouse 2)** of the repeatable part of the response. We think this is the main limit.
2. **Practice set.** About 1.04 million possible pictures: characters from open fonts, characters recombined from halves and thirds, random strokes, and signs of 24 further families (kana, Korean, Yi, Tangut, Khitan, Nushu, radicals, Latin and more).
3. **Belief.** For each new shape: how probable is each practice picture, given the average of the 20 repeats? Two further models that compare pictures and responses directly are added with a small weight.
4. **Drawing.** The picture is adjusted step by step until its expected official score over the believed pictures is highest. The scorer's turning, shifting and bending is part of this step.

**Result**, drawing characters that no model had seen: about 38 (mouse 1) and 30 (mouse 2) with 5 repeats, 38.5 and 31.5 with 16 repeats in the older recordings.
On simulated responses: about 42 and 32 for characters from fonts, 21 and 20 for shapes made of three parts, only about 10 for random strokes.

**What we have learned**

- If a kind of shape is missing from the practice set, it costs 15 to 25 points on that kind. We do not know how the hosts made the new shapes. They seem somewhat more unusual than ordinary characters.
- For mouse 1 strange shapes could be found with a better search. For mouse 2 the response itself is the limit nearly everywhere.
- Models of different kinds make nearly the same errors. That points to the data and not to the type of network.

**What we would like to know**

- How can a model predict the response to an unseen picture much better from only 2,748 pictures with 5 repeats and about 100 neurons? For example with knowledge about the mouse visual system, or with public recordings of other mice.
- Is there a better way to use the four older recordings of the same mouse (same characters, other neurons)?
- Is there a way to draw a shape without a list of candidates that beats ours?
- How would you make "new glyphs" if you were the host?

**Already tried**

| Idea | Result |
|---|---|
| Direct regression from the response to the picture | about 10 points |
| Networks that draw directly from the response | far below the present method, useful only as a starting picture |
| Searching for new pictures around the best ones, random walks through pictures | no gain: finds odd pictures that fit equally well |
| 400,000 more recombined characters | no gain, dense enough |
| Seven models of four kinds instead of four of one kind | less than 0.1 points |
| A public network pretrained on the visual cortex of other mice (Sensorium) | helps that network, but does not reach or complement ours |
| Learning also from the four older recordings | nothing for the matching model |
| Error model learned to tell pictures apart, error size per shape, full noise description | no gain |
| Weighting single trials, leaving out odd trials, later part of the response only | no gain |
| Simple average of the believed pictures | far worse (6 to 21 points) |

## 6. Rules every idea must respect

- Only the released spike recordings, training labels and training pictures may be used to recover the order. **Never** the order of the files or rows, the sample numbers, random seeds or time stamps.
- For Tasks 1 to 3, learning from the unlabelled test recordings is allowed. **For Task 4 we do not do it**, and we do not recover the order there, until the hosts have said whether that is allowed.
- No labelling by hand and no looking at the answers by eye.
- No predictions of other people. Everything must be reproducible by us from the data.
- Outside data and models are fine if they are public, free for everyone and properly licensed. Please give the source and the licence.
- One submission per day, so an idea must be testable on our own held-out trials first.

**Computing:** a Mac with 18 GB of memory, and about 10 hours on a rented graphics card with 24 GB. The competition ends on January 20, 2027.

## 7. How to answer

Write **one Markdown file** and nothing else. Name it `ideas_<your model name>.md`, for example `ideas_modelname.md`. The person who gave you this text saves it in the folder `reports/ideas/` of the project.

- At most **five ideas**, the best first. Fewer good ones are better than five.
- Use exactly the fields below, in this order and with these names, so that the files of several models can be compared field by field.
- Keep every field short: one to four sentences. Write "unknown" where you do not know. Do not invent numbers or sources.
- Plain text only: no tables, no pictures, no attached code. A formula or a few lines of pseudocode inside "How" are fine.

Copy this template:

```markdown
# Ideas from: <model name and version>

## Idea 1: <short title>
- Task: <3 mouse 2 | 4 | other>
- Idea: <what to do, in two or three sentences>
- New information or assumption: <what it uses that we do not use yet>
- Closest thing already tried: <line from "Already tried", or "none">, and why this is different
- How: <the steps, with the method, the inputs and the outputs>
- Expected gain: <points of the total, as a range such as 0.5 to 2>
- Confidence: <low | medium | high>, because <reason>
- Cheapest test: <a test on our own held-out trials that takes less than an hour>
- Give up if: <the result that proves the idea wrong>
- Cost: <hours on a Mac or on a graphics card with 24 GB>
- Rules: <why it respects section 6, or what must be asked first>
- Sources: <paper, data set or model with link and licence, or "none">

## Idea 2: <short title>
(the same fields)

## Conclusions of yours that I doubt
- <which conclusion of this file, why, and how to check it>

## Questions
- <what you would need to know to give better ideas, at most three>
```

Ideas of the kind "train a larger network", "average more models" or "tune the settings" do not help us now.
If you think one of our conclusions is wrong, say so in the section for doubts. That is as useful as a new idea.
