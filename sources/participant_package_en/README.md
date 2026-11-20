# Chinese Character Image Reconstruction from Mouse Visual Neural Activity

## Background and Competition Tasks

This competition asks how much of a Chinese character's visual form can be reconstructed from neural activity recorded while a mouse views it. Can a mapping learned from the training set generalize to new characters? Can it recover the same characters from neural responses recorded on a different day? Averaging responses across repeated presentations can reduce variability, but a visual stimulus may only appear once. How well can a single response support reconstruction?

For the scientific motivation and challenges, see [Background and Competition Tasks](BACKGROUND_AND_TASKS.md).

### Competition Tasks

**Task 1. Within-session reconstruction of unseen characters.** Training and test recordings come from the same session. Reconstruct a character absent from the training set using the responses to repeated presentations of that character.

**Task 2. Cross-day reconstruction of seen characters.** Reconstruct a character from the training set using responses to repeated presentations in a separate session recorded on a different day for the same mouse. This task measures reconstruction across recording days.

**Task 3. Within-session single-trial reconstruction of seen characters.** Reconstruct a character from the training set using a single trial from the same session that was excluded from training.

A test sample may contain responses to several presentations of the same character. You may select or combine trials within the sample. **Submit exactly one generated image per test sample for each of the three tasks.**

## Experimental Design and Provided Data

Mice viewed images of Chinese characters while neural activity was recorded. Each session presented **2,748 training images five times each** and **340 unseen test images 20 times each**. Each image appeared for 250 ms, and each presentation counted as one trial. A session contained `2,748 × 5 + 340 × 20 = 20,540` trials.

The training set and all three test sets include per-trial spike events timed relative to stimulus onset. The bundled DDPM example uses spikes to reconstruct images.

The organizers provide the official dataset as a separate download. Training samples include their reference images. Name each generated test image using the corresponding sample ID. Training images, submitted images, and scoring references are all **64×64 single-channel grayscale images**. The bundled `data/` directory contains a small dataset for trying out the code.

### Image and Session Splits

The official dataset contains **10 sessions from two mice**. Each mouse has four training sessions and one separate cross-day test session.

| Mouse | Training sessions used for shared training and Tasks 1 and 3 | Separate test session used for Task 2 |
|---|---|---|
| `mice1` | `session1` through `session4` | `session5` |
| `mice2` | `session1` through `session4` | `session5` |

### Training Data

All three tasks share the training set in `train/`. For each seen character in a training session, the set provides four of its five presentations and the corresponding image.

`2 mice × 4 sessions per mouse × 2,748 characters per session × 4 trials per character` gives **87,936 training trials**.

### Test Data

| Test directory | Included trials | Test samples | Test trials |
|---|---|---:|---:|
| `test/task1/` | Unseen characters from training sessions, with 20 trials per character | 2,720 | 54,400 |
| `test/task2/` | Seen characters from cross-day test sessions, with four trials per character | 5,496 | 21,984 |
| `test/task3/` | The single unused trial per seen character in each training session | 21,984 | 21,984 |

The three test sets contain **30,200 samples and 98,368 trials** in total. The organizers match each submission to its reference image by sample ID.

## 1. File Structure

### Participant Package

```text
participant_package_en/
├── README.md
├── BACKGROUND_AND_TASKS.md   # scientific background and competition tasks
├── SCORING.md                # OCF scoring and local usage
├── data/                     # bundled example data
│   ├── catalog.json          # data index
│   ├── train/                # training signals and character images
│   └── test/                 # unlabeled signals for all three tasks
├── src/
│   ├── __init__.py
│   ├── dataloader.py         # load spikes and character images
│   ├── spike_counts.py       # optional binned spike counts for the example
│   ├── submission.py        # save and package prediction images
│   └── ocf/
│       ├── __init__.py
│       ├── score.py         # score paired character images
│       ├── ocf_native.py     # CPU scoring
│       └── ocf_cuda.py       # optional CUDA scoring
└── example/
    ├── __init__.py
    ├── README.md             # example instructions
    ├── read_data.py          # read train and test samples
    ├── model.py              # spike-conditioned DDPM and sampling
    ├── train.py              # split data, train, and save checkpoints
    ├── predict.py            # predict and build the submission archive
    └── requirements.txt
```

The bundled `data/` directory is a subset of the official public dataset. It contains eight labeled training trials and two test samples per task. The test samples provide input signals and sample IDs for running the example.

### Official Dataset

Extract the official dataset ZIP supplied by the organizers into a separate directory.

```text
official_data/
├── catalog.json                # data index
├── train/                      # shared training set
│   ├── pictures.npz            # 2,748 training images at 64×64
│   ├── mice1/
│   │   ├── session1.npz
│   │   ├── session2.npz
│   │   ├── session3.npz
│   │   └── session4.npz
│   └── mice2/
│       ├── session1.npz
│       ├── session2.npz
│       ├── session3.npz
│       └── session4.npz
└── test/                       # unlabeled records for all three tasks
    ├── task1/                  # unseen characters within a session
    │   ├── mice1/
    │   │   ├── session1.npz
    │   │   ├── session2.npz
    │   │   ├── session3.npz
    │   │   └── session4.npz
    │   └── mice2/
    │       ├── session1.npz
    │       ├── session2.npz
    │       ├── session3.npz
    │       └── session4.npz
    ├── task2/                  # seen characters across days
    │   ├── mice1/
    │   │   └── session5.npz
    │   └── mice2/
    │       └── session5.npz
    └── task3/                  # single trials of seen characters within a session
        ├── mice1/
        │   ├── session1.npz
        │   ├── session2.npz
        │   ├── session3.npz
        │   └── session4.npz
        └── mice2/
            ├── session1.npz
            ├── session2.npz
            ├── session3.npz
            └── session4.npz
```

Each `session*.npz` contains the spike events for the corresponding mouse and session. For the official dataset, pass the directory that directly contains `catalog.json` to `--data` or `load_dataset()`.

## 2. Loading Data

`load_dataset()` returns a `SpikeDataset`. Each sample's `sample["trials"]` is a binary array of shape `(n_trials, n_units, n_time_bins)`. A single trial is a matrix with units as rows and time bins as columns. An entry is 1 if the unit fired at least once in that bin and 0 otherwise.

Time bins start at stimulus onset. The default bin width is 1 ms, so the 250 ms recording window has 250 columns. Set `bin_ms` to use a different bin width. Unit indices are consistent across sessions for the same mouse.

### Training Sets, Test Sets, and Trials

Use `split` to select the training or test set. The loader returns one sample at a time. The first axis of `sample["trials"]` indexes one or more presentations of the same character.

| Loader arguments | Trials per sample |
|---|---:|
| `split="train"` | 1 |
| `split="test", task="task1"` | 20 |
| `split="test", task="task2"` | 4 |
| `split="test", task="task3"` | 1 |

A test sample may contain one or more trials, and participants only need to submit one generated image per test sample.

For Task 1, `test[0]` returns the first test sample. `test[0]["trials"][0]` returns its first trial as a two-dimensional matrix. `len(test)` gives the number of images to generate, and `test[0]["trials"].shape[0]` gives the number of trials available for the first image.

After installing the example dependencies, run the following Python code from `participant_package_en/`.

```python
import torch

from src.dataloader import load_dataset

data_dir = "data"  # Use the directory containing catalog.json.
train = load_dataset(data_dir, split="train")
test = load_dataset(data_dir, split="test", task="task1", bin_ms=1)

image = train[0]["image"]
sample = test[0]
trials = sample["trials"]
x = torch.from_numpy(trials[0]).float()

print(image.shape)             # Image size: (64, 64).
print(sample["sample_id"])    # First demo ID: test_task1_pic0.
print(trials.shape)            # (20, n_units, 250)
print(x.shape)                 # (n_units, 250)
```

### Sample Fields

`train[0]` and `test[0]` each return a sample dictionary.

| Field | Type | Meaning |
|---|---|---|
| `sample_id` | `str` | Sample ID, such as `train_pic0` or `test_task1_pic0`. Use the test sample ID to name the generated image. |
| `mouse` | `str` | Mouse ID, such as `mice1`. |
| `session` | `str` | Recording session ID, such as `session3`. |
| `n_units` | `int` | Total number of units for the mouse, including units with no spikes in the trial. |
| `trials` | `numpy.ndarray` of `uint8`, shape `(n_trials, n_units, n_time_bins)` | Binary spike matrices for the sample's trials. `trials[0]` gives the first trial. |
| `image` | `numpy.ndarray` of `uint8`, shape `(64, 64)` | Reference grayscale image for training samples only, with pixel values from 0 to 255. |

Training IDs start at `train_pic0`. Each training record has its own ID, and multiple records can share one reference image. The test IDs start at `test_task1_pic0`, `test_task2_pic0`, and `test_task3_pic0` for their respective tasks. The demo and official datasets use separate sequences. Use IDs from the official test set in your submission.

### Reading the Full Training Set

All three tasks share one training set. When iterating through it, `trial` is the binary spike matrix for a single presentation, and `image` is its reference character image.

```python
from src.dataloader import load_dataset

train = load_dataset("data", split="train")
active_bins = 0
for sample in train:
    trial = sample["trials"][0]
    image = sample["image"]
    # Extract input features from trial and use image as the training target.
    active_bins += int(trial.sum())

print("Training samples:", len(train), "Active unit-time bins:", active_bins)
```

### Reading the Test Sets

Select a test set using `task`. For each sample, `sample["trials"]` contains the binary spike matrices for all its trials. You may use the trials within each sample as you choose. Generate one image per sample and use its sample ID as the file name.

```python
from src.dataloader import load_dataset

for task in ("task1", "task2", "task3"):
    test = load_dataset("data", split="test", task=task)
    total_trials = 0
    for sample in test:
        trials = sample["trials"]
        filename = sample["sample_id"] + ".png"
        # Reconstruct one image from trials and save it as filename.
        total_trials += trials.shape[0]

    print(task, "Test samples:", len(test), "Total trials:", total_trials)
```

To load a single task, use `load_dataset("data", split="test", task="task1")`. For the official dataset, replace `"data"` with the directory containing its `catalog.json`. Run `python -m example.read_data --data data` from the package directory to print statistics for the training set and all three test sets.

### Optional Binned Spike Counts

The DDPM example reads raw spike events with `load_blocks()` and uses `count_spikes()` to count events for each unit in each time bin. It averages the counts over repeated trials in a sample. The result has one row per sample and `n_units * n_time_bins` columns. `block.counts(bin_ms=50)` calls the same preprocessing.

```python
from src.dataloader import load_blocks
from src.spike_counts import count_spikes

block = load_blocks("data", split="train")[0]
counts = count_spikes(block, bin_ms=50)
print(counts.shape)  # (n_samples, n_units * n_time_bins)
```

## 3. Quick Start

Run these commands from `participant_package_en/` to try one epoch on the bundled `data/` directory.

```bash
python -m pip install -r example/requirements.txt
python -m example.train --data data --output runs_demo --epochs 1
python -m example.predict --data data --checkpoints runs_demo --output submission_demo
```

Training saves checkpoints in `runs_demo/`. Prediction writes two **64×64 grayscale PNGs** per task to `submission_demo/` and creates `submission_demo.zip`. For example, the first Task 1 prediction is `submission_demo/task1/test_task1_pic0.png`.

For the official dataset, set `--data` to the directory that directly contains `catalog.json`. The example trains from scratch for 10 epochs using the public training set, then loads the epoch-10 checkpoint for prediction. The diffusion and generation steps all operate on 64×64 images. Prediction uses `diffusers.DDPMScheduler` for 64 reverse diffusion steps. See the [DDPM Example](example/README.md) for details.

```bash
python -m example.train --data "/path/to/official_data" --output runs_full --epochs 10
python -m example.predict --data "/path/to/official_data" --checkpoints runs_full --output submission
```

## 4. Preparing a Submission

Generate one **64×64 single-channel grayscale PNG** per official test sample. Use a white character on a black background and name the file `<sample_id>.png`, for example `test_task1_pic0.png`. For Tasks 1 and 2, you may select or combine repeated trials within each sample to produce its single image.

The prediction script saves PNGs by task. After generating all three tasks, it verifies the file names and counts, then creates `submission.zip`. With `--task`, it saves images for the selected task only.

### Submission Archive Structure

The root of `submission.zip` contains three task directories. Each directory contains only PNG files for that task. The expected counts and names are shown below.

```text
submission.zip
├── task1/  (2 mice × 4 sessions per mouse × 340 characters per session = 2,720 images)
│   ├── test_task1_pic0.png
│   ├── ...
│   └── test_task1_pic2719.png
├── task2/  (2 mice × 1 session per mouse × 2,748 characters per session = 5,496 images)
│   ├── test_task2_pic0.png
│   ├── ...
│   └── test_task2_pic5495.png
└── task3/  (2 mice × 4 sessions per mouse × 2,748 characters per session = 21,984 images)
    ├── test_task3_pic0.png
    ├── ...
    └── test_task3_pic21983.png
```

`submission.zip` is an intermediate archive of predictions. Convert it with the Kaggle adapter (`python convert_to_kaggle.py submission.zip kaggle_submission.zip`), then upload `kaggle_submission.zip` to Kaggle.

## 5. Scoring

The competition uses **OCF** to compare each **64×64** generated image with its **64×64** reference image. Let $S_1$, $S_2$, and $S_3$ be the mean image scores for the three tasks. The final score is $(S_1+S_2+S_3)/3$. See [Scoring](SCORING.md) for the metric design, formulas, and instructions for running it locally.
