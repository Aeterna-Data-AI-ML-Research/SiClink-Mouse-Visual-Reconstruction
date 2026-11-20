# Conditional DDPM Example for Chinese Character Image Reconstruction

## Quick Start

Open a terminal in `participant_package_en/` and try all three tasks with the bundled sample data.

```bash
python -m pip install -r example/requirements.txt
python -m example.train --data data --output runs_demo --epochs 1
python -m example.predict --data data --checkpoints runs_demo --output submission_demo
```

Training saves the model weights to `runs_demo/`. Prediction produces the files below. Each PNG is a 64×64 single-channel grayscale image.

```text
submission_demo/
├── task1/
│   ├── test_task1_pic0.png
│   └── test_task1_pic1.png
├── task2/
│   ├── test_task2_pic0.png
│   └── test_task2_pic1.png
└── task3/
    ├── test_task3_pic0.png
    └── test_task3_pic1.png
submission_demo.zip
```

## Run on the Official Dataset

After extracting the official dataset, point `--data` to the directory that contains `catalog.json`. Training runs for 10 epochs by default. Prediction loads the weights saved by that training run.

```bash
python -m example.train --data "/path/to/official_data" --output runs_full --epochs 10
python -m example.predict --data "/path/to/official_data" --checkpoints runs_full --output submission
```

Prediction produces `submission/` and `submission.zip`.

Participants can modify the example model or use their own.
