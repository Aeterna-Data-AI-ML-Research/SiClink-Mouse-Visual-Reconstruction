# Official full dataset

Place the Kaggle directory `siclink_chinese_character_decoding_dataset/` contents here
so that `catalog.json`, `train/`, and `test/` sit at this path.

Expected layout:

```text
data/official_dataset/
├── catalog.json
├── train/
│   ├── pictures.npz
│   ├── mice1/session{1..4}.npz
│   └── mice2/session{1..4}.npz
└── test/
    ├── task1/...
    ├── task2/...
    └── task3/...
```

Download (after joining the competition and accepting rules):

```bash
export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"  # or use kaggle.json
python -m kaggle competitions download \
  -c siclink-mouse-visual-reconstruction-bci-challenge \
  -p data/raw
# then extract `siclink_chinese_character_decoding_dataset/` into this folder
```

This directory is gitignored (large binaries). Keep only this README / `.gitkeep` in version control.
