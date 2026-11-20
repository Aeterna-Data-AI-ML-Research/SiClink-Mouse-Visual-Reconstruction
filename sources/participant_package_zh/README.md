# 小鼠视觉神经信号汉字重建比赛

## 背景与比赛任务

从小鼠观看汉字时的神经活动中重建字形，有三个问题需要回答。训练中建立的神经响应与字形之间的对应关系，能否推广到训练中未出现的字？同一只小鼠的神经响应会随记录日期变化，其中是否仍有可用于重建的共性特征？多次呈现同一字并对响应取平均，通常能得到更稳定的响应估计。实际应用中，同一画面可能只出现一次。此时，仅凭一次观看的神经响应，能否较好地重建字形？

研究背景与挑战详见[《赛题背景与比赛任务》](赛题背景与比赛任务.md)。

### 比赛任务

**任务1　同场未见字生成。** 训练与测试来自同一 session。选手根据同一测试字多次呈现的放电记录生成字图，考察重建方法能否泛化到训练集中未出现的字。

**任务2　跨天已见字生成。** 选手根据同一只小鼠在额外测试 session 中的多次放电记录，重建训练集中已有的字。该 session 与训练记录来自不同日期，用于考察跨天条件下的重建表现。

**任务3　同场已见字单试次生成。** 测试与训练来自同一 session。选手仅根据一个训练时未见的试次重建已见字，考察没有重复呈现时的重建效果。

一个测试样本可能包含同一汉字多次呈现的放电记录，参赛者可自行选择和组合其中的试次。**三个任务均以测试样本为单位，每个样本只需提交一张生成图片。**

## 实验范式与提供的数据

实验中，小鼠观看汉字图像，同时记录神经活动。每场 session 播放 **2,748 张训练字图，每张 5 次**，以及 **340 张未见字测试图，每张 20 次**。每张图呈现 250 ms，每次呈现计为一条试次。每场共有 `2,748 × 5 + 340 × 20 = 20,540` 条正式试次。

训练集和三个任务的测试集都提供逐试次的放电记录，时间以该次字图呈现的起点为零。随包 DDPM 案例使用放电信号生成字图。

正式数据由赛事方另行提供下载。训练样本附有对应字图，测试样本按样本编号提交生成结果。训练字图、提交图片和评估标准图均为 **64×64 的单通道灰度图**。参赛者包内的 `data/` 只包含用于试跑的小样例。

### 字图、session 与任务划分

正式数据包含 **2 只小鼠、10 场 session**。每只鼠有四个训练 session 和一个跨天测试 session。

| 小鼠 | 训练 session，供共享训练和任务1、3 | 额外测试 session，仅供任务2 |
|---|---|---|
| mice1 | session1 至 session4 | session5 |
| mice2 | session1 至 session4 | session5 |

### 训练数据

完整数据的 `train/` 是三个任务共用的一份训练集。每个训练 session 中，已见字的 5 次播放取 4 次，提供这 4 条试次及对应字图。

`2 只鼠 × 每鼠 4 场 × 每场 2,748 字 × 每字 4 次`，共 **87,936 条训练试次**。

### 测试数据

| 测试目录 | 取哪些试次 | 测试样本数 | 测试试次数 |
|---|---|---:|---:|
| `test/task1/` | 训练 session 的未见字，每字提供 20 次 | 2,720 | 54,400 |
| `test/task2/` | 跨天测试 session 的已见字，每字取 4 次 | 5,496 | 21,984 |
| `test/task3/` | 训练 session 的已见字，每字取未用于训练的那一次 | 21,984 | 21,984 |

三项测试合计 **30,200 个样本、98,368 条试次**。标准字图由主办方按样本编号查找。

## 1. 文件结构

### 参赛者包和案例

```text
参赛者包和案例/
├── README.md
├── 赛题背景与比赛任务.md     # background, challenges, and tasks
├── 得分指标.md             # OCF scoring and local usage
├── data/                  # bundled example data
│   ├── catalog.json       # data index
│   ├── train/             # training signals and character images
│   └── test/              # unlabeled signals for all three tasks
├── src/
│   ├── dataloader.py      # load spikes and character images
│   ├── spike_counts.py    # optional binned spike counts for the example
│   ├── submission.py      # save and package prediction images
│   └── ocf/
│       ├── score.py       # score paired character images
│       ├── ocf_native.py  # CPU scoring
│       └── ocf_cuda.py    # optional CUDA scoring
└── example/
    ├── README.md          # run the example or replace the model
    ├── read_data.py       # read train and test samples
    ├── model.py           # spike-conditioned DDPM and sampling
    ├── train.py           # split data, train, and save checkpoint
    ├── predict.py         # predict and build submission archive
    └── requirements.txt
```

`data/` 是正式公开数据的子集。训练部分提供 8 条带字图的试次。三个任务各有 2 个测试样本，测试部分只提供输入信号和样本编号，供试跑使用。

### 正式数据包

将赛事方提供的 `siclink汉字解码比赛_选手下载数据集.zip` 解压到单独目录。

```text
正式数据目录/
├── catalog.json                # 数据索引
├── train/                      # 三个任务共用的训练集
│   ├── pictures.npz            # 2,748 张 64×64 训练字图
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
└── test/                       # 三个任务的无标签测试记录
    ├── task1/                  # 同场未见字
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
    ├── task2/                  # 跨天已见字
    │   ├── mice1/
    │   │   └── session5.npz
    │   └── mice2/
    │       └── session5.npz
    └── task3/                  # 同场已见字单试次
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

每个 `session*.npz` 包含该小鼠在对应场次的放电记录。使用正式数据时，将 `--data` 或 `load_dataset()` 的数据路径指向直接包含 `catalog.json` 的目录。

## 2. 数据读取

`load_dataset()` 返回 `SpikeDataset`。读取一个样本时，`sample["trials"]` 直接给出形状为 `(试次数, unit 数, 时间窗数)` 的 0/1 数组。每条试次的二维矩阵以 unit 为行、时间窗为列。某个 unit 在同一窗内至少放电一次就记为 `1`，其余位置为 `0`。

时间窗从每次呈现开始划分。默认窗宽为 1 ms，250 ms 的记录窗口对应 250 列。可在读取时用 `bin_ms` 指定窗宽。同一只鼠的各个 session 使用同一套 unit 编号。

### 训练集、测试集和试次

`split` 决定读取训练集还是测试集。两者都按**样本**读取，每个样本的 `trials` 第一维对应同一个字的一次或多次呈现。

| 读取方式 | 一个样本包含的试次 |
|---|---:|
| `split="train"` | 1 条 |
| `split="test", task="task1"` | 20 条 |
| `split="test", task="task2"` | 4 条 |
| `split="test", task="task3"` | 1 条 |

注意，各任务的测试样本可以包含一条或多条试次，参赛者只需为每个测试样本提交一张对应的生成图。

例如，读取任务1时，`test[0]` 取第一个测试样本，`test[0]["trials"][0]` 直接给出第一条试次的二维矩阵。`len(test)` 是要生成的图片数，`test[0]["trials"].shape[0]` 是生成第一张图可使用的试次数。

安装案例依赖后，在 `参赛者包和案例/` 目录运行以下 Python 代码。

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

### 返回字段

`train[0]` 和 `test[0]` 都返回一个样本字典。

| 字段 | 类型 | 含义 |
|---|---|---|
| `sample_id` | `str` | 样本编号，例如训练样本 `train_pic0`、任务1的测试样本 `test_task1_pic0`。生成图片使用对应的测试样本编号命名 |
| `mouse` | `str` | 小鼠编号，例如 `mice1` |
| `session` | `str` | 记录场次编号，例如 `session3` |
| `n_units` | `int` | 该小鼠的 unit 总数，包含本试次中没有放电的 unit |
| `trials` | `numpy.ndarray`（`uint8`，形状 `(n_trials, n_units, n_time_bins)`） | 样本中各试次的 0/1 放电矩阵。`trials[0]` 取第一条试次的二维矩阵 |
| `image` | `numpy.ndarray`（`uint8`，形状 `(64, 64)`） | 仅训练样本提供的标准灰度图，像素值为 0–255 |

训练样本从 `train_pic0` 开始编号。每条训练记录有自己的编号，多条记录可以对应同一幅字图。三个测试任务分别从 `test_task1_pic0`、`test_task2_pic0`、`test_task3_pic0` 开始编号。随包样例和正式数据各自编号，提交时使用正式测试集返回的编号。

### 读取整个训练集

三个任务共用一份训练数据。逐个读取训练样本时，`trial` 是单次试次的 0/1 放电矩阵，`image` 是对应的训练字图。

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

### 读取各任务的测试集

用 `task` 指定任务。遍历测试集时，`sample["trials"]` 给出该样本所有试次的 0/1 放电矩阵。可按自己的方法使用组内试次，最后为每个样本生成一张图，文件名使用该样本的编号。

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

只想读取一个任务时，可直接写 `load_dataset("data", split="test", task="task1")`。使用正式数据时，把 `"data"` 换成解压后包含 `catalog.json` 的目录。也可在参赛者包目录执行 `python -m example.read_data --data data`，查看训练集和三个测试集的统计。

### 可选的分窗计数

DDPM 案例用 `load_blocks()` 读取原始放电事件，通过 `count_spikes()` 统计每个 unit 在各时间窗内的实际放电次数，并对同一样本内的重复试次取平均。返回的数组每行对应一个样本，列数为 unit 数乘以时间窗数。也可通过 `block.counts(bin_ms=50)` 调用同一方法。

```python
from src.dataloader import load_blocks
from src.spike_counts import count_spikes

block = load_blocks("data", split="train")[0]
counts = count_spikes(block, bin_ms=50)
print(counts.shape)  # (n_samples, n_units * n_time_bins)
```

## 3. 快速开始

在 `参赛者包和案例/` 目录执行以下命令，用随包的 `data/` 试跑一轮。

```bash
python -m pip install -r example/requirements.txt
python -m example.train --data data --output runs_demo --epochs 1
python -m example.predict --data data --checkpoints runs_demo --output submission_demo
```

训练权重保存到 `runs_demo/`。预测在 `submission_demo/` 中生成三个任务各两张 **64×64 灰度 PNG**，并打包为 `submission_demo.zip`。例如，任务1的第一张图片为 `submission_demo/task1/test_task1_pic0.png`。

用正式数据时，将 `--data` 指向解压后直接包含 `catalog.json` 的目录。案例用公开训练数据从头训练 10 轮，预测加载第 10 轮的权重。加噪、去噪和生成均使用 64×64 图像，预测调用 `diffusers.DDPMScheduler` 完成 64 步反向采样。[案例和代码说明](example/README.md)

```bash
python -m example.train --data "/path/to/official_data" --output runs_full --epochs 10
python -m example.predict --data "/path/to/official_data" --checkpoints runs_full --output submission
```

## 4. 制作提交包

用下载的正式测试数据生成图片。每个测试样本对应一张 **64×64 单通道灰度 PNG**，黑底白字，文件名为 `<sample_id>.png`，例如 `test_task1_pic0.png`。任务1和任务2可自行选择、组合同组的重复试次，每组只交一张图。

预测脚本会按任务保存 PNG，并在三个任务都完整预测后校验文件名和数量，自动生成 `submission.zip`。用 `--task` 指定单个任务时，脚本只保存该任务的图片。

### 提交包结构

`submission.zip` 根目录含三个任务目录，每个目录只放该任务的 PNG。正式数据的图片数量与文件名如下。

```text
submission.zip
├── task1/（应提交 2 只鼠 × 每鼠 4 场 × 每场 340 字 = 2,720 张图）
│   ├── test_task1_pic0.png
│   ├── ...
│   └── test_task1_pic2719.png
├── task2/（应提交 2 只鼠 × 每鼠 1 场 × 每场 2,748 字 = 5,496 张图）
│   ├── test_task2_pic0.png
│   ├── ...
│   └── test_task2_pic5495.png
└── task3/（应提交 2 只鼠 × 每鼠 4 场 × 每场 2,748 字 = 21,984 张图）
    ├── test_task3_pic0.png
    ├── ...
    └── test_task3_pic21983.png
```

`submission.zip` 是预测图片的中间产物。请用 Kaggle 转换器运行 `python convert_to_kaggle.py submission.zip kaggle_submission.zip`，再将转换后的 `kaggle_submission.zip` 上传到 Kaggle。

## 5. 评分指标

比赛采用 **OCF** 指标，将每张 **64×64** 生成图与对应的 **64×64** 标准字图逐张比较。设 $S_1$、$S_2$、$S_3$ 为三个任务各自的逐图均分，则比赛总分为 $(S_1+S_2+S_3)/3$。指标设计与计算公式见[《得分指标》](得分指标.md)。
