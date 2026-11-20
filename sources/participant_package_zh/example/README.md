# 条件 DDPM 字图生成案例

## 试跑

在 `参赛者包和案例/` 目录打开终端，用随包数据试跑三个任务。

```bash
python -m pip install -r example/requirements.txt
python -m example.train --data data --output runs_demo --epochs 1
python -m example.predict --data data --checkpoints runs_demo --output submission_demo
```

训练把权重保存到 `runs_demo/`。生成结果如下，每张 PNG 都是 64×64 单通道灰度图。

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

## 使用正式数据

将路径换成解压后直接包含 `catalog.json` 的正式数据目录。训练默认 10 轮，预测读取同一次训练保存的权重。

```bash
python -m example.train --data "/path/to/official_data" --output runs_full --epochs 10
python -m example.predict --data "/path/to/official_data" --checkpoints runs_full --output submission
```

正式预测生成 `submission/` 和 `submission.zip`。

本方案为试例方案，参赛选手可自行修改模型。
