# 循环 Transformer 的缓存校准实验

从头训练一个宽度 64、4 个查询头、3 轮共享的因果 Transformer。输入是结构化写入事件，键有 4 个大类、每类 8 个细键，值有 16 种。目标键在前缀出现两次，OLD 和 NEW 分别取第一次和第二次写入值，监督使用 16 类交叉熵。模型输出完整 16 类概率。`neutral`、`old`、`new`、`foil` 四个首槽条件在同一前缀下只改变一个值，`foil` 保证有别于 OLD、NEW。两个问题均有评测。

| 配置 | 实现 |
| --- | --- |
| `full` | 4 个查询头和 4 个独立 KV 头，全位置可见 |
| `gqa`, `mqa` | 4 个查询头分别读取 2 或 1 个 KV 头，规范复制同组 K、V |
| `latent` | 每个输入先线性压到共同的 8 维表示，再生成所有头的 K/V |
| `topk` | 每头按当前查询的分数在可见位置取前 4 个，再做 softmax |
| `local_block` | 保留最近 8 个位置以及跨该边界的未完整块，更旧的每个完整 4 位置块平均 K、V，以块末位置计算距离偏置 |
| `mean_round` | 前缀正常执行 3 轮，再将 3 份前缀 K/V 按轮平均，查询各轮均读取同一均值，保留当前查询的本轮 K/V |
| `latent_topk` | 先做共同低秩投影，再做查询相关 top-4，作为未见组合 |
| `full_clone` | 每个训练后 `full` 冻结复制成逐轮独立的块，逐题检查全部输出概率 |

实现采用普通张量操作，训练和推理共用同一注意力定义。低秩、选择和分块只实现表中所列操作。实现会在部分路径展开 K/V 或计算所有分数，因此这个实验度量的是行为，物理缓存占用、运行时路由成本和真实模型的工程加速均需另外测量。

## 实验设计

固定种子 1101、1102 用于开发，2201、2202 用于确认。相同种子下，各机制使用完全相同的 640 批数据，每批 80 条；种子同时影响数据和参数初始化。在不同形状的模块间保留默认初始化，参数量见 `results/models.csv`。训练距离均匀采样 2 至 20，活跃键数 3 至 8，与目标同大类的干扰键数 0 或 1，首槽值的选择和目标问题独立。全部模型共用一组预先生成的评测轨迹。距离 `d` 是第二次目标写入和查询之间的事件个数，含强制首槽，但不含查询本身。`phase` 是该次目标写入位置模 4。输出 4 种相位、2 种问题、4 种首槽条件。

共享评测有 2016 条前缀，覆盖距离 3、8、9、16、17、24、28，活跃键数 3 或 8，同类干扰键数 0、1 或 2。960 条落在训练条件范围内，1056 条含超范围距离或未见过的双同类干扰。每种条件下 12 条前缀。每个运行有 16128 次末位置预测。证据的训练副本数取独立训练运行数。重复使用同一前缀的 8 项读出及冻结克隆共享信息。

## 复现与文件

在安装了 NumPy、PyTorch 和 CUDA 的目录运行以下命令。实验在 Huawei 的一张 A100 80 GB 上使用 PyTorch 2.14.0+cu130。

```sh
CUDA_VISIBLE_DEVICES=0 python -u run.py
CUDA_VISIBLE_DEVICES=0 python export_cases.py
CUDA_VISIBLE_DEVICES=0 python equivalence.py
```

- `cases.py` 定义完整训练与评测数据。`model.py` 定义注意力、因果掩码与循环。`run.py` 固定训练预算和评估。
- `results/eval_prefixes.jsonl.gz` 含共享题组的逐事件键和值。`results/data_manifest.json` 含训练数据哈希和评测计数。
- `results/responses.csv.gz` 每行包含运行、轨迹、测试条件、正确/旧/新/干扰值及完整概率 `p0` 至 `p15`。`results/models.csv` 给出标签、种子、开发/确认归属、参数量及训练父模型。无须解包单运行检查点即可分析两表。
- `results/runs/` 保留逐运行 `.pt` 权重和训练轨迹摘要 `.json`。`full_clone` 可以从相应 `full` 重建，清单的参数量标为其训练父模型的参数量。
- `equivalence.py` 将已训练 GQA、MQA 的 KV 权重按组复制到全头 MHA，另将低秩投影矩阵相乘写入全秩容器，在相同题组比较输出。`results/dense_equivalence.json` 记录 FP32（允许 TF32）和 FP64 计算的最大概率差、argmax 差异数。由权重构造可知数学上等价；实测差异体现浮点路径。

## 额外预算验证

`budget_shift.py` 对两个新种子 3301、3302 训练相同八种机制，各保留第 640、1280 步检查点和冻结克隆。前 640 步使用主实验学习率调度，后 640 步延续 AdamW 状态，学习率固定为主调度的末值 0.000375。两个时点使用同一份评测题，路径为 `budget_shift/step640/` 和 `budget_shift/step1280/`。它们是同一训练轨迹的两个观测。每一时点只有 16 个独立训练分支。

```sh
CUDA_VISIBLE_DEVICES=0 python -u budget_shift.py
```

## 训练后即时替换算子

`switch.py` 在主实验的四个种子上固定训练终点和所有输入，替换推理操作，同时保留相应的原生推理读数。`full` 上开启 `topk`、`local_block` 或 `mean_round`，以及将已有 K/V 头按组平均成 2/1 组、对联合 K/V 投影做截断 SVD 至秩 8。截断和平均是指定的确定性参数映射。对训练在 `topk`、`local_block`、`mean_round` 的终点分别切回 Full 读法；另在 `latent` 与 `latent_topk` 两种训练终点上开关稀疏读法。全过程无梯度更新。

44 个切换条件的逐题 16 值概率在 `switch/responses.csv.gz`，原生结果用 `switch/models.csv` 的 `training_parent` 联接 `results/responses.csv.gz`。`switch/contrasts_by_cell.csv.gz` 将同一轨迹上的切换差按距离、活跃键数、干扰键数、问题与首槽汇总。`delta` 表示改变后减原生。基础模型和切换后的因果差异回答两个不同问题，分别保留 `trained_mechanism` 和 `eval_operator`。

```sh
CUDA_VISIBLE_DEVICES=0 python -u switch.py
python summarize_switch.py
python validate.py results budget_shift/step640 budget_shift/step1280 switch
```
