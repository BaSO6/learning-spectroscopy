# Huginn-0125 梯度截断与首槽复制检验

完整实验数字见[结果](results.md)。

在公开 Huginn-0125 基座上固定八轮前向计算、Full-KV 和 LoRA 配方，改变任务适配时通过计算图回传的轮数。每个独立种子共享训练轨迹、样本顺序和适配器初始化。五对种子为 711–715。另用种子 711 的 Mean-KV、八轮反传作为缓存对照。

## 可以从输出核算什么

每道题在相同账本前缀后查询 OLD 和 NEW。读第二个答案前，我们改变已输入的第一个符号。GT 给定真正的 OLD，Swap 把正确的 NEW 提前放在首槽，Wvar 给另一活跃寄存器的当前值。两个随机干扰值 a、b 均在合法词表内，与目标寄存器的全部历史值及其他寄存器的当前值均不同。clean 单独询问 NEW。每条轨迹的前缀缓存只计算一次，各个双槽条件使用相同的初始潜状态随机数。

用 C 衡量模型追随无关首槽符号的程度。这里 p(a|b) 表示首槽填 b 时第二槽回答 a 的概率。

```text
C = ((p(a|a) - p(a|b)) + (p(b|b) - p(b|a))) / 2
S = p(NEW) - p(OLD)
D_swap = S(GT) - S(Swap)
```

事先指定的主距离是最后一批 32 次干扰更新，辅助距离是 20 次。每个距离 64 条共同轨迹。目标寄存器最后一次更新与这批干扰之间有时已有其他更新，实际距离至少为该值。每个检查点还有独立的 40 条短距离校准轨迹，用于比较基本任务能力。Top-20 输出保持全词表原始概率。每个缺失候选的上界取榜尾概率与未返回总概率质量的较小者。CSV 中上下界度量 API 截断产生的误差。训练种子是推断跨运行稳定性的重复单位。这里的单终点判断使用落盘的固定规则，操作人员可以看到含 K 的训练目录名。

## 配置与数据

- [事前方案](preregistration.json)列出等预算、短距能力匹配及训练损失匹配判据。模型每 20 个优化器更新保存一次。能力匹配要求两分支短距正确答案平均概率至少 0.80、差不超过 0.05。独立的损失匹配要求末 20 步训练交叉熵两者均低于 1、比值不超过 1.25。匹配失败时保留空值。
- [单终点次要阈值](secondary_threshold.json)单独记录以 711 号配对为校准的前瞻检验。阈值在 712 的第一个终点汇总生成前锁定。后续四对的每个检查点只用其自身的 Top-20 输出读数判定。
- [实验入口](huginn_confirmation.py)、[语料哈希](training_data_manifest.json)、[查询集](fixtures.json)、[前向与梯度自检](path_audit.json)、[软件环境](environment.json)和[权重指纹](model_sha256.txt)记录复现条件。原训练脚本所用模型代码副本在 model_source 中。用相同输入和初态比较第一个 LoRA-B 矩阵，K2/K8 前向 logits 最大差为 0，梯度范数分别为 8.041 和 11.946。
- [Ouro 对照脚本](ouro_control.py)在另一台 A100 上验证 6 个已有 Ouro-1.4B 检查点。适配器属于 confirm12 的 plain_matched 分支，均以 [SHA-256](ouro_adapter_sha256.txt) 核对。这个跨家族对照与 Huginn 共享任务生成规则，各自使用训练时的单 token 有效词表。
- [原 Phase 3 的三组汇总](phase3_huginn_results.json)来自早期单种子实验的实际 JSON。早期脚本丢弃了 Huginn 的适配器。全部 66 个新检查点均记录了[SHA-256](adapter_sha256.txt)，远端位于 `zenith:/root/loop_reverse_eng_runs/huginn_evidence_20261202/s*_*/step*.safetensors`。

## 迁移与独立题面

[Ouro 短反传程序](ouro_truncation.py)在三个全新种子上以同一 960 条、120 步预算训练 R=4 的 K1 和 K4。对两段 Full-KV 前向逐轮检查缓存的建图标志及实际 K/V 梯度。报告中的跨家族标签指反传覆盖四分之一或覆盖全部前向轮数。Ouro 适配器保存在 `huawei-current:/home/ma-user/work/fish_ouro_20261202/control/ouro_truncation/`。单条无填充前向对全部 12 个 Ouro 终点的主指标进行了复核。[梯度检查](ouro_truncation/audit.json) · [12 个端点单题复算](ouro_singleton.csv) · [Ouro 新适配器哈希](ouro_truncation_adapter_hashes.txt)

独立查询面沿用同一模型、阈值、数据生成规则和 C。查询种子 624123 在第 715 号 K2 结果产生后固定，64 条新前缀与主面板无重合。此项检验衡量更换查询后结果的稳定性，同一训练模型在两个面板上仍只算一个终点。[独立面板程序](secondary_bank.py)

早期 Qwen 开放集对照用标准非循环 Qwen2.5-1.5B 测 D_swap，历史 JSON 未包含 C。[原始 Qwen 结果](qwen_legacy/phase2_qwen_results.json) · [本轮 Qwen 对照](../qwen_control/README.md)

## 独立复算

在本目录运行下列命令。汇总程序只使用 Python 标准库，从逐题 Top-20 中独立构造 C 和 D 的上下界，并与训练脚本的输出交叉检查。完整分布的指定候选概率随原始记录保存，方便审计。目录内的代码可以按相同训练数据和条件重新运行，涉及 Huginn 的重训需要可运行模型的 GPU 环境。

```sh
python3 summarize_huginn.py
```

[endpoints.csv](endpoints.csv)记录等预算终点，[paired.csv](paired.csv)记录配对条件，[analysis.json](analysis.json)记录配对方向的汇总，[endpoint_predictions.csv](endpoint_predictions.csv)记录前瞻阈值在独立终点和对照上的读数。训练结果可归因的范围是这次 LoRA 任务适配，原始 Huginn 基座的预训练历史在所有分支相同。[Huginn 原论文](https://arxiv.org/abs/2502.05171)
