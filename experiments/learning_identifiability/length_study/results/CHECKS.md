# 实验复核记录

2026-12-11，华为云 ModelArts。三份长度扫描与两套盲测共 13 份模型端原始 JSON 均与云端 SHA-256 摘要一致。初始模型权重、运行环境、两份公共父模块及各组实验开跑时的代码和协议摘要均已归档。[模型端数据摘要](cloud_data.sha256) · [运行环境](cloud_runtime.txt) · [首轮盲测冻结收据](transfer_receipt.json) · [补充盲测冻结收据](../answer_first/results/transfer_receipt.json)

## 独立复算检查

All arms use the same six items. All equal-length control responses coincide in the one- and three-step runs.
The 6+36+36 sum problems are mutually disjoint even after swapping operands. Both masked datasets contain 128 trials; answer tokens differ at 2 tokens only in the secondary study.
All 972 sensitivity cells are present. Equal-length balanced accuracy is 0.5. Known-means accuracy upper-bounds measured tangent-classifier accuracy throughout.
Direct 24-dimensional Gaussian Monte Carlo check: 0.982210 vs analytic 0.982492 on 200,000 draws (fixed seed).
