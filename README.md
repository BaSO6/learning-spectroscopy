# Teaching models to reveal how they learn

This private reviewer archive accompanies the [manuscript](paper/main.pdf) and [Supplementary Information](paper/appendix.pdf). A trainer assigns a continuous weight to each sampled answer’s policy gradient and carries forward part of its previous update. The observer estimates both quantities from changes in diagnostic answer probabilities. The decisive test freezes the estimates and applies them to a second Ouro-1.4B model that samples and learns on three new tasks.

## Reproduce the main result on a CPU

Use Python 3.10 or later and an account with read access to this repository. Run these commands from a shell. The source checkout contains the records for all five main figures. The large endpoint arrays are optional for this first check.

```bash
gh repo clone BaSO6/learning-spectroscopy
cd learning-spectroscopy
git checkout v1.0.0-review
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python tools/check_results.py
python experiments/learning_identifiability/online_rl/analyse.py
```

The first command after installation reads the squared norms for each parameter block and reports task-specific and pooled errors. It also checks the duplicate projections in Fig. 5c and prints reference values for Figs. 1–3. The second command runs the original scorer. It verifies the source and training-law commitments, frozen estimates and prediction receipts, refits the one-step coefficients from their calibration measurements, then regenerates `summary.json`, `trajectory_metrics.csv`, `heldout_credit.csv` and `recovered_laws.csv` next to the scorer. Numerical comparisons allow for floating-point rounding across installations.

### What Fig. 4 measures

Each preparation has one starting checkpoint. Each trainer samples two digits from its **own current policy**, using the first digit to condition the second. Each update uses four sampled answers. Within a matched stream the sealed and recovered trainers receive the same random uniforms. Stream B repeats the comparison with new uniforms. The three tasks are product, difference and complement of a sum. Each trajectory starts with zero velocity.

| Preparation | Held-out answer weighting R² | Estimated momentum | Output-change R², A, step 16 | Full displacement error, A | Full displacement error, B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untouched | 0.8380 | 0.5732 | 0.8291 | 31.65% | 24.70% |
| Task only | 0.9790 | 0.6821 | 0.9509 | 29.67% | 16.12% |
| Structured | 0.9948 | 0.7001 | 0.9922 | 14.50% | 4.20% |

The sealed momentum was 0.7127. The answer-weight score uses 192 newly sampled answers per preparation. At each horizon the output score pools the changes in 32 held-out diagnostic log odds on each of three tasks relative to its own starting outputs. The 79,691,776 active parameters are the query, output and feed-forward down projections in layers 20–23.

For task $j$, write $d_j=W_{16,j}-W_{0,j}$ and let $\hat d_j$ be the recovered trainer’s displacement from the same start. The pooled parameter error is

$$E=\sqrt{\frac{\sum_j\|\hat d_j-d_j\|_2^2}{\sum_j\|d_j\|_2^2}}.$$

On stream A, the structured errors were **3.7842%, 2.9584% and 15.4536%**. The equal-task mean was **7.3987%**. Complement contributed **87.4384%** of the squared true displacement, giving a pooled error of **14.5028%**. Stream B gave **4.1993%** by the same calculation. Tables S14–S17 on PDF pages **56–57** include the weighting-function fit, baselines, per-task errors and independent-seed controls. The two streams describe sampling variation conditional on each checkpoint. The six-seed interval in Extended Data Fig. 4b comes from a separate fixed-answer small-model confirmation.

### Verify the full parameter arrays

The private [endpoint release](https://github.com/BaSO6/learning-spectroscopy/releases/tag/online-rl-endpoints-v1) holds all nine FP32 truth/recovered pairs for stream A (3.60 GB compressed, decimal). Each NPZ contains two flattened cumulative displacements in the tensor order listed in its score file. The second matched stream and independent-seed controls retain per-step tensor reductions and functional traces.

```bash
gh release download online-rl-endpoints-v1 --dir review-assets/endpoints
(cd review-assets/endpoints && shasum -a 256 -c ../../checksums/online-endpoints.sha256)
python tools/check_results.py --arrays review-assets/endpoints
```

On Linux, `sha256sum -c` can replace `shasum -a 256 -c`. The last command checks each array against its recorded endpoint hash, recomputes the true, recovered and difference squared norms in float64 for all twelve tensors, and compares those sums with the original score records.

## Run the online experiment

The [registered protocol](experiments/learning_identifiability/online_rl/PROTOCOL.md) gives the task, prompt design, readouts, model access and scoring rules. The portable runner executes the original trainer, observer and scorer sequentially on one CUDA device. Its input model is the pinned [ByteDance/Ouro-1.4B snapshot](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1). Use a Linux CUDA environment with sufficient memory. The original run used FP32 on A100 80 GB GPUs, PyTorch 2.14.0+cu130, Transformers 4.55.0, NumPy 2.3.5 and SciPy 1.15.3. For a new installation, start from a working CUDA-enabled PyTorch environment. Provide at least 35 GB of free run storage in addition to the model. The runner uses a new working directory for each run.

```bash
python -m pip install 'transformers==4.55.0' 'huggingface-hub==0.36.2' 'numpy==2.3.5' 'scipy==1.15.3' safetensors
hf download ByteDance/Ouro-1.4B --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 --local-dir review-assets/ouro
python tools/run_online.py --plan
CUDA_VISIBLE_DEVICES=0 python tools/run_online.py --model review-assets/ouro --work review-assets/replay --replay
```

The replay uses the disclosed historical weighting function and momentum. It recomputes support, recovery and evaluation from the pretrained snapshot. For a new blind experiment, omit `--replay` and choose a new `--work` directory. The trainer then samples a new nonlinear function and momentum, and seals them before generating observations. The runner checks the model weight digest and original source hashes, moves scratch storage into the new run, and records the source hashes for that run. Re-freezing and rescoring a new draw produces its own coefficients and metrics.

| Phase | Inputs and operation | Files beneath the run’s `online_rl/data/` |
| --- | --- | --- |
| Prepare and measure | Build untouched, task-only and structured receivers. Generate 24 one-step and eight two-step episodes per receiver. Record actions and 24 signed diagnostic changes per endpoint. | `commit.json`, `private/key.json`, `public/<arm>.json` |
| Identify and freeze | Calibrate with unit score-gradient perturbations. Fit ten cubic coefficients for effective answer weighting from 576 one-step readouts. Use the second-step endpoints to estimate momentum. | `frozen/<arm>.json`, `laws_frozen.json` |
| Predict | Each model starts at its designated checkpoint, samples from its own policy and recomputes its gradients for sixteen updates. Each recovered prediction and its controls are committed before the corresponding true trajectory is scored. | `predictions/<arm>/<task>_<method>.json`, `*_receipt.json` |
| Score | Compare test log odds, every active parameter block and newly sampled answers. The original machine’s event order is recorded in a timestamp receipt. | `scores/<arm>/<task>.json`, archived `checks/timeline.json` |

Task filenames use indices 0 (Product), 1 (Difference) and 2 (Complement). Each score record has a tensor-name list, tensor sizes, per-step `blocks`, two true trajectories and the 441-point credit grid. Each `displacement` or `increment` row is the triple **true squared norm, predicted squared norm, squared norm of their difference**. `recovered` uses matched stream A. `independent_matched` compares both trainers on stream B. `independent` and `true_independent` compare different streams. The original data, code and SHA commitments are an interface-level blind experiment with disclosed truth for review.

## Find the evidence behind each figure

| Figure | Scientific test | Implementation and recorded evidence |
| --- | --- | --- |
| 1 | The same update on different prepared receivers | [R1 training and scoring](experiments/dynamic_causal_r1_r4/scripts/exp_r1_r2_ouro_zenith.py), [full 3 × 3 transfer matrix](experiments/dynamic_causal_r1_r4/results/r1_r2_ouro.json), [seed, compute and capability controls](experiments/revision_audit_20261206/results/) |
| 2 | Separate interactions in the update from nonlinear readout | [Four-corner controls](experiments/dynamic_causal_r1_r4/results/r1_r2_ouro.json), [inverse interaction ratios](experiments/inverse_taylor_p1_p3/results/p1_p2_ouro.json), [sealed function and grader](experiments/nature_final_n4_n6/scripts/sealed_third_party_trainer.py), [blind grades](experiments/nature_final_n4_n6/results/n5_ouro_blind_3p.json), [Qwen symbolic fit](experiments/stage2_and_contrast/results/stage2_gpu1_qwen_discovery.json) |
| 3 | Cross-depth readout of a shared update | [Per-scenario paths and credit vectors](experiments/byproduct_rl_fitting/results/track_b_ouro_joint_id.json), [equal-budget and timing controls](experiments/inverse_taylor_p1_p3/results/p1_p2_ouro.json), [Huginn matched backpropagation spans](supporting/huginn_evidence/) |
| 4 | Freeze the recovered rule and execute it on new tasks | [Online scripts and measurements](experiments/learning_identifiability/online_rl/), [figure source data](paper/online_rl_source_data.csv), [credit surface](paper/credit_function_grid.csv), [fixed-answer non-polynomial control](experiments/revision_audit_20261206/results/rev9_out_of_family_rollout.json) |
| 5 | Early-update persistence and drift removal | [Ouro 1,024-step continuation](experiments/nature_n1_n3_spectrometer/results/n3_ouro_1024_blind.json), [small-model SVD and projection](experiments/nature_final_n4_n6/scripts/exp_n6_rank_boundary_gpu0.py), [six-seed summaries](experiments/nature_final_n4_n6/results/n6_rank_boundary.json) |

In Fig. 5c, 16 probes × four read depths give **64 components**. Three domains × four calibration runs × two snapshots supply **24 columns** of drift. The thin SVD therefore offers at most 24 drift directions. The stored results at nominal ranks 24 and 32 coincide. The shaded confidence interval is the Student-t half-width across six seeds. The separate Ouro online RL calibration uses six probes × four depths.

## Supplementary experiments and source provenance

[Supplementary records](https://github.com/BaSO6/learning-spectroscopy/releases/tag/supplementary-records-v1) are distributed by topic. Implementations are browsable in [supporting/](supporting/). The [review release](https://github.com/BaSO6/learning-spectroscopy/releases/tag/v1.0.0-review) also includes the original standalone figure exports and check reports as `supporting-figures.zip`. Extract it from the root of the tagged checkout to follow the historical report links. The member [inventory](checksums/supplementary-files.tsv) gives the extraction path, size and digest of each file. This keeps the main checkout small enough to review. For example, to reconstruct the backward-path study directories alongside their original scripts:

```bash
gh release download supplementary-records-v1 --pattern backward-path.zip --dir review-assets/supplement
python -m zipfile -e review-assets/supplement/backward-path.zip .
```

| ZIP | Contents |
| --- | --- |
| `backward-path` | Huginn matched and independent-bank readouts, Qwen adapters and controls, and path-attribution data |
| `credit-expression` | Native reports, reference/transfer studies, preparation controls and credit-sequence confirmation |
| `reward-and-teacher` | Reward-observability probes, teacher-only conditions, held-out tests and negative controls |
| `history` | Six semantic-history studies, retention, replay and prospective-memory controls |
| `probability-and-design` | Probability transport, open-system identification, probe banks, mechanism decomposition and observable-channel checks |
| `readout-controls` | Cache, attention, binding, position and independent confirmation studies |
| `measurement-budget` | Active, random and constrained-budget probe policies and held-out comparisons |

The [source map](source-map.tsv) identifies the Huawei Cloud, Zenith and working-copy files used for the primary experiment collections. It records the source hash, archive path and archive hash. Matching content from different machines shares a path. Distinct versions are preserved under [variants/](variants/). Historical reports use repository-relative links where possible. Their training scripts preserve original model and output paths. To rerun a historical study, work in a scratch copy, point its model location to the named checkpoint and its output directory to a fresh results folder. The [Ouro identifiability controls](experiments/learning_identifiability/REPORT.md) and [length/transfer study](experiments/learning_identifiability/length_study/REPORT.md) retain the results for all three preparations and both transfer directions. The frozen source, controls that failed, and metrics from distinct protocols remain traceable to their records.

The [paper directory](paper/) contains the TeX sources, bibliography, original vector artwork, compiled PDFs and figure data. From that directory, `tectonic main.tex` and `tectonic appendix.tex` compile the two documents. Use `python tools/figure5_legend.py` from the repository root to reproduce the vector legend correction (PyMuPDF and Matplotlib). The base-model weights can be obtained from the corresponding model releases. The authors grant reviewer access to this private archive.

[Verification record](docs/reviewer-verification.md) documents the clean checkout, per-array and per-tensor comparisons, sampling controls and PDF builds.
