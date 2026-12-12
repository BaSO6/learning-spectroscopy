# Verification of the reviewer archive

On 12 December 2026 we cloned tagged commit `302a2b12becd4b1309fbc672b9912d08b212c9d6` from the private GitHub repository into an empty directory. We installed the analysis requirements into a new virtual environment. The original online scorer verified the source, truth, law and prediction commitments. It regenerated the tracked result tables and JSON with a clean Git working tree.

We downloaded all nine endpoint archives from the release and checked their archive SHA-256 digests. We then decompressed each truth/recovered pair, checked the two FP32 array digests against their separate trajectory records, and recomputed float64 sums of squares on all twelve active parameter tensors. All 108 task–tensor comparisons agreed with the scoring records at the specified tolerance. The following output is from the fresh checkout.

```text
Preparation stream   Product  Difference Complement   Average    Pooled  Complement energy share
untouched  A   35.2909%  22.2003%  30.5545%  29.3486%  31.6454%  48.0142%
untouched  B   28.9672%  21.8999%  22.9087%  24.5920%  24.6973%  52.6220%
task_only  A    6.4191%   7.8804%  30.9060%  15.0685%  29.6682%  91.7207%
task_only  B    8.9738%   6.4718%  20.2485%  11.8980%  16.1164%  55.9811%
structured A    3.7842%   2.9584%  15.4536%   7.3987%  14.5028%  87.4384%
structured B    4.4902%   3.0041%   4.2704%   3.9215%   4.1993%  64.3783%
Fig 1: source-mean receiver error 0.2504 to 0.1904.
Fig 2: interaction-ratio error 43.8% to 10.9%.
Fig 3: 27 cases; credit cosine 0.9792 final, 0.9958 joint.
Fixed-answer small model: step-32 output R2 0.9990, t95 half-width 0.0011.
Fig 5c: saved k=24 and k=32 summaries coincide in both preparations.
```

The 16-step structured prediction on held-out log odds had R² 0.992219 on matched stream A and 0.99773 on matched stream B. For a different-stream comparison, recovered B against sealed A had R² 0.40458, and sealed B against sealed A had R² 0.38410. Each preparation used one starting checkpoint.

All seven supporting ZIP digests matched the release metadata. As an extraction check, we fetched the measurement-budget collection through GitHub and verified every one of its 308 files against the per-member manifest. The separate length-study verifier also confirmed all 972 sensitivity cells, disjoint question sets and the equal-length controls.

The published manuscript PDF was compiled on Overleaf. The supplied supplementary PDF has 120 pages, with S14–S17 on pages 56–57. A clean Tectonic build produced both documents with resolved cross-references. Under that engine the supplementary tables appear on pages 57–58. The GPU replay and fresh-run command sequences were checked using the source-verified plan mode. This release check used the archived training runs for numerical verification.
