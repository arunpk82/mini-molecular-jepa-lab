# Can masked molecular representations help with small-label prediction?

**Original E0 mini molecular JEPA study — preliminary, December 2026.**

This is the historical E0 research brief. The follow-up E1 comparison with pretrained Mol-JEPA and MoLFormer is available in [E1-PRETRAINED-COMPARISON.md](E1-PRETRAINED-COMPARISON.md). The findings and limitations below refer to E0 only.

**Problem.** Measuring drug-relevant chemical properties is a laboratory activity; a model that learns transferable structure representations from unlabeled molecules could reduce the number of labels needed. A harder question is whether the model recognizes unfamiliar chemistry where its estimates are unreliable.

**Experiment.** A small CPU-only predictor learns latents from complementary masked molecular fingerprints, rather than reproducing the missing raw features. Its 24-dimensional embedding is compared to simple ML and neural controls on measured aqueous solubility (Delaney ESOL). Canonicalization produced 1117 unique structures from 1128 rows; chemically scaffold-disjoint train/calibration/test counts were 893/111/113. Five seeds; labels drawn from 25% and 100% of training molecules; no test structures in pretraining. Models were trained before evaluation using predefined configuration. No external APIs.

**Results** (RMSE in log mol/L; lower is better):

| Model | 25% labels RMSE (mean ± SD) | 100% labels RMSE (mean ± SD) |
|---|---:|---:|
| JEPA frozen + ridge | 2.354 ± 0.052 | 2.355 ± 0.052 |
| Random frozen + ridge | 2.212 ± 0.071 | 2.129 ± 0.124 |
| Supervised same encoder | 2.373 ± 0.098 | 1.639 ± 0.067 |
| Fingerprint + descriptor RF | 1.132 ± 0.049 | 1.026 ± 0.012 |
| Descriptor ridge | 1.523 ± 0.036 | 1.547 ± 0.000 |

At 25% labels, the JEPA-style model did not improve on the random frozen encoder and its error was higher than the best non-JEPA comparator (Fingerprint + descriptor RF). At 100% labels its error was higher than Fingerprint + descriptor RF. These comparisons are descriptive on one fixed split, not statistically independent replications.

The learned 24-dimensional embedding had mean effective covariance rank 2.79; this is a warning of low representational diversity despite the variance regularizer. The nominal 90% calibration-based ensemble intervals covered 78.8% of the 113 held-out molecules at 25% labels, with width 6.08 log units. That observed result does not establish calibrated confidence under chemical distribution shift.

**Scientific significance.** This is a negative educational baseline for understanding where latent predictive learning is worth investing in, not a new drug discovery algorithm. Prior art already exists: [M-JEPA](https://arxiv.org/abs/2610.25163) uses molecular graph substructure masking; [Mol-JEPA](https://github.com/Boehringer-Ingelheim/mol-jepa) learns multimodal representations. Our teaching model is smaller and not a reproduction or comparison to either.

**Next research question for a domain expert:** For the types of chemical experiments they actually perform, can a graph-based JEPA with better representation diversity reduce labeling needs and improve reliability relative to chemistry-aware baselines when the test scaffolds are unfamiliar? Which prediction thresholds would be meaningful for experimental triage? Future work needs independent datasets, stronger graph representations, validated splits and scientific partners, with model/config selection done before opening a new holdout.

**Limitations.** Single small dataset and scaffold split; fingerprints lose graph geometry; no clinical conclusion, no toxicity or efficacy prediction, no claim of drug-discovery acceleration; no independently verified data redistribution permission; no comparison to pretrained Mol-JEPA; neural baselines and descriptor baselines have different input/compute budgets. Real lab prioritization would require scientific validation.

**Measured compute.** Run wall time 177.3 seconds including training, featurization and aggregate scoring on CPU (imports excluded); mean JEPA pretraining time per seed 11.0 seconds. No GPU, no API cost (cloud CPU runtime not costed).

[Delaney ESOL paper](https://doi.org/10.1021/ci034243x) · [MoleculeNet](https://arxiv.org/abs/1703.00564)
