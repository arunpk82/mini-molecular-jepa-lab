# E1 — Pretrained molecular representations vs. a conventional baseline

**Completed 26 December 2026 · CPU-only controlled exploratory comparison**

## Question and outcome
Can a released molecular JEPA representation improve on our small, independently trained E0 teaching model for aqueous-solubility prediction? How does it compare with a pretrained molecular language encoder and a conventional chemistry-aware baseline?

| Model | Test RMSE (log mol/L) ↓ | MAE (log mol/L) ↓ | Empirical coverage of nominal 90% intervals | Interval width (log mol/L) ↓ |
|---|---:|---:|---:|---:|
| E1: frozen Mol-JEPA graph encoder + ridge | 1.2763 | 1.0402 | 109/113 (96.5%) | 5.1081 |
| E1: frozen MoLFormer SMILES encoder + ridge | 1.1537 | 0.8856 | 95/113 (84.1%) | 3.5961 |
| E1: fingerprint + descriptor random forest (seed 13) | **1.0212** | **0.7755** | 94/113 (83.2%) | **3.0599** |

For historical context, the E0 small JEPA-style fingerprint model achieved 2.355 ± 0.052 RMSE (five-seed mean ± seed SD, full-label condition). E1's frozen pretrained Mol-JEPA result is approximately 46% lower in RMSE; it is **not** an isolated causal improvement attributable to JEPA pretraining or a retraining of the E0 network. The random forest remains the strongest of these tested configurations. Wider intervals can yield higher empirical coverage, so coverage alone does not establish superior uncertainty estimates.

## Experimental protocol
- Same pinned ESOL/Delaney dataset as E0: 1,128 source rows, 1,117 canonical unique molecules; 893 train, 111 validation, 113 test. Exact E0 molecule assignments recovered; scaffold-disjoint partitions.
- All 893 training labels used. The existing validation partition is divided into 56 readout-tuning and 55 interval-calibration molecules. No test labels used for fitting the E1 readouts or selecting their hyperparameters.
- Graph-only Mol-JEPA and SMILES MoLFormer each produce frozen representations. Fit train-only feature scaling and a ridge readout. Identical candidate regularization strengths: 0.1, 1, 10, 100; validation selects 100 for both.
- Random forest uses E0's chemical fingerprints and descriptors, full-label seed-13 configuration, including the original seeded training-row ordering. Its score agrees with E0's archived seed-13 result.
- Construct residual-based prediction intervals using the reserved calibration examples; assess coverage and width on the held-out test set.
- Both encoders successfully processed all 1,117 structures, with 0 failed and 0 truncated inputs. The evaluation rechecked the 113 aligned test rows per model and recomputed the metrics from finite predictions and targets.
- Completed on CPU in separate model environments; no paid inference API, no new foundation-model training. This is not a measured laptop performance result.

## Provenance and reproducibility
Data source: [commit-pinned DeepChem ESOL CSV](https://github.com/deepchem/deepchem/blob/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv), SHA-256 `8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189`.

- Mol-JEPA: [released Flogrammer/Mol-JEPA checkpoint](https://huggingface.co/Flogrammer/Mol-JEPA/tree/0b039cde931edba5d1fd46d48f3764f5738a85b7), graph-only inference. Safetensors SHA-256 `a443592193075334b55483501f1e04cdf4ef9c461db103f687ba4335b036cf14`. [Upstream implementation](https://github.com/Boehringer-Ingelheim/mol-jepa).
- MoLFormer: [IBM Research MoLFormer-XL-both-10pct](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/tree/7b12d946c181a37f6012b9dc3b002275de070314), frozen pooled SMILES representations. Compatibility v4 file hash `0795977fe7192c4acdaf052f0e8464af57bc4bb59211271c5e61aaba2637b9c6`.

E0 code and results remain unchanged. This E1 update publishes the protocol and verified aggregate results; the separate E1 execution bundle is not included in this repository release. The links above identify upstream resources, not a redistribution or sublicense of third-party assets. No molecular structures, individual predictions, embedding arrays, model weights or third-party code are distributed in this update. See [third-party data terms](THIRD_PARTY_DATA.md).

## Interpretation and limitations
This is a single small historical split. E0 was previously evaluated on these test molecules; E1 is therefore an exploratory comparison, not a new blinded confirmatory test. Pretraining structure or property-label exposure of either released checkpoint is unresolved (including potential overlap through aqueous-solubility collections). A downstream scaffold split does not rule out pretraining contamination. Methods do not use identical chemical information or compute. E1 reports single configuration results, not a five-seed mean or statistically established superiority; the E0 historical mean should not be conflated with E1's RF seed-13 result. The interval calibration is descriptive under scaffold shift, not guaranteed 90% coverage. Solubility is only a drug-developability-relevant proxy; no conclusions about efficacy, toxicity, clinical performance, or drug discovery speed follow.

## Next experiment
Predefine matched ridge and nonlinear readouts, sample training labels at several fixed fractions, select configurations using validation only, and evaluate once on a fresh provenance-reviewed holdout with chemical-family separation. The domain question is whether pretrained representations add meaningful value when laboratory labels are scarce and chemistry is unfamiliar, relative to strong descriptor and fingerprint baselines.

[Original E0 study](RESEARCH-BRIEF.md)
