# Mini Molecular JEPA Lab — ESOL proof of concept

## Latest result — E1 pretrained checkpoint comparison (26 Dec 2026)

We extended the original teaching experiment by evaluating released frozen molecular representations on the **same 113 held-out molecules**, with all training labels.

| Model | Test RMSE (log mol/L) ↓ |
|---|---:|
| Original small JEPA-style model (E0, five-seed mean) | 2.355 |
| Pretrained graph-only Mol-JEPA + ridge | 1.276 |
| Pretrained SMILES MoLFormer + ridge | 1.154 |
| Fingerprint + descriptor random forest (seed 13) | **1.021** |

The pretrained Mol-JEPA configuration has approximately **46% lower RMSE** than the original teaching model, but the random forest still wins. Both pretrained encoders processed all 1,117 molecules without failed or truncated inputs. This compares complete configurations, not an isolated architecture or training-method effect. Pretraining dataset overlap remains unresolved, and these are solubility proxy results, not drug discovery validation.

**[Read the E1 experimental protocol, metrics, checkpoint provenance and limitations →](E1-PRETRAINED-COMPARISON.md)**

The public E1 update contains aggregate results and methodology; the runnable code below reproduces the original E0 pilot, not the E1 checkpoint comparison.

## Original E0 pilot results
On one scaffold-disjoint ESOL split (893 training, 111 calibration, 113 test; 1,117 unique molecules), five seeds produced the following test RMSE in log mol/L (mean ± seed SD, lower is better):

| Model | 25% labels | 100% labels |
|---|---:|---:|
| Small JEPA-style masked fingerprint model | 2.354 ± 0.052 | 2.355 ± 0.052 |
| Random frozen encoder | 2.212 ± 0.071 | 2.129 ± 0.124 |
| Supervised same encoder | 2.373 ± 0.098 | 1.639 ± 0.067 |
| Fingerprint + descriptor random forest | 1.132 ± 0.049 | 1.026 ± 0.012 |
| Descriptor ridge | 1.523 ± 0.036 | 1.547 ± 0.000 |

The JEPA-style teaching model lost to the untrained representation and random forest. Mean effective rank was 2.79/24; nominal 90% intervals covered only 78.8% of test structures at 25% labels (width 6.08 log units). This is a negative educational result, not a general verdict on JEPA. See [research brief](RESEARCH-BRIEF.md) for limitations and [data provenance](THIRD_PARTY_DATA.md).

## Research question
Does learning to predict hidden molecular fingerprint representations using unlabeled training structures improve held-out molecular aqueous-solubility prediction, especially with few labels, relative to conventional ML and non-pretrained neural controls? Can simple uncertainty estimates identify unreliable predictions under a chemical scaffold split?

This is a small educational study, **not** a new drug discovery model, validation of drug efficacy, medical advice, or reproduction of the industrial Mol-JEPA or published M-JEPA architectures.

### Why aqueous solubility?
Measured aqueous solubility (log mol/L) is a general chemical property relevant to drug developability. Predicting it is a controlled regression problem. It is not equivalent to predicting efficacy, safety, clinical response, or discovery-cycle ROI.

### Data and provenance
- Delaney, "ESOL: Estimating Aqueous Solubility Directly from Molecular Structure," J. Chem. Inf. Comput. Sci. (2004): https://doi.org/10.1021/ci034243x
- MoleculeNet: https://arxiv.org/abs/1703.00564
- DeepChem source dataset: https://raw.githubusercontent.com/deepchem/deepchem/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv
- Downloaded bytes checked against SHA-256: 8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189. Script rejects a changed file. The source is commit-pinned; preserve the hash, and stop if it changes.
- Only measured log-solubility is used as the target. The ESOL-formula prediction included in the CSV is not used as a feature or baseline because its fitting history could invalidate the holdout.
- Source dataset is publicly accessible; a separate data redistribution license has not been independently verified. This package includes a downloader rather than copying the data. Verify terms before redistributing data or externally publishing individual molecules/predictions.

### Protocol
1. RDKit canonicalizes structures; duplicate structures are averaged to prevent duplicate leakage. Bemis–Murcko scaffold groups are assigned deterministically to train (target 80%), calibration (10%), test (10%). Empty scaffolds are grouped together; resulting group proportions are uneven by design.
2. RDKit radius-2 Morgan count fingerprints are compressed to 512 bins. A randomly initialized two-layer context encoder maps them to 24-dimensional latents. Randomly selected fingerprint dimensions are hidden from the context; a stop-gradient EMA teacher receives the complementary fingerprint features. The predictor learns the teacher's latent, not raw bits. A variance-hinge regularizer discourages collapse. This is a **JEPA-style teaching implementation**, not graph-level chemically coherent subgraph masking or a multi-modal model. Fingerprint collisions, missing graph structure, small sample, and domain shift limit interpretation.
3. Only training molecules, without labels, participate in self-supervised pretraining. A frozen representation with a fixed ridge probe is compared with the same untrained encoder with a ridge probe, a fully supervised same-size encoder, a random forest with fingerprint and descriptors, and a ridge descriptor regression. Label fractions are 25% and 100% of the training set, with fixed seed-matched subsets. All hyperparameters were chosen before evaluating held-out outcomes. Both supervised and JEPA use the same encoder width; they are not compute-matched. The descriptor-based baselines have additional chemistry features intentionally, so methods are not input-information matched.
4. Five seeds (13,29,47,71,89) measure optimization/subsample variability on one fixed scaffold split, not independent test folds. The test set is not used for training, normalization, model selection or tuning. RMSE is the main metric, MAE is secondary. Per-seed scores and raw outputs are retained locally.
5. For exploration, an ensemble across seeds is calibrated using absolute residuals on the held-out calibration partition to form nominal 90% split-conformal intervals. Chemical scaffold distribution shift violates a simple exchangeability assumption; measured coverage is an empirical diagnostic, **not** a validated coverage promise. Ensemble spread is compared against absolute error (rank correlation and RMSE for 80% least variable cases).

### Molecular JEPA research references
- Iyer & Sabar, M-JEPA: https://arxiv.org/abs/2610.25163 and https://doi.org/10.1021/acs.jcim.6c00828. Uses connected-subgraph masking and an EMA teacher; reports ESOL proxy screening under a different protocol and Tox21 evaluation. Their numbers are not comparable to this experiment.
- Rottach et al. Mol-JEPA: https://arxiv.org/abs/2608.22642 and https://github.com/Boehringer-Ingelheim/mol-jepa. Multimodal chemical/biochemical latent prediction. Its training dataset is reported as 313 GB uncompressed; the E1 graph-only checkpoint comparison is documented separately above. Pretraining overlap and redistribution rights remain unresolved.

### Run the original E0 pilot
Python 3.12; CPU only. Dependencies are pinned in requirements.txt; internet required once for setup/dataset. No API keys.
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
python -m unittest -v test_experiment
python experiment.py
python make_brief.py
```
Windows PowerShell: create the venv with py -3.12 -m venv .venv; use .venv\Scripts\python.exe for each Python command, including -m pip install -r requirements.txt. No activation is required. Data hash is validated by experiment.py. The results directory holds split manifest, per-seed results, summary, predictions, and report.json. The archived aggregate results in results/ record the original run. New runs overwrite local results; copy them elsewhere first to preserve both. No API keys or GPU are needed.

### What counts as a meaningful outcome
A completed run with all baseline scores, reproducible code and assumptions is useful even if the JEPA-style method loses. No claim of superiority, novelty, medical utility, or readiness without independently replicated improvements on additional chemically diverse datasets and validation with domain experts.

## License
Original code and documentation in this repository are provided under the [MIT License](LICENSE). The external ESOL dataset, third-party software and models are not licensed by this repository; see [data provenance](THIRD_PARTY_DATA.md) before use or redistribution.
