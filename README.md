# CSI-MSRNet — complete reference implementation

Paper title: **Self Supervised Multi Scale Learning for WiFi CSI Contactless Human Activity Recognition with Potential Applications in Health Monitoring**

This repository is a clean-room reference implementation reconstructed from the revised manuscript. It is intended to make the method and the reviewer-requested experiments executable and auditable. It is **not claimed to be the authors' historical/original source code**. Numerical results must be regenerated from the actual datasets and hardware before journal resubmission.

## 1. Implemented manuscript components

- CSI amplitude loading for **UT-HAR** and **NTU-Fi HAR**.
- Training-partition-only normalization (prevents test-statistic leakage).
- Five CSI-aware transformations:
  - temporal scaling: alpha in [0.85, 1.15]
  - multiplicative amplitude perturbation: beta ~ N(1, 0.05^2)
  - additive standardized-domain noise: std 0.01
  - temporal mask: 5%-15% of the sequence
  - subcarrier dropout: 5%-20%
  - one-link antenna masking when multiple antenna links exist
- Two independently generated contrastive views.
- Temporal/subcarrier multi-scale encoder:
  - 1x1 input projection to 64 channels
  - temporal depthwise-separable kernels 1x3, 1x5, 1x7
  - subcarrier depthwise-separable kernels 3x1, 5x1, 7x1
  - concatenation (384 channels) and 1x1 fusion to 64 channels
  - 1x1 residual projection
  - 8-group EMA refinement
- Projection head: 64 -> 256 -> 128.
- NT-Xent contrastive loss, temperature tau=0.20.
- Representation consistency loss: mean(1 - cosine(h1,h2)), lambda=0.10.
- Full-label fine tuning and low-label 1/5/10/25/50/100% evaluation.
- Five independent seeds: 42, 43, 44, 45, 46.
- Class-stratified re-sampling of low-label subsets for every seed.
- Accuracy, macro precision, macro recall and macro F1.
- Paired seed-level t-tests for the main low-label comparisons.
- Component ablation, augmentation ablation, consistency-loss ablation, lambda/tau sensitivity.
- Controlled synthetic amplitude-noise and subcarrier-loss evaluation.
- Params, FLOPs, latency, peak GPU-memory and serialized model-size measurement.
- Confusion matrix and qualitative t-SNE figure generation.

## 2. Dataset layout

The loaders accept the public processed SenseFi organization:

```text
Data/
├── UT_HAR/
│   ├── data/
│   │   ├── X_train.csv
│   │   ├── X_val.csv       # if supplied by SenseFi
│   │   └── X_test.csv
│   └── label/
│       ├── y_train.csv
│       ├── y_val.csv
│       └── y_test.csv
└── NTU-Fi_HAR/
    ├── train_amp/
    │   ├── box/*.mat
    │   ├── circle/*.mat
    │   └── ...
    └── test_amp/
        ├── box/*.mat
        ├── circle/*.mat
        └── ...
```

SenseFi stores the UT-HAR arrays as NumPy binary arrays even though the files use a `.csv` suffix. The NTU-Fi loader reads the `CSIamp` variable from each `.mat` file. It supports the common 342x2000 representation and converts it to 3x114x500 by temporal subsampling, matching the public SenseFi preprocessing convention.

Expected benchmark sample shapes:

- UT-HAR: 1 x 250 x 90, 7 classes, 3977 train and 996 benchmark-test samples after the SenseFi validation/test merge.
- NTU-Fi HAR: 3 x 114 x 500, 6 classes, 936 train and 264 test samples.

## 3. Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python smoke_test.py
```

Edit `data_root` in `configs/ut_har.yaml` and `configs/ntu_fi_har.yaml` if the datasets are not in `./Data`.

## 4. Main five-run experiment

UT-HAR:

```bash
python run_full_experiment.py --config configs/ut_har.yaml
```

NTU-Fi HAR:

```bash
python run_full_experiment.py --config configs/ntu_fi_har.yaml
```

Each seed first performs 200 SSL epochs, then 100 supervised fine-tuning epochs. No early stopping or test-set checkpoint selection is used. Results are saved as per-run CSV plus mean/sample-SD summary CSV.

**Important:** a repeated-run mean such as the manuscript's NTU-Fi result is computed from five ordinary sample-level test accuracies. Do not manually type a paper value into the code; regenerate the five run-specific accuracies and report their arithmetic mean and sample SD.

## 5. Low-label experiment

```bash
python run_low_label.py --config configs/ut_har.yaml
python run_low_label.py --config configs/ntu_fi_har.yaml
```

For each seed and label ratio, a new class-stratified labeled subset is sampled from the fixed training partition. The full unlabeled training partition remains available to SSL pretraining. The fixed benchmark test partition is never used for pretraining, label selection or normalization-statistic estimation.

Outputs:

- `low_label_runs.csv`
- `low_label_summary.csv`
- `low_label_paired_ttests.csv`

## 6. Objective and component ablations

```bash
python run_ablation.py --config configs/ut_har.yaml --mode components
python run_ablation.py --config configs/ut_har.yaml --mode consistency
python run_ablation.py --config configs/ut_har.yaml --mode lambda
python run_ablation.py --config configs/ut_har.yaml --mode temperature
```

The `consistency` experiment directly compares lambda=0 (contrastive only) with the full objective.

## 7. CSI augmentation ablation

```bash
python run_augmentation_ablation.py --config configs/ut_har.yaml
python run_augmentation_ablation.py --config configs/ntu_fi_har.yaml
```

The `+ CSI-aware supervised augmentation` stage in the component ablation uses the same transformations as ordinary supervised data augmentation, without contrastive pair construction. This isolates augmentation from SSL.

## 8. Controlled perturbation robustness

First produce the five fine-tuned full-label checkpoints, then:

```bash
python run_robustness.py --config configs/ut_har.yaml --model csi_msrnet
python run_robustness.py --config configs/ntu_fi_har.yaml --model csi_msrnet
```

Severity levels are exactly those described in the revised experiment plan:

- amplitude noise std: 0.00, 0.02, 0.05, 0.10 in the standardized domain;
- randomly removed subcarriers: 0%, 10%, 20%, 30%; the selected subcarrier is zeroed for the complete temporal sequence of that sample.

These tests measure tolerance to controlled synthetic perturbations, **not** cross-user, cross-room, cross-device or long-term environmental robustness.

## 9. Complexity

```bash
python run_complexity.py --config configs/ut_har.yaml --model csi_msrnet
```

The script reports actual parameters/FLOPs for this implementation and actual latency/memory on the machine where it is executed. Use these measured values in the paper rather than a manually assumed value. RTX 3090 latency should be described as desktop-GPU latency, not embedded-device latency.

## 10. Figures

```bash
python make_figures.py --config configs/ut_har.yaml --seed 42
```

`t-SNE` is deliberately labeled qualitative and should not be used as quantitative evidence of representation superiority.

## 11. SSL comparison baselines

```bash
python run_ssl_baselines.py --config configs/ut_har.yaml
```

`simclr_csi` is a complete protocol-matched SimCLR-style CSI baseline. `dualconfi_ref` and `arc_ref` are **clean-room reference adapters that implement high-level published principles and are not the original authors' source code**. Before the manuscript states that DualConFi or ARC has been "reimplemented according to the published method," compare these adapters line-by-line against the corresponding paper/official implementation and adjust them if necessary. If exact reproduction is not possible, use the resulting literature values only as contextual comparisons and say so in the manuscript.

## 12. One-command execution

```bash
./run_all.sh configs/ut_har.yaml
./run_all.sh configs/ntu_fi_har.yaml
```

This is computationally expensive: five seeds x 200 SSL epochs plus fine tuning, low-label experiments and ablations.

## 13. Submission/Zenodo checklist

Before DOI deposition:

1. Regenerate all results from this repository and save raw per-seed CSV files.
2. Confirm the exact SenseFi split used by each dataset and describe whether it is subject independent. Do not infer subject independence from sample counts alone.
3. Replace all illustrative manuscript numbers with code-generated results.
4. Record Python/PyTorch/CUDA/GPU versions.
5. Save the exact YAML configuration used for each paper table.
6. Add trained model checkpoints only if repository size permits; code and split/config files are more important.
7. Tag the released commit/version and archive that version to Zenodo.

## 14. Implementation note on manuscript consistency

The architecture in the revised manuscript explicitly specifies six 64-channel full-resolution branches followed by a 384-to-64 pointwise fusion. The code implements that description literally. Consequently, **the FLOPs reported by `run_complexity.py` are the authoritative FLOPs for this implementation**. If those measured FLOPs differ from an illustrative manuscript value, revise the manuscript value rather than editing the complexity script to force agreement.
