# Left atrium segmentation from 3D cardiac MRI (EXSU 500, Group 1)

Course project for EXSU 500 (Fundamentals of Artificial Intelligence in Medicine), McGill University, Fall 2026.

> **Course prototype for research and educational purposes only. Not a medical device, not for clinical use.**

## Problem

Binary 3D segmentation of the left atrium (LA) from cardiac MRI, and measurement of the LA volume.
LA size is a risk factor for atrial fibrillation (AF) and for AF recurrence after catheter ablation, but manual
segmentation is slow and varies between annotators. We compare three model families against the manual segmentation:

1. **Otsu baseline**: multi-Otsu intensity threshold around the usual LA position, morphological opening, connected component closest to the mean LA centroid.
2. **Random forest**: voxel classifier on 9 handcrafted features (smoothed intensities, gradient magnitudes, position).
3. **3D U-Net** (MONAI): trained on 96³ patches, sliding-window inference.

Task type: binary 3D image segmentation. Metrics: Dice, 95th percentile Hausdorff distance (HD95), sensitivity,
precision, LA volume error, AUROC/AUPRC of the voxel probabilities, and calibration (reliability curve, Brier score).

## Data

[Medical Segmentation Decathlon](http://medicaldecathlon.com/), Task02 Heart (King's College London), licence
[CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). 20 labelled mono-modal MRI volumes
(320 × 320 × 90–130 voxels, 1.25 × 1.25 × 1.37 mm). Two volumes (la_005 and la_026) are the same image with two
different annotations, so the dataset contains 19 patients; this pair is kept in the same split and used to estimate the
inter-annotation variability (9.3 mL).

The dataset is **not** included in this repository. `notebooks/00_download_data.ipynb` downloads it (≈ 435 MB) into
`data/Task02_Heart/` and checks its MD5 checksum.

Splits (`splits/splits.json`, fixed before any modelling, seed 42, grouped by patient): 5 test volumes
(la_004, la_016, la_019, la_020, la_030), touched once in notebook 08; 15 development volumes in 5 cross-validation folds.

Please cite the dataset as: M. Antonelli et al., "The Medical Segmentation Decathlon," *Nature Communications*,
vol. 13, 4128, 2022.

## Results

Held-out test set (5 patients), mean over 3 training seeds, 95% bootstrap confidence interval over patients
(`results/test_summary.csv`).

| Model | Dice | HD95 (mm) | Absolute volume error (mL) | AUPRC |
|---|---|---|---|---|
| Otsu baseline | 0.51 [0.46, 0.56] | 42.3 [36.6, 46.8] | 90.4 [42.8, 141.3] | – |
| Random forest | 0.50 [0.33, 0.69] | 25.1 [16.3, 37.1] | 44.5 [25.7, 65.5] | 0.60 [0.41, 0.79] |
| **3D U-Net** | **0.91 [0.89, 0.93]** | **4.1 [3.2, 5.2]** | **9.5 [3.6, 15.5]** | **0.97 [0.95, 0.98]** |

The U-Net is better than both other models on Dice and volume error (paired differences in
`results/test_differences.csv`). Its mean volume error is close to the inter-annotation difference (9.3 mL).
Figures: `results/fig_bland_altman.png`, `results/fig_calibration.png`, `results/fig_error_maps.png`.

## Repository

```
notebooks/   analysis, to be run in order (see below)
src/         shared functions: data loading, models, metrics (utils.py), U-Net training and inference (unet.py)
splits/      train / validation / test split
results/     cross-validation and test results (csv), figures, chosen hyperparameters
models/      final seed-0 models used by the interface (other weights are produced by notebook 07)
app/         Streamlit interface
```

## How to reproduce

Python 3.13. The U-Net was trained on an NVIDIA RTX 4060 Laptop GPU (8 GB).

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   #PyTorch with CUDA
pip install -r requirements.txt
```

Run the notebooks of `notebooks/` in order:

| Notebook | Content | Approx. time (RTX 4060) |
|---|---|---|
| `00_download_data` | download and extract the dataset | minutes |
| `01_dataset_stats` | volumes, LA sizes, duplicated case | minutes |
| `02_splits` | test set and cross-validation folds | minutes |
| `03_pilot_unet` | short U-Net run to check memory and speed | minutes |
| `04_baseline_otsu` | Otsu baseline, hyperparameters chosen by cross-validation | minutes |
| `05_random_forest` | random forest, tree depth and threshold chosen by cross-validation | minutes |
| `06_unet_cv` | U-Net cross-validation (5 folds) | ~5 h |
| `07_final_training` | final models on the 15 development volumes, 3 seeds | ~3 h |
| `08_test_evaluation` | **single** evaluation on the test set, confidence intervals, calibration | minutes |

`Figures_Final_.ipynb` contains alternative versions of the manuscript figures (written for Google Colab).

## Interface

```bash
streamlit run app/app.py
```

The interface segments an example scan or an uploaded NIfTI file with any of the three models and shows the LA volume,
a plausible volume range derived from the probability map, the probability map itself, the calibration curve and the
test-set performance of the model. Public URL: (https://projectexsu500-qbfzzyzc5u3klypdnlwmve.streamlit.app/)

## Model card

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Licence

Code: MIT (see `LICENSE`). The dataset is distributed by its authors under CC-BY-SA 4.0 and is not included here.

## Contributions (CRediT)

- *Yassine Ben Ammar* (modelling lead): Methodology, Software, Formal analysis, Validation, review & editing.
- *Beline Marty*  (interface lead): Software, Visualization, Writing
- *Sarah Adrien* (data lead): Data curation, Investigation, Software, Writing
- *Kerman Sekhon* (writing lead): Writing, review & editing, Project administration.

All members contributed to all the parts of the project. 

## Use of generative AI

**Coding assistance.** Claude (Anthropic) was used for coding assistance: writing and debugging parts of the
notebooks, the shared functions in `src/` and the interface. All code was run, checked and understood by the team;
all modelling choices, results and their interpretation are the team's responsibility. **Writing assistance.** Claude (Anthropic) was used for outlining, draft review, language editing and reference checking. All writing was reviewed by the team and is the team's responsibility.
