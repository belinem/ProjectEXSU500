# Model card: 3D U-Net for left atrium segmentation

> Course prototype for research and educational purposes only. Not a medical device, not for clinical use.

## Model

- 3D U-Net (MONAI `UNet`, 5 levels with 16 to 256 filters, residual units), 1 input channel (MRI), 2 output classes
  (background, left atrium). Code: `src/unet.py`.
- Training: 5000 iterations, batches of 4 random 96³ patches (half centred on the LA), Dice + cross-entropy loss,
  AdamW (learning rate 1e-3 with polynomial decay to 0), mixed precision, data augmentation (rotation, zoom, flip,
  intensity). Number of iterations chosen by 5-fold cross-validation on the development set.
- Inference: z-score intensity normalisation, sliding window over the whole volume, probability ≥ 0.5, largest
  connected component.
- Weights: `models/unet_seed0.pt` (seed 0, ≈ 19 MB). Seeds 1 and 2 are produced by `notebooks/07_final_training.ipynb`.

## Intended use

Education and research: showing how a deep learning model can outline the left atrium in a 3D cardiac MRI and
measure its volume, and how its errors and its confidence can be inspected. It is **not** intended to support any
clinical decision.

## Training data

15 development volumes (14 patients) of the Medical Segmentation Decathlon Task02 Heart: mono-modal 3D MRI,
single centre (King's College London), voxel size 1.25 × 1.25 × 1.37 mm, manual LA segmentation (CC-BY-SA 4.0).

## Evaluation data

5 held-out patients of the same dataset (la_004, la_016, la_019, la_020, la_030), used once after all choices were
fixed. Cross-validation on the 15 development volumes gave a Dice of 0.905.

## Metrics (test set, mean over 3 seeds, 95% bootstrap CI over patients)

| Metric | Value |
|---|---|
| Dice | 0.91 [0.89, 0.93] |
| HD95 | 4.1 mm [3.2, 5.2] |
| Sensitivity | 0.87 [0.83, 0.92] |
| Precision | 0.96 [0.94, 0.98] |
| Absolute LA volume error | 9.5 mL [3.6, 15.5] |
| Voxel AUROC / AUPRC | 0.994 / 0.966 |
| Brier score (voxels in the LA region) | 0.006 |

For comparison, two manual annotations of the same image differ by 9.3 mL.

## Known limitations

- Very small test set (5 patients): the confidence intervals are wide and rare failure modes may not have been seen.
- The model tends to **underestimate** the LA volume (sensitivity lower than precision; up to −21 mL on one test
  patient). The pulmonary veins and the left atrial appendage are the main source of disagreement.
- Single centre, single MRI sequence and a single voxel size. Images are not resampled: images with a different voxel
  size or orientation are likely to give wrong results.
- Weakest cross-validation case: la_009 (Dice 0.76).

## Populations and data on which it should not be used

- Any clinical use, including treatment planning for atrial fibrillation.
- Other modalities (CT, echocardiography) or other MRI sequences than the one of the training data.
- Images from other scanners or centres, until the model has been evaluated on them.
- Children, patients with congenital heart disease, or hearts after surgery or device implantation, which are not
  represented in the training data as far as we know.
