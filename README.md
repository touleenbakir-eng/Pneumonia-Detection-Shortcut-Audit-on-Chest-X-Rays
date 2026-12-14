# Pneumonia Detection Shortcut Audit on Chest X-Rays

Team: Eman, Touleen, Abdelrahman, Khaled. Advanced Topics in Computer Vision, Option A (Explainable AI).

We train a CNN to classify pediatric chest X-rays (Kermany et al., 2018) as Normal or Pneumonia, then use **Grad-CAM** to check
whether it looks at the lungs or at shortcuts such as image borders, L/R markers and zero padding.
After that we remove those cues (border crop V1, lung masking V2) and measure how attention and performance change.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/Milestone1_datapreperation.ipynb` | Milestone 1: data exploration, cleaning and the patient-grouped split |
| `notebooks/Milestone2_Pneumonia_GradCAM.ipynb` | Milestone 2: **all the code** (data, model, training pipeline, metrics, Grad-CAM audit, results tables), saved with the outputs of the reported run |
| `data/splits.csv` | Patient-grouped 70/15/15 split (train 4,047 · val 873 · test 904, no patient overlap) |
| `runs/V0_resnet18_s42/` | V0 (full image): training logs, metrics, predictions, Grad-CAM metrics and plots |
| `runs/V1_resnet18_s42/` | V1 (10% border crop): the same files |
| `runs/summary.md` | Results tables used in the interim report |
| `reports/` | Project reports |

Model checkpoints (`best.pt`, ~45 MB each) are not stored in the repository.

## Milestone 2 results (test set, 904 images, threshold = Youden J on validation)

| Variant | Best epoch | Test AUC | Test F1 | Sensitivity | Specificity | ECE |
|---|---|---|---|---|---|---|
| V0 full image | 10 | 0.995 | 0.987 | 0.985 | 0.970 | 0.016 |
| V1 border crop | 19 | 0.996 | 0.986 | 0.985 | 0.966 | 0.019 |

| Grad-CAM (test) | Border ratio (uniform 0.354) | Padding ratio | CAM peak in border | Sanity ρ |
|---|---|---|---|---|
| V0 full image | 0.249 | 0.254 | 16.5% | 0.03 |
| V1 border crop | 0.226 | 0.230 | 0.3% | −0.02 |

The main finding: pneumonia X-rays in this dataset are more often wider than tall, so they get more zero padding when
resized to a square (34% of the input vs. 18% for normal images). The amount of padding alone predicts pneumonia with
AUC 0.87, and the model's Grad-CAM attention on padding follows the same pattern (32% for pneumonia vs. 6% for normal).
Border cropping (V1) keeps the aspect ratio, so it does not remove this cue. Milestone 3 tests it with lung masking
and a variant without padding.

## How to run

1. Open `notebooks/Milestone2_Pneumonia_GradCAM.ipynb` in Google Colab and choose a T4 GPU (`Runtime → Change runtime type`).
2. Optional, to reuse the exact split: copy `data/splits.csv` to `MyDrive/cxr_shortcut_audit/splits.csv`.
   Otherwise the notebook rebuilds it with the same code and seed.
3. `Runtime → Run all`. The dataset downloads automatically from Kaggle. The whole run takes about 25 minutes on a T4.

## Files in each run folder

| File | Content |
|---|---|
| `config.json` | every hyperparameter, class weights, device, image counts |
| `train.log`, `log.csv` | per epoch: train loss/acc, val loss/acc/AUC/F1/sensitivity/specificity, learning rate, time |
| `metrics.json` | val and test metrics at threshold 0.5 and at the Youden threshold, plus the 110 official Kaggle test images |
| `predictions_{val,test}.csv` | per-image probability and prediction |
| `gradcam_metrics_test.csv`, `attention.json` | per-image and summary attention metrics, sanity-check ρ |
| `curves.png`, `test_roc_cm.png` | training curves; test ROC curve and confusion matrix |
| `gradcam_correct.png`, `gradcam_wrong.png`, `gradcam_top_border.png`, `attention_hist.png` | Grad-CAM figures |

Research use only. The model is not validated for clinical diagnosis.
