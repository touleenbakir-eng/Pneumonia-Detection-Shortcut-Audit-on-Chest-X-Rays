# Pneumonia Detection Shortcut Audit on Chest X-Rays
Team: Touleen, Eman, Abdelrahman, Khaled. Advanced Topics in Computer Vision, Option A (Explainable AI).

We train a CNN to classify pediatric chest X-rays (Kermany et al., 2018) as Normal or Pneumonia, then use Grad-CAM to check
whether it looks at the lungs or at shortcuts such as image borders, L/R markers and zero padding. We then remove those cues
(border crop V1, lung masking V2, no padding V3), probe the trained models with changed inputs, and measure how attention
and performance change. A demo shows every prediction together with where the model looked.

## Project phases
| Milestone | What we did | Files |
|---|---|---|
| **1. Proposal & data** | Problem definition (shortcut learning in pneumonia X-ray classifiers), dataset exploration, removal of 32 duplicate images (5,824 left), patient-grouped 70/15/15 split so no patient appears in two sets | `notebooks/Milestone1_datapreperation.ipynb`, `data/splits.csv`, `reports/` (proposal) |
| **2. Model & Grad-CAM audit** | ResNet-18 (ImageNet-pretrained, class-weighted loss, AdamW, early stopping), test metrics, Grad-CAM on layer4 with attention metrics (border, padding, lung ratio, pointing game, sanity check); baseline V0 vs border crop V1 | `notebooks/Milestone2_Pneumonia_GradCAM.ipynb`, `reports/` (interim report) |
| **3. Evaluation, fixes & demo** | Lung masks (TorchXRayVision), lung-masked V2 and no-padding V3, 3 seeds per variant, counterfactual probes, final tables and figures, Gradio demo | `notebooks/Milestone3_Evaluation_Demo.ipynb`, `runs/`, `figures/`, `demo/`, `reports/Final_Technical.Report.pdf` |

## Repository layout
| Path | Content |
|---|---|
| `notebooks/Milestone1_datapreperation.ipynb` | Milestone 1: data exploration, cleaning and the patient-grouped split |
| `notebooks/Milestone2_Pneumonia_GradCAM.ipynb` | Milestone 2: data, model, training pipeline, metrics, Grad-CAM audit (V0, V1) |
| `notebooks/Milestone3_Evaluation_Demo.ipynb` | Milestone 3: lung masks, V2/V3, 3 seeds, counterfactual probes, final tables and figures, demo |
| `demo/` | standalone demo: `predict.py` (command line), `app.py` (Gradio web app), `xai_core.py` |
| `data/splits.csv` | patient-grouped 70/15/15 split (train 4,047 · val 873 · test 904, no patient overlap) |
| `runs/<variant>_resnet18_s<seed>/` | per run: training log, metrics, predictions, Grad-CAM metrics and figures |
| `runs/m3_summary.md`, `runs/m3_*.csv` | final Milestone 3 tables (performance, attention, probes; mean ± std over seeds) used in the report |
| `runs/summary*.md/.csv` | Milestone 2 summary tables (V0, V1, seed 42) |
| `figures/` | final report and slide figures, plus `mask_qc.png` (lung-mask quality check) |
| `reports/` | Milestone 1 proposal, Milestone 2 interim report, final technical report (`Final_Technical.Report.pdf`) and final presentation slides |

Model checkpoints (`best.pt`, ~45 MB each) are attached to the GitHub Release **v1.0**, not stored in the repository
(GitHub's web upload limit is 25 MB per file).
The raw Grad-CAM arrays (`cams_test*.npz`, ~10 MB each) are not uploaded either: all numbers derived from them are in each
run's `gradcam_metrics_test*.csv` / `attention*.json` and in `runs/m3_*.csv`, the heatmaps are in the `gradcam_*.png`
figures, and the notebook regenerates the arrays when rerun.

## Input variants and probes
| Variant | Input | Question |
|---|---|---|
| V0 | full image, aspect ratio kept, zero padding | baseline |
| V1 | 10% border crop | are edge markers/text needed? |
| V2 | lung-masked (outside the lungs = 0) | can the model work from lung pixels only? |
| V3 | stretched to 224×224, no padding | what happens without the image-shape cue? |

Probes feed a trained model a changed test input: V0 on V1/V2/V3 inputs, and the **blank probe** (radiograph replaced by flat
gray, only the padding pattern kept) for V0, V1 and V3. A model that does not use image shape scores AUC ≈ 0.5 on blank images.

## Results
Milestone 2 (V0, seed 42): test AUC 0.995, F1 0.987, sensitivity 0.985, specificity 0.970. Pneumonia X-rays are more often
wider than tall, so they get more padding (34% vs 18% of the input); the padding amount alone predicts pneumonia with AUC 0.87.
Milestone 3 (ResNet-18, 3 seeds, mean ± std), full tables in `runs/m3_summary.md` and the full analysis in
`reports/Final_Technical.Report.pdf`:

| Variant | Test AUC | Specificity (official-110 subset) | Border attention | Lung ratio (lung area) | Pointing game |
|---|---|---|---|---|---|
| V0 full | 0.995 ± 0.001 | 0.79 ± 0.02 | 0.229 | 0.343 (0.244) | 0.35 |
| V1 crop | 0.997 ± 0.001 | 0.78 ± 0.03 | 0.204 | 0.483 (0.373) | 0.62 |
| V2 lung-masked | 0.995 ± 0.002 | **0.85 ± 0.02** | 0.154 | 0.406 (0.244) | 0.48 |
| V3 no padding | 0.996 ± 0.001 | 0.77 ± 0.02 | 0.252 | 0.436 (0.343) | 0.41 |

Key findings: (1) attention is not reliance: V0 looks at the padding, yet gives the same AUC (0.996) on inputs with no
padding; (2) V0 does use context outside the lungs: on lungs-only inputs its AUC drops to 0.88; (3) the padding still decides V0's hard
cases: its false positives are wide normal X-rays on which it looks at the padding and corner markers; (4) removing one cue moves
attention to the next one (V3 shifts to the marker corners); (5) the lung-masked model V2 generalises best and is the one we
recommend. The blank probe was inconclusive (every model calls flat-gray images pneumonia).

## How to run
Milestones 1 and 2 notebooks run top to bottom in Colab on their own. Milestone 3 contains the full pipeline (data, split,
training, Grad-CAM) so it is the only one needed to reproduce the final results:

1. Open `notebooks/Milestone3_Evaluation_Demo.ipynb` in Google Colab with a **T4 GPU** (Runtime → Change runtime type).
2. Optional: copy `data/splits.csv` to `MyDrive/cxr_shortcut_audit/splits.csv` to reuse the exact split, and keep the
   Milestone 2 `runs/` folder there so V0/V1 seed 42 are reused.
3. Runtime → Run all. The dataset downloads from Kaggle automatically. Everything takes about 2 hours; finished steps are
   skipped, so after a disconnect just run all again. Part 10 prints a public Gradio link for the demo.

### Demo
- **Video:** `demo.mov` in Release **v1.0** (https://github.com/touleenbakir-eng/Pneumonia-Detection-Shortcut-Audit-on-Chest-X-Rays/releases/tag/v1.0): a 5-minute walkthrough of the app on a normal and a pneumonia X-ray.
- **Run it yourself (any computer, CPU is fine):** download `bestV0.pt`, `bestV2.pt`, `bestV3.pt` from Release v1.0 and
  save them as `best.pt` in `demo/models/V0_resnet18_s42/`, `demo/models/V2_resnet18_s42/` and
  `demo/models/V3_resnet18_s42/` respectively (the `config.json` and `metrics.json` next to them are already in the repo), then:
```bash
pip install -r demo/requirements.txt
# each demo/models/<run>/ folder needs best.pt, config.json, metrics.json (see demo/models/README.md)
python demo/predict.py --model demo/models/V0_resnet18_s42 --image path/to/xray.jpeg      # JSON + Grad-CAM overlay PNG
python demo/app.py --share                                                     # Gradio web app
```

Research use only. The model is not validated for clinical diagnosis.
