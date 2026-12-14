## Test performance (threshold = Youden J on validation)

| Variant | Run | Best epoch | Val AUC | Test Acc | Test AUC | Test F1 | Sensitivity | Specificity | Bal. Acc | ECE | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V0 full image | V0_resnet18_s42 | 10 | 0.999 | 0.981 | 0.995 | 0.987 | 0.99 | 0.97 | 0.978 | 0.016 | 0.88 |
| V1 border crop | V1_resnet18_s42 | 19 | 1.000 | 0.980 | 0.996 | 0.986 | 0.99 | 0.97 | 0.976 | 0.019 | 0.55 |


## Grad-CAM attention (test set)

| Variant | Run | Border ratio (all) | Border ratio (correct / wrong) | Border ratio (Normal / Pneumonia) | Padding ratio | Peak in border | Sanity ρ (trained vs. random) | Uniform border |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V0 full image | V0_resnet18_s42 | 0.249 | 0.248 / 0.279 | 0.122 / 0.294 | 0.254 | 0.165 | 0.03 | 0.354 |
| V1 border crop | V1_resnet18_s42 | 0.226 | 0.226 / 0.236 | 0.164 / 0.248 | 0.230 | 0.003 | -0.02 | 0.354 |
