# Model folders for the demo

Each subfolder is one trained model (seed 42); the folder name is the name shown in the app. The first one, V0, is the baseline.

```
demo/models/V0_resnet18_s42/   config.json, metrics.json  + best.pt  <- bestV0.pt from Release v1.0
demo/models/V2_resnet18_s42/   config.json, metrics.json  + best.pt  <- bestV2.pt from Release v1.0
demo/models/V3_resnet18_s42/   config.json, metrics.json  + best.pt  <- bestV3.pt from Release v1.0
```

`config.json` and `metrics.json` are in the repository. The checkpoints (about 45 MB each) are too large for the
repository, so they are attached to GitHub Release **v1.0**: download each one into its folder and rename it to `best.pt`.
