# Model folders for the demo

Each subfolder is one trained model, named as it should appear in the app (`V0`, `V3`, `V2`, ...).
Copy these three files from the run folder in Google Drive (`MyDrive/cxr_shortcut_audit/runs/<run>/`):

```
demo/models/V0/   <- runs/V0_resnet18_s42/{best.pt, config.json, metrics.json}
demo/models/V3/   <- runs/V3_resnet18_s42/{best.pt, config.json, metrics.json}
demo/models/V2/   <- runs/V2_resnet18_s42/{best.pt, config.json, metrics.json}
```

`best.pt` is about 45 MB. GitHub's web upload stops at 25 MB, so attach the checkpoints to a
GitHub **Release** (Releases → Draft a new release → attach files) instead of committing them,
and download them into these folders before running the demo.
