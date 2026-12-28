"""Command-line demo: predict Normal/Pneumonia for chest X-rays and save the Grad-CAM overlay.

    python demo/predict.py --model demo/models/V0 --image xray.jpeg [--image another.jpeg] [--out demo_out]

Prints a JSON line per image (prediction, probability, attention shares, verdict)
and writes <name>_gradcam.png next to it in --out.
"""
import argparse
import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xai_core import LoadedModel, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder with best.pt, config.json, metrics.json")
    ap.add_argument("--image", required=True, action="append", help="chest X-ray (repeat for several)")
    ap.add_argument("--out", default="demo_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lm = LoadedModel(args.model)
    for path in args.image:
        r = predict(lm, Image.open(path))
        png = os.path.join(args.out, os.path.splitext(os.path.basename(path))[0] + "_gradcam.png")
        Image.fromarray(r.pop("overlay")).save(png)
        print(json.dumps({"image": path, **r, "gradcam_png": png}))


if __name__ == "__main__":
    main()
