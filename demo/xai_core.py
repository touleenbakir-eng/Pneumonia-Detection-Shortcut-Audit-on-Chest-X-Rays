"""Standalone inference + Grad-CAM for the pneumonia shortcut audit (same code as the notebooks).

A model folder holds three files copied from a training run (runs/<variant>_resnet18_s42/):
    best.pt  config.json  metrics.json
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import models

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
VARIANT_NAMES = {"V0": "full image", "V1": "10% border crop", "V2": "lung-masked", "V3": "no padding"}


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ model
def build_model(arch="resnet18", dropout=0.2):
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 2))
    elif arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 2))
    elif arch == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier.in_features, 2))
    else:
        raise ValueError(arch)
    return m


def gradcam_layer(model):
    return model.layer4 if hasattr(model, "layer4") else model.features


class LoadedModel:
    def __init__(self, folder):
        cfg = json.load(open(os.path.join(folder, "config.json")))
        self.variant, self.crop_frac, self.size = cfg["variant"], cfg.get("crop_frac", 0.10), cfg.get("img_size", 224)
        self.threshold = json.load(open(os.path.join(folder, "metrics.json")))["youden_threshold"]
        self.dev = device()
        self.model = build_model(cfg.get("arch", "resnet18"), cfg.get("dropout", 0.2)).to(self.dev).eval()
        state = torch.load(os.path.join(folder, "best.pt"), map_location=self.dev, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.name = f"{self.variant} {VARIANT_NAMES.get(self.variant, '')}".strip()


# ------------------------------------------------------------------ preprocessing (eval, no augmentation)
def resize_pad(img, size, resample):
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    img = img.resize((nw, nh), resample)
    canvas = Image.new(img.mode, (size, size), 0)
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def preprocess(img, variant, lung=None, size=224, crop_frac=0.10):
    """Returns x (3xHxW normalised), valid (HxW, 0 on padding), lung (HxW) – all aligned."""
    img = img.convert("L")
    valid = Image.new("L", img.size, 255)
    lung = lung.resize(img.size, Image.NEAREST) if lung is not None else Image.new("L", img.size, 0)
    if variant == "V2":
        img = Image.fromarray((np.asarray(img) * (np.asarray(lung) > 127)).astype(np.uint8))
    if variant == "V1":
        w, h = img.size
        dx, dy = int(w * crop_frac), int(h * crop_frac)
        box = (dx, dy, w - dx, h - dy)
        img, valid, lung = img.crop(box), valid.crop(box), lung.crop(box)
    fit = (lambda im, r: im.resize((size, size), r)) if variant == "V3" else (lambda im, r: resize_pad(im, size, r))
    img, valid, lung = fit(img, Image.BILINEAR), fit(valid, Image.NEAREST), fit(lung, Image.NEAREST)
    valid_t = (TF.to_tensor(valid) > 0.5).float()
    x = TF.normalize((TF.to_tensor(img) * valid_t).repeat(3, 1, 1), MEAN, STD)
    return x, valid_t[0], (TF.to_tensor(lung) > 0.5).float()[0]


# ------------------------------------------------------------------ lung segmentation (TorchXRayVision)
_SEG = None


def segment_lungs(img):
    global _SEG
    import torchxrayvision as xrv
    dev = device()
    if _SEG is None:
        _SEG = xrv.baseline_models.chestx_det.PSPNet().to(dev).eval()
    ch = [_SEG.targets.index("Left Lung"), _SEG.targets.index("Right Lung")]
    a = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = a.shape
    s = max(h, w)
    canvas = np.zeros((s, s), np.float32)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    x = torch.from_numpy(canvas / 255.0 * 2048.0 - 1024.0)[None, None]
    x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False).to(dev)
    with torch.no_grad():
        p = torch.sigmoid(_SEG(x)[:, ch]).max(1, keepdim=True)[0]
    m = F.interpolate(p, size=(s, s), mode="bilinear", align_corners=False)[0, 0]
    m = m[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w]
    return Image.fromarray(((m > 0.5).cpu().numpy() * 255).astype(np.uint8))


# ------------------------------------------------------------------ Grad-CAM
def gradcam(model, layer, x):
    store = {}
    def fwd(m, i, o):
        store["a"] = o
        o.register_hook(lambda g: store.__setitem__("g", g))
    h = layer.register_forward_hook(fwd)
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        logits = model(x)
        cls = logits.argmax(1)
        model.zero_grad(set_to_none=True)
        logits.gather(1, cls.view(-1, 1)).sum().backward()
    h.remove()
    a, g = store["a"].detach(), store["g"].detach()
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    lo, hi = cam.flatten(1).min(1)[0].view(-1, 1, 1), cam.flatten(1).max(1)[0].view(-1, 1, 1)
    return ((cam - lo) / (hi - lo).clamp_min(1e-8))[0], torch.softmax(logits.detach().float(), 1)[0, 1].item()


def predict(lm: LoadedModel, img, lung=None):
    """Prediction, Grad-CAM overlay and attention check for one PIL image."""
    import matplotlib
    img = img.convert("L")
    if lung is None:
        lung = segment_lungs(img)
    x, valid, lung_t = preprocess(img, lm.variant, lung, lm.size, lm.crop_frac)
    cam, p = gradcam(lm.model, gradcam_layer(lm.model), x[None].to(lm.dev))
    cam = cam.cpu()
    e = float(cam.sum()) + 1e-8
    b = int(cam.shape[0] * 0.10)
    border = torch.ones_like(cam); border[b:-b, b:-b] = 0
    lung_ratio, lung_area = float((cam * lung_t).sum()) / e, float(lung_t.mean())
    gray = (x[0] * STD[0] + MEAN[0]).clamp(0, 1).numpy()
    heat = matplotlib.colormaps["jet"](cam.numpy())[..., :3]
    overlay = (np.clip(0.55 * np.stack([gray] * 3, -1) + 0.45 * heat, 0, 1) * 255).astype(np.uint8)
    on_lungs = lung_ratio >= max(0.5, lung_area)
    return {"model": lm.name, "label": "PNEUMONIA" if p >= lm.threshold else "NORMAL",
            "p_pneumonia": round(p, 4), "threshold": round(lm.threshold, 4),
            "attention_inside_lungs": round(lung_ratio, 3), "lung_area_of_input": round(lung_area, 3),
            "attention_on_border": round(float((cam * border).sum()) / e, 3),
            "attention_on_padding": round(float((cam * (1 - valid)).sum()) / e, 3),
            "verdict": "attention mostly on the lungs" if on_lungs else
                       "WARNING: attention mostly outside the lungs; treat this prediction with caution",
            "overlay": overlay}
