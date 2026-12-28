"""Gradio web demo: upload a chest X-ray, compare the baseline with a mitigated model.

    pip install -r demo/requirements.txt
    python demo/app.py            # opens http://127.0.0.1:7860 ; add --share for a public link

Model folders (each with best.pt, config.json, metrics.json) are read from demo/models/<name>/.
"""
import argparse
import glob
import os
import sys

import gradio as gr
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from xai_core import LoadedModel, predict, segment_lungs  # noqa: E402

_loaded = [LoadedModel(d) for d in sorted(glob.glob(os.path.join(HERE, "models", "*")))
           if os.path.exists(os.path.join(d, "best.pt"))]
if not _loaded:
    sys.exit("No models found: copy best.pt, config.json and metrics.json of a run into demo/models/<name>/")
MODELS = {m.name: m for m in _loaded}  # readable names, e.g. "V2 lung-masked"
BASE = next((n for n, m in MODELS.items() if m.variant == "V0"), next(iter(MODELS)))


def text(r):
    return (f"### {r['model']}\n**{r['label']}** (p(pneumonia) = {r['p_pneumonia']:.3f}, threshold {r['threshold']:.2f})\n\n"
            f"Attention inside lungs: **{r['attention_inside_lungs']:.0%}** (lungs cover {r['lung_area_of_input']:.0%} of the input) · "
            f"border: {r['attention_on_border']:.0%} · padding: {r['attention_on_padding']:.0%}\n\n{r['verdict']}")


def run(img, other):
    if img is None:
        return None, "Upload a chest X-ray", None, ""
    lung = segment_lungs(img.convert("L"))
    a = predict(MODELS[BASE], img, lung)
    b = predict(MODELS[other], img, lung) if other in MODELS else a
    return a["overlay"], text(a), b["overlay"], text(b)


with gr.Blocks(title="Pneumonia shortcut audit") as demo:
    gr.Markdown("# Pneumonia detection with a Grad-CAM shortcut check\n"
                "Upload a pediatric chest X-ray. The models predict Normal/Pneumonia and show **where they looked**. "
                "Research demo only, not for clinical use.")
    with gr.Row():
        inp = gr.Image(label="Chest X-ray", type="pil", image_mode="L")
        others = [m for m in MODELS if m != BASE] or [BASE]
        choice = gr.Dropdown(others, value=others[0], label=f"Compare {BASE} with")
    btn = gr.Button("Predict", variant="primary")
    with gr.Row():
        with gr.Column():
            o1 = gr.Image(label=f"{BASE} Grad-CAM"); t1 = gr.Markdown()
        with gr.Column():
            o2 = gr.Image(label="Comparison Grad-CAM"); t2 = gr.Markdown()
    ex = sorted(p for p in glob.glob(os.path.join(HERE, "examples", "*"))
                if p.lower().endswith((".jpeg", ".jpg", ".png")))    
    if ex:
        gr.Examples([[p] for p in ex], inputs=[inp])
    btn.click(run, [inp, choice], [o1, t1, o2, t2])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    demo.launch(share=ap.parse_args().share)
