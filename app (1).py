import gradio as gr
import base64
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms, models
import joblib

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent

# ── Load background image as base64 at startup ──────────────
# Place background.jpg in the same folder as app.py in your HF Space.
_BG_PATH = BASE_DIR / "background.jpg"
if _BG_PATH.exists():
    with open(_BG_PATH, "rb") as _f:
        _BG_B64 = base64.b64encode(_f.read()).decode("ascii")
    BG_DATA_URI = f"data:image/jpeg;base64,{_BG_B64}"
else:
    BG_DATA_URI = ""          # fallback: solid green only
print(f"Background image: {'loaded' if _BG_PATH.exists() else 'NOT FOUND — using solid colour'}")

MODEL_PATH  = BASE_DIR / "exported_model" / "tree_model.pth"
LABELS_PATH = BASE_DIR / "exported_model" / "labels.joblib"

IMAGE_SIZE           = 224
CONFIDENCE_THRESHOLD = 0.50
IMAGENET_MEAN        = [0.485, 0.456, 0.406]
IMAGENET_STD         = [0.229, 0.224, 0.225]


def load_all_resources():
    if not LABELS_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"CRITICAL ERROR: 'exported_model' folder missing at {BASE_DIR}. "
            "Please upload 'tree_model.pth' and 'labels.joblib'."
        )
    labels = joblib.load(str(LABELS_PATH))
    model  = models.mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(labels))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE).eval()
    return model, labels

best_model, class_names = load_all_resources()
print(f"Loaded {len(class_names)} species.")

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class GradCAM:
    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target_layer = model.features[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _, __, output):
        self.activations = output.detach()

    def _save_gradient(self, _, __, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor):
        self.model.eval()
        t = image_tensor.unsqueeze(0).to(DEVICE)
        t.requires_grad_(True)
        output = self.model(t)
        pred   = torch.softmax(output, dim=1)[0].argmax().item()
        self.model.zero_grad()
        output[0, pred].backward()
        pooled = self.gradients.mean(dim=[0, 2, 3])
        act    = self.activations[0].clone()
        for i, w in enumerate(pooled):
            act[i] *= w
        heatmap = act.mean(dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        heatmap /= (heatmap.max() + 1e-8)
        return heatmap


def overlay_gradcam(pil_image, heatmap):
    img_np = np.array(pil_image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32) / 255.0
    heatmap_resized = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
        )
    ).astype(np.float32) / 255.0
    colormap = plt.colormaps["jet"](heatmap_resized)[:, :, :3]
    overlay  = np.clip(0.55 * img_np + 0.45 * colormap, 0, 1)
    return (overlay * 255).astype(np.uint8)


gradcam = GradCAM(best_model)
print("Grad-CAM initialised.")


def do_classify(image):
    if image is None:
        return None, None, None, None, None
    pil = image if isinstance(image, Image.Image) else Image.fromarray(image)
    pil = pil.convert("RGB")
    tensor = eval_transform(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(best_model(tensor), dim=1)[0]
    top_probs, top_idx = torch.topk(probs, k=min(3, len(class_names)))
    top_dict   = {class_names[i.item()]: float(p.item()) for p, i in zip(top_probs, top_idx)}
    confidence = float(top_probs[0].item())
    name       = class_names[top_idx[0].item()]
    uncertain  = confidence < CONFIDENCE_THRESHOLD
    display    = f"Uncertain (best guess: {name})" if uncertain else name
    lines = [
        "Tree Species Identifier",
        f"Species    : {name}",
        f"Confidence : {confidence:.2%}",
        "---",
        "Top predictions:",
    ] + [f"  {k}: {v:.2%}" for k, v in top_dict.items()]
    return display, confidence, top_dict, "\n".join(lines), pil


def do_gradcam(stored):
    if stored is None:
        return None, "No image available. Please go back and upload one."
    pil  = stored if isinstance(stored, Image.Image) else Image.fromarray(stored)
    pil  = pil.convert("RGB")
    heat = gradcam.generate(eval_transform(pil))
    return overlay_gradcam(pil, heat), "Done!"


def go_start():        return gr.update(selected=0)
def go_instructions(): return gr.update(selected=1)
def go_upload():       return gr.update(selected=2)

def go_results(image):
    if image is None:
        warn = "Please upload an image before continuing."
        return (
            gr.update(value=warn),
            gr.update(value=""),
            {},
            "",
            None,
            None,
            gr.update(selected=2),
        )

    name, confidence, top_dict, share_text, pil = do_classify(image)
    conf_pct = f"{confidence:.1%}" if confidence is not None else "—"

    name_html = (
        f"<div class='species-card'>"
        f"  <div class='species-label'>Identified Species</div>"
        f"  <div class='species-name'>{name}</div>"
        f"  <div class='species-conf'>Confidence: <strong>{conf_pct}</strong></div>"
        f"</div>"
    )

    return (
        gr.update(value=""),
        gr.update(value=name_html),
        top_dict,
        share_text,
        pil,
        pil,
        gr.update(selected=3),
    )

def start_over():
    return (
        gr.update(value=""),
        gr.update(value=""),
        {},
        "",
        None,
        None,
        None,
        gr.update(value=""),
        None,
        gr.update(selected=0),
    )


# ============================================================
# CSS
# ============================================================
# NOTE: background.jpg must be uploaded to the root of your
#       HuggingFace Space repo alongside app.py.
#       Gradio serves it at /file=background.jpg automatically.
# ============================================================

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,400&family=Source+Serif+4:ital,wght@0,300;0,400;0,600;1,300&display=swap');

/* ── Global dark-text reset ── */
.gradio-container,
.gradio-container *:not(button):not(.btn-primary):not(.btn-secondary):not(.btn-danger):not(.step-num) {{
    color: #1A1208 !important;
}}
.gradio-container .step-num,
.gradio-container button.btn-primary,
.gradio-container .btn-primary > button,
.gradio-container button.btn-danger,
.gradio-container .btn-danger > button {{
    color: #F7F3EC !important;
}}
.gradio-container input,
.gradio-container textarea,
.gradio-container select {{
    color: #1A1208 !important;
    background: #F7F3EC !important;
}}
.gradio-container input::placeholder,
.gradio-container textarea::placeholder {{
    color: #9A8E78 !important;
    opacity: 1 !important;
}}

/* ── Full-width layout ── */
gradio-app {{
    display: block !important;
    width: 100% !important;
    min-width: 100% !important;
}}
body, html {{
    margin: 0 !important;
    padding: 0 !important;
}}

/* ── Background image ──
   background.jpg is served by Gradio from the repo root.
   Falls back to forest green if the image hasn't loaded yet. */
.gradio-container {{
    background-color: #2a5c1e !important;
    background-image: url('{BG_DATA_URI}') !important;
    background-size: cover !important;
    background-position: center top !important;
    background-attachment: fixed !important;
    background-repeat: no-repeat !important;
    font-family: 'Source Serif 4', serif !important;
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 2rem !important;
    min-height: 100vh !important;
    box-sizing: border-box !important;
}}
.gradio-container > .main,
.gradio-container > .main > .wrap,
.gradio-container > .main > .wrap > div {{
    max-width: 100% !important;
    width: 100% !important;
}}
footer {{ display: none !important; }}

/* ── Hide tab bar ── */
button[role="tab"],
.tab-nav,
#main-tabs .tab-nav,
#main-tabs > .tab-nav,
#main-tabs > div > .tab-nav,
.gradio-container .tabs > .tab-nav,
.gradio-container [id="main-tabs"] .tab-nav,
.gradio-container [id="main-tabs"] > div > button,
.gradio-container [id="main-tabs"] > div:first-child {{
    display: none !important;
}}

/* ── Strip Gradio HTML wrapper padding ── */
.gradio-container .prose,
.gradio-container [data-testid="html"],
.gradio-container .gr-prose,
.gradio-container .html-container,
.gradio-container .block.svelte-1xyfx7a {{
    padding: 0 !important;
    margin: 0 !important;
    width: 100% !important;
    box-sizing: border-box !important;
}}
.page-col > .block {{ margin-bottom: 0 !important; }}

/* ── Slide-in animation ── */
@keyframes slideIn {{
    from {{ opacity: 0; transform: translateY(20px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}
.page-col {{
    animation: slideIn 0.4s cubic-bezier(.25,.8,.25,1);
    width: 100% !important;
    max-width: 100% !important;
    flex: 1 1 100% !important;
}}

/* ── Typography ── */
.page-shell {{
    padding: 1.8rem 2.8rem 1.6rem;
    background: transparent;
}}
.page-eyebrow {{
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #7A6E52;
    margin-bottom: 0.4rem;
}}
.page-title {{
    font-family: 'Playfair Display', serif !important;
    font-size: clamp(3rem, 5.5vw, 5.5rem) !important;
    font-weight: 900 !important;
    color: #1E3A0A !important;
    line-height: 1.1 !important;
    margin: 0 0 1.2rem 0 !important;
}}
.page-subtitle {{
    font-size: 1.03rem;
    color: #1E1A10;
    line-height: 1.78;
}}
.leaf-divider {{
    text-align: center;
    color: #A09070;
    font-size: 1rem;
    letter-spacing: 0.4em;
    margin: 1.4rem 0;
    opacity: 0.7;
}}

/* ── Steps ── */
.steps-grid {{ display:flex; flex-direction:column; gap:0.9rem; margin:1.4rem 0; }}
.step-row {{
    display:flex; align-items:flex-start; gap:1.1rem;
    background:#F0EAD8 !important; border:1px solid #DACCAC;
    border-radius:12px; padding:0.9rem 1.2rem;
    color: #1A1208 !important;
}}
.step-num {{
    background:#2D5016; color:#F7F3EC;
    font-family:'Playfair Display',serif;
    font-size:1rem; font-weight:700;
    width:2rem; height:2rem; border-radius:50%;
    display:flex; align-items:center; justify-content:center;
    flex-shrink:0;
}}
.step-body strong {{ color: #1E3A0A !important; font-weight: 700 !important; }}
.step-body p {{ margin: 0.15rem 0 0 !important; color: #1A1208 !important; font-size: 0.95rem !important; line-height: 1.6 !important; }}

/* ── Buttons ── */
button.btn-primary, .btn-primary > button {{
    background: #2D5016 !important; color: #F7F3EC !important;
    border: none !important; border-radius: 10px !important;
    font-family: 'Source Serif 4', serif !important;
    font-size: 1rem !important; font-weight: 600 !important;
    padding: 0.65rem 1.9rem !important; cursor: pointer !important;
    transition: background 0.2s, transform 0.15s !important;
    box-shadow: 0 2px 8px rgba(45,80,22,0.18) !important;
}}
button.btn-primary:hover, .btn-primary > button:hover {{
    background: #3D6B20 !important; transform: translateY(-1px) !important;
}}
button.btn-secondary, .btn-secondary > button {{
    background: transparent !important; color: #2D5016 !important;
    border: 1.5px solid #2D5016 !important; border-radius: 10px !important;
    font-family: 'Source Serif 4', serif !important;
    font-size: 1rem !important; font-weight: 600 !important;
    padding: 0.65rem 1.7rem !important; cursor: pointer !important;
    transition: background 0.2s, transform 0.15s !important;
}}
button.btn-secondary:hover, .btn-secondary > button:hover {{
    background: #EBF0E4 !important; transform: translateY(-1px) !important;
}}
button.btn-danger, .btn-danger > button {{
    background: #7A1F1F !important; color: #FDF0F0 !important;
    border: none !important; border-radius: 10px !important;
    font-family: 'Source Serif 4', serif !important;
    font-size: 0.92rem !important; font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important; cursor: pointer !important;
    transition: background 0.2s !important;
}}
button.btn-danger:hover, .btn-danger > button:hover {{ background: #921F1F !important; }}

/* ── Species card ── */
.species-card {{
    background: linear-gradient(135deg,#EBF0E4 0%,#F5F0E8 100%);
    border: 1.5px solid #C8D8B0; border-radius:14px;
    padding:1.2rem 1.5rem; margin-bottom:0.9rem;
}}
.species-label {{
    font-size:0.67rem; font-weight:600;
    letter-spacing:0.2em; text-transform:uppercase; color:#7A6E52;
    margin-bottom:0.35rem;
}}
.species-name {{
    font-family:'Playfair Display',serif;
    font-size:1.75rem; font-weight:700;
    color:#1E3A0A; line-height:1.2; margin-bottom:0.4rem;
}}
.species-conf {{ font-size:0.93rem; color:#4A5C34; }}

/* ── Image upload ── */
.img-upload-box {{
    background: #F7F3EC !important;
    border: 1px solid #D4C9AF !important;
    border-top: none !important;
    border-radius: 0 !important;
    padding: 0.8rem 1rem !important;
    margin-top: -1rem !important;
    box-sizing: border-box !important;
}}
.gradio-container .image-frame ~ div,
.gradio-container .image-container .toolbar,
.gradio-container [data-testid="image"] .absolute,
.gradio-container [data-testid="image"] .icon-buttons,
.gradio-container .image-container > div:not(.image-frame) {{
    background: rgba(247, 243, 236, 0.92) !important;
    color: #1E3A0A !important;
    border-radius: 6px !important;
}}
.gradio-container [data-testid="image"] button,
.gradio-container .image-container button {{
    background: rgba(247, 243, 236, 0.92) !important;
    color: #1E3A0A !important;
    border: 1px solid #D4C9AF !important;
}}
.img-upload-box span,
.img-upload-box p,
.img-upload-box .upload-text,
.img-upload-box svg text,
.img-upload-box svg path,
[data-testid="image"] .upload-text,
[data-testid="image"] span,
[data-testid="image"] p {{
    color: #1E1A10 !important;
    fill: #1E1A10 !important;
}}
.img-upload-box svg,
.img-upload-box svg *,
[data-testid="image"] svg,
[data-testid="image"] svg * {{
    stroke: #1E1A10 !important;
    fill: none !important;
}}
.img-upload-box label span {{ color: #1E3A0A !important; font-weight: 600 !important; }}

/* ── gr.Label ── */
.gradio-container .output-class,
.gradio-container .label-wrap > div:first-child {{
    background: #EBF0E4 !important;
    color: #1E3A0A !important;
    border-radius: 8px 8px 0 0 !important;
}}
.gradio-container .label-wrap,
.gradio-container [data-testid="label"],
.gradio-container .gr-label,
.gradio-container .output-label {{
    background: #F0EAD8 !important;
    border: 1px solid #D4C9AF !important;
    border-radius: 12px !important;
    color: #1E1A10 !important;
}}
.gradio-container .label-wrap .output-class,
.gradio-container [data-testid="label"] .output-class,
.gradio-container .output-class {{
    color: #1E3A0A !important;
    font-family: 'Playfair Display', serif !important;
    font-weight: 700 !important;
}}
.gradio-container .label-wrap span,
.gradio-container [data-testid="label"] span,
.gradio-container .label-wrap p,
.gradio-container [data-testid="label"] p {{ color: #1E1A10 !important; }}
.gradio-container .label-wrap .bg-orange-400,
.gradio-container .label-wrap .progress-bar,
.gradio-container [data-testid="label"] .progress-bar {{
    background: #2D5016 !important;
    opacity: 0.75;
}}

/* ── Misc ── */
.upload-warning p {{ color:#7A1F1F !important; font-size:0.94rem; }}
.gradcam-hint p {{
    font-size:0.8rem; color:#7A6E52; line-height:1.5;
    margin-top:0.5rem; font-style:italic;
}}
.share-box textarea {{
    font-family:'Courier New',monospace !important;
    font-size:0.82rem !important;
    line-height:1.55 !important;
    background:#F0EAD8 !important;
    border:1px solid #DACCAC !important;
    border-radius:8px !important;
    color:#2A2018 !important;
}}
label span {{ color:#4A4232 !important; font-family:'Source Serif 4',serif !important; }}
.gradio-container .gr-textbox > label,
.gradio-container [data-testid="textbox"] > label {{
    background: transparent !important;
    color: #7A6E52 !important;
}}

/* ── Unified page card ── */
.page-card {{
    background: #F7F3EC !important;
    border: 1px solid #D4C9AF !important;
    border-radius: 18px !important;
    overflow: hidden !important;
    margin: 1.5rem 0 !important;
    box-shadow: 0 4px 28px rgba(45,80,22,0.08) !important;
    padding: 0 !important;
}}
.page-card > .block,
.page-card > div > .block,
.page-card .block {{
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    gap: 0 !important;
}}
.section-divider {{
    border: none !important;
    border-top: 1px solid #D4C9AF !important;
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    height: 0 !important;
}}
.page-nav-row {{
    padding: 1rem 2.8rem !important;
    background: transparent !important;
    border-top: 1px solid #D4C9AF !important;
    justify-content: space-between !important;
}}
.page-nav-row-right {{
    padding: 1rem 2.8rem !important;
    background: transparent !important;
    border-top: 1px solid #D4C9AF !important;
    justify-content: flex-end !important;
}}
.panel-results-row {{
    gap: 2rem !important;
    align-items: flex-start !important;
    padding: 1.6rem 2.8rem !important;
    border-top: 1px solid #D4C9AF !important;
}}
.panel-share {{
    padding: 1.4rem 2.8rem 1.8rem !important;
    border-top: 1px solid #D4C9AF !important;
    background: transparent !important;
}}
.action-row-between {{
    justify-content: space-between !important;
    margin-top: 0.8rem !important;
}}

/* ══════════════════════════════════════════════════════════
   MOBILE RESPONSIVE  (≤ 640px)
   Stack columns, reduce padding, shrink fonts, full-width
   buttons so the app is fully usable on a phone screen.
   ══════════════════════════════════════════════════════════ */
@media (max-width: 640px) {{

    /* Reduce outer padding so card fills the phone screen */
    .gradio-container {{
        padding: 0 0.5rem !important;
        background-attachment: scroll !important; /* fixed causes bugs on iOS */
    }}

    /* Card fills the full width with tighter margin */
    .page-card {{
        margin: 0.6rem 0 !important;
        border-radius: 12px !important;
    }}

    /* Tighter section padding */
    .page-shell {{
        padding: 1.2rem 1.1rem 1rem !important;
    }}
    .page-nav-row,
    .page-nav-row-right {{
        padding: 0.8rem 1.1rem !important;
    }}
    .panel-results-row {{
        padding: 1rem 1.1rem !important;
        gap: 1rem !important;
    }}
    .panel-share {{
        padding: 1rem 1.1rem 1.4rem !important;
    }}

    /* Shrink title so it doesn't overflow */
    .page-title {{
        font-size: clamp(2rem, 9vw, 3rem) !important;
        margin: 0 0 0.6rem 0 !important;
    }}
    .page-subtitle {{
        font-size: 0.93rem !important;
    }}

    /* Stack the two-column results layout vertically */
    .panel-results-row > div,
    .panel-results-row .block {{
        flex-direction: column !important;
        width: 100% !important;
        min-width: 100% !important;
    }}

    /* Steps: smaller text, tighter gap */
    .steps-grid {{ gap: 0.65rem !important; margin: 0.9rem 0 !important; }}
    .step-row {{ padding: 0.75rem 0.9rem !important; gap: 0.8rem !important; }}
    .step-body p {{ font-size: 0.87rem !important; }}
    .step-num {{ width: 1.8rem !important; height: 1.8rem !important; font-size: 0.88rem !important; }}

    /* Buttons: full width on mobile for easy tapping */
    button.btn-primary, .btn-primary > button,
    button.btn-secondary, .btn-secondary > button,
    button.btn-danger, .btn-danger > button {{
        width: 100% !important;
        font-size: 0.95rem !important;
        padding: 0.75rem 1rem !important;
    }}

    /* Nav rows: stack buttons vertically on very narrow screens */
    .page-nav-row,
    .page-nav-row-right,
    .action-row-between {{
        flex-direction: column !important;
        gap: 0.5rem !important;
    }}

    /* Upload box: shorter height on phone */
    .img-upload-box {{
        height: 220px !important;
        min-height: 220px !important;
    }}

    /* Image previews: shrink for phone */
    .gradio-container [data-testid="image"] {{
        height: 200px !important;
        min-height: 200px !important;
    }}

    /* Share box: fewer lines on phone */
    .share-box textarea {{
        font-size: 0.78rem !important;
        min-height: 120px !important;
    }}

    /* Species name: smaller on phone */
    .species-name {{
        font-size: 1.3rem !important;
    }}

    /* Copy App Link button: full width */
    .gradcam-hint + div button,
    div[style*="text-align:center"] button {{
        max-width: 100% !important;
        width: 100% !important;
    }}

    /* Start page: compress the emoji row and tagline */
    .page-shell > div:first-child {{ font-size: 1.1rem !important; }}
}}

/* ── Tablet (641px – 900px): partial adjustments ── */
@media (min-width: 641px) and (max-width: 900px) {{

    .gradio-container {{ padding: 0 1rem !important; }}
    .page-shell {{ padding: 1.5rem 1.8rem 1.2rem !important; }}
    .page-nav-row, .page-nav-row-right {{ padding: 0.9rem 1.8rem !important; }}
    .panel-results-row {{ padding: 1.2rem 1.8rem !important; gap: 1.2rem !important; }}
    .panel-share {{ padding: 1.2rem 1.8rem 1.5rem !important; }}
    .page-title {{ font-size: clamp(2.2rem, 5vw, 3.5rem) !important; }}
}}
"""

COPY_JS = """
() => {
    const el = document.querySelector('.share-box textarea');
    if (el && el.value) {
        navigator.clipboard.writeText(el.value)
            .then(()  => alert('Copied to clipboard!'))
            .catch(()  => alert('Could not copy — please select the text manually.'));
    } else { alert('Nothing to copy yet — run a classification first.'); }
}
"""

# ============================================================
# UI
# ============================================================

with gr.Blocks(title="Hike and Seek", theme=gr.themes.Base()) as app:

    stored_image = gr.State(value=None)

    with gr.Tabs(selected=0, elem_id="main-tabs") as main_tabs:

        # ── PAGE 0 · START ────────────────────────────────────────
        with gr.Tab(label="Start", id=0, elem_id="tab-start"):
            with gr.Column(elem_classes="page-card"):
                gr.HTML("""
                <div class="page-shell" style="text-align:center;">
                    <div style="font-size:1.6rem;margin-bottom:0.4rem;letter-spacing:0.05em;">
                        🌲 🌳 🌲 🌴 🌳
                    </div>
                    <h1 class="page-title" style="margin-bottom:0.2rem;">Hike and Seek</h1>
                    <p style="
                        font-family:'Playfair Display',serif;
                        font-size:clamp(1.1rem,2vw,1.5rem);
                        font-weight:400;
                        font-style:italic;
                        color:#2D5016;
                        letter-spacing:0.18em;
                        text-transform:uppercase;
                        margin:0 auto 1.8rem;
                    ">🌿 ML-Assisted Tree Identifier 🍃</p>
                    <p class="page-subtitle" style="margin:0 auto 0.85rem;text-align:left;max-width:640px;">
                        This app uses a deep learning model (MobileNetV2) trained on 30 species of trail-side
                        tree photographs in order to identify the species from a single photo.
                        Upload any image of a tree, either its leaves, bark, or full silhouette, and
                        receive a species prediction along with a visual representation showing
                        exactly which part of the photo the model focused on via Grad-CAM.
                    </p>
                    <p class="page-subtitle" style="margin:0 auto;text-align:left;max-width:640px;">
                        Hike and Seek is built for hikers and nature enthusiasts, allowing them to know more
                        about the trees they see with the help of AI.
                    </p>
                </div>
                <hr class="section-divider">
                """)
                with gr.Row(elem_classes="page-nav-row-right"):
                    start_next_btn = gr.Button("Get Started  →", elem_classes="btn-primary")

        # ── PAGE 1 · INSTRUCTIONS ─────────────────────────────────
        with gr.Tab(label="Instructions", id=1, elem_id="tab-instructions"):
            with gr.Column(elem_classes="page-card"):
                gr.HTML("""
                <div class="page-shell">
                    <div class="page-eyebrow">Instructions</div>
                    <h2 class="page-title">How does the app work?</h2>
                    <div class="steps-grid">
                        <div class="step-row">
                            <div class="step-num">1</div>
                            <div class="step-body">
                                <strong>Upload an Image</strong>
                                <p>On the next page, upload, drag-and-drop, or take a clear photo of a tree.
                                Close-ups of leaves, bark shots, and full-tree silhouettes all work.
                                Avoid blurry or very dark images to increase accuracy.</p>
                            </div>
                        </div>
                        <div class="step-row">
                            <div class="step-num">2</div>
                            <div class="step-body">
                                <strong>Identify the Tree</strong>
                                <p>Click <em>Identify Tree</em>. The model performs a fast forward
                                pass (~1–3 s) and predicts the species of the uploaded image.</p>
                            </div>
                        </div>
                        <div class="step-row">
                            <div class="step-num">3</div>
                            <div class="step-body">
                                <strong>View the Results</strong>
                                <p>The Results page shows the predicted species name, confidence score,
                                and top-3 predictions ranked by probability.</p>
                            </div>
                        </div>
                        <div class="step-row">
                            <div class="step-num">4</div>
                            <div class="step-body">
                                <strong>Explore Grad-CAM</strong>
                                <p>Click <em>Generate Grad-CAM</em> to see a heatmap
                                marking the regions that drove the prediction.</p>
                            </div>
                        </div>
                        <div class="step-row">
                            <div class="step-num">5</div>
                            <div class="step-body">
                                <strong>Share or Start Over</strong>
                                <p>Copy the result summary, share the app link with friends,
                                or hit <em>Start Over</em> to classify another tree.</p>
                            </div>
                        </div>
                    </div>
                </div>
                <hr class="section-divider">
                """)
                with gr.Row(elem_classes="page-nav-row"):
                    instr_back_btn = gr.Button("←  Back",    elem_classes="btn-secondary")
                    instr_next_btn = gr.Button("Next  →",    elem_classes="btn-primary")

        # ── PAGE 2 · UPLOAD ───────────────────────────────────────
        with gr.Tab(label="Upload", id=2, elem_id="tab-upload"):
            with gr.Column(elem_classes="page-card"):
                gr.HTML("""
                <div class="page-shell">
                    <div class="page-eyebrow">Step 1 of 2</div>
                    <h2 class="page-title">Upload a Tree Photo</h2>
                    <p class="page-subtitle">
                        Take, select, or drag-and-drop a photo of a tree. Clear images of a tree's
                        leaves, bark, or full silhouette are accepted.
                    </p>
                </div>
                <hr class="section-divider">
                """)
                image_input    = gr.Image(type="pil", label="Tree Photo", height=380,
                                          elem_classes="img-upload-box")
                upload_warning = gr.Markdown("", elem_classes="upload-warning")
                gr.HTML("<hr class='section-divider'>")
                with gr.Row(elem_classes="page-nav-row"):
                    upload_back_btn = gr.Button("←  Back",         elem_classes="btn-secondary")
                    upload_next_btn = gr.Button("Identify Tree  →", elem_classes="btn-primary")

        # ── PAGE 3 · RESULTS ──────────────────────────────────────
        with gr.Tab(label="Results", id=3, elem_id="tab-results"):
            with gr.Column(elem_classes="page-card"):
                gr.HTML("""
                <div class="page-shell" style="padding-bottom:1.2rem;">
                    <div class="page-eyebrow">Step 2 of 2</div>
                    <h2 class="page-title">Results</h2>
                </div>
                <hr class="section-divider">
                """)

                with gr.Row(elem_classes="panel-results-row"):
                    # LEFT — prediction + top predictions
                    with gr.Column(scale=1):
                        gr.HTML("<p style='font-size:0.69rem;letter-spacing:0.18em;"
                                "text-transform:uppercase;color:#7A6E52;font-weight:600;"
                                "margin-bottom:0.35rem;'>Prediction</p>")
                        predicted_name = gr.HTML("")
                        result_preview = gr.Image(
                            type="pil", show_label=False,
                            interactive=False, height=190,
                        )
                        labels_out = gr.Label(num_top_classes=3, show_label=False)

                    # RIGHT — Grad-CAM + Share Link
                    with gr.Column(scale=1):
                        gr.HTML("<p style='font-size:0.69rem;letter-spacing:0.18em;"
                                "text-transform:uppercase;color:#7A6E52;font-weight:600;"
                                "margin-bottom:0.35rem;'>Grad-CAM: Where the model looked</p>")
                        gradcam_out = gr.Image(
                            type="numpy", show_label=False,
                            interactive=False, height=270,
                        )
                        gradcam_status = gr.Markdown("")
                        gradcam_btn = gr.Button("🔍 Generate Grad-CAM", elem_classes="btn-secondary")
                        gr.HTML("""
                        <div style='margin-top:1rem;text-align:center;'>
                            <p style='font-size:0.69rem;letter-spacing:0.18em;text-transform:uppercase;
                                      color:#7A6E52;font-weight:600;margin-bottom:0.6rem;'>
                                🔗 App Share Link
                            </p>
                            <button onclick="
                                const url = window.location.href;
                                navigator.clipboard.writeText(url)
                                    .then(() => { this.textContent='✅ Link Copied!';
                                                  setTimeout(()=>this.textContent='📋 Copy App Link',1800); })
                                    .catch(() => { prompt('Copy this link:', url); });
                            " style='background:#2D5016;color:#F7F3EC;border:none;
                                      border-radius:10px;padding:0.6rem 2rem;font-size:0.9rem;
                                      font-weight:600;cursor:pointer;width:100%;max-width:260px;'>
                                📋 Copy App Link
                            </button>
                        </div>
                        <script>
                            (function() {
                                function hideTabs() {
                                    document.querySelectorAll(
                                        'button[role="tab"], .tab-nav, #main-tabs > div:first-child'
                                    ).forEach(function(b) { b.style.display = 'none'; });
                                }
                                hideTabs();
                                setTimeout(hideTabs, 300);
                                setTimeout(hideTabs, 800);
                            })();
                        </script>
                        """)

                with gr.Column(elem_classes="panel-share"):
                    gr.HTML("<p style='font-size:0.69rem;letter-spacing:0.18em;"
                            "text-transform:uppercase;color:#7A6E52;font-weight:600;"
                            "margin-bottom:0.5rem;'>📋 Result Summary</p>")
                    share_box = gr.Textbox(
                        label="", lines=7, interactive=True,
                        placeholder="Run identification to generate a shareable summary…",
                        elem_classes="share-box",
                    )
                    with gr.Row(elem_classes="action-row-between"):
                        start_over_btn = gr.Button("🔄 Start Over",       elem_classes="btn-danger")
                        copy_btn       = gr.Button("📋 Copy Summary Text", elem_classes="btn-secondary")

    # ── Wire everything up ────────────────────────────────────

    start_next_btn.click(fn=go_instructions, outputs=main_tabs)

    instr_back_btn.click(fn=go_start,         outputs=main_tabs)
    instr_next_btn.click(fn=go_upload,        outputs=main_tabs)

    upload_back_btn.click(fn=go_instructions, outputs=main_tabs)

    upload_next_btn.click(
        fn=go_results,
        inputs=image_input,
        outputs=[
            upload_warning,
            predicted_name,
            labels_out,
            share_box,
            stored_image,
            result_preview,
            main_tabs,
        ],
    )

    gradcam_btn.click(
        fn=do_gradcam,
        inputs=stored_image,
        outputs=[gradcam_out, gradcam_status],
    )

    copy_btn.click(fn=None, js=COPY_JS)

    start_over_btn.click(
        fn=start_over,
        outputs=[
            upload_warning,
            predicted_name,
            labels_out,
            share_box,
            stored_image,
            result_preview,
            gradcam_out,
            gradcam_status,
            image_input,
            main_tabs,
        ],
    )

# ── Launch ────────────────────────────────────────────────────
# allowed_paths lets Gradio serve background.jpg from the repo root
app.launch(
    css=CSS,
    share=True,
    allowed_paths=[str(BASE_DIR)],
)
