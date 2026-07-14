import streamlit as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm
import cv2
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.resnet50    import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from PIL import Image
import io, os, glob, random, time
from scipy.stats import chi2 as chi2_dist

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(page_title="NeuroScan AI", page_icon="🧠",
                   layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────────────────────
# CSS  — clean clinical redesign
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Base ─────────────────────────────────── */
html, body, [class*="css"] {
  font-family: 'Inter', system-ui, sans-serif;
  font-size: 15px;
  line-height: 1.6;
}
.stApp { background: #0d1421; color: #dde5f0; }

/* ── Sidebar ──────────────────────────────── */
section[data-testid="stSidebar"] {
  background: #111d2e !important;
  border-right: 1px solid #1e3248;
}
section[data-testid="stSidebar"] * { color: #8aa0b8 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #c8d8e8 !important; font-size: 0.85rem !important; letter-spacing: 0.04em; text-transform: uppercase; }
section[data-testid="stSidebar"] label { font-size: 0.82rem !important; color: #7a9ab5 !important; }
section[data-testid="stSidebar"] .stSelectbox > div { background: #162035 !important; border: 1px solid #1e3248 !important; border-radius: 8px !important; }
section[data-testid="stSidebar"] hr { border-color: #1e3248 !important; margin: 1rem 0; }

/* ── Tabs ─────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
  background: #111d2e;
  border-radius: 10px;
  padding: 5px;
  gap: 4px;
  border: 1px solid #1e3248;
}
.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  color: #5a7a95 !important;
  border-radius: 7px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  padding: 0.5rem 1.3rem !important;
  border: none !important;
  letter-spacing: 0.01em !important;
}
.stTabs [aria-selected="true"] {
  background: #1d4ed8 !important;
  color: #ffffff !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.8rem !important; }

/* ── Buttons ──────────────────────────────── */
.stButton > button {
  background: #1d4ed8 !important;
  color: #fff !important;
  border: none !important;
  border-radius: 8px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 0.83rem !important;
  font-weight: 500 !important;
  padding: 0.45rem 1.2rem !important;
  letter-spacing: 0.02em !important;
  transition: background 0.15s !important;
}
.stButton > button:hover { background: #2563eb !important; }

/* ── File uploader ───────────────────────── */
[data-testid="stFileUploader"] {
  background: #111d2e !important;
  border: 1.5px dashed #1e3248 !important;
  border-radius: 12px !important;
}

/* ── Global text ─────────────────────────── */
hr { border-color: #1e3248 !important; }
#MainMenu, footer, header { visibility: hidden; }

/* ══════════════════════════════════════════
   COMPONENT CLASSES
   ══════════════════════════════════════════ */

/* Hero */
.hero {
  background: linear-gradient(135deg, #111d2e 0%, #0d1a2e 60%, #0f1f36 100%);
  border: 1px solid #1e3248;
  border-radius: 16px;
  padding: 2.4rem 3rem;
  margin-bottom: 1.8rem;
  position: relative;
  overflow: hidden;
}
/* dot-grid texture — the signature element */
.hero::before {
  content: '';
  position: absolute;
  inset: 0;
  background-image: radial-gradient(circle, #2a4a6e 1px, transparent 1px);
  background-size: 28px 28px;
  opacity: 0.18;
  pointer-events: none;
}
.hero-badge {
  display: inline-block;
  background: rgba(59,130,246,0.1);
  border: 1px solid rgba(59,130,246,0.25);
  color: #60a5fa;
  font-size: 0.7rem;
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  padding: 0.22rem 0.8rem;
  border-radius: 100px;
  margin-bottom: 0.9rem;
}
.hero-title {
  font-size: 2rem;
  font-weight: 700;
  color: #e8f0fa;
  margin: 0 0 0.4rem;
  letter-spacing: -0.02em;
  line-height: 1.2;
}
.hero-title span { color: #4f8ef7; }
.hero-sub {
  color: #5a7a95;
  font-size: 0.92rem;
  font-weight: 400;
}

/* Metric cards */
.card {
  background: #152030;
  border: 1px solid #1e3248;
  border-radius: 12px;
  padding: 1.1rem 1.4rem;
}
.card-label {
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #456078;
  margin-bottom: 0.3rem;
}
.card-value {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.6rem;
  font-weight: 500;
  color: #e8f0fa;
  line-height: 1.2;
}
.card-sub {
  font-size: 0.76rem;
  color: #4a6070;
  margin-top: 0.25rem;
}

/* Result card — glass style */
.result-card {
  background: linear-gradient(135deg, rgba(21,32,48,0.9), rgba(13,26,46,0.9));
  border: 1px solid #253857;
  border-radius: 14px;
  padding: 1.6rem 1.8rem;
  backdrop-filter: blur(8px);
}
.result-label {
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #456078;
  margin-bottom: 0.6rem;
}
.result-class {
  font-size: 1.6rem;
  font-weight: 700;
  color: #e8f0fa;
  margin-bottom: 0.25rem;
}
.result-conf {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.9rem;
  color: #4f8ef7;
}
.result-desc {
  font-size: 0.86rem;
  color: #6080a0;
  line-height: 1.65;
  margin-top: 1rem;
  padding-top: 0.9rem;
  border-top: 1px solid #1e3248;
}

/* Tumor class tags */
.tag {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 500;
  padding: 0.28rem 0.85rem;
  border-radius: 100px;
  border: 1px solid;
  margin-bottom: 0.7rem;
  letter-spacing: 0.04em;
}
.tag-glioma    { color:#f87171; border-color:rgba(248,113,113,0.35); background:rgba(248,113,113,0.08); }
.tag-meningioma{ color:#fb923c; border-color:rgba(251,146,60,0.35);  background:rgba(251,146,60,0.08);  }
.tag-pituitary { color:#a78bfa; border-color:rgba(167,139,250,0.35); background:rgba(167,139,250,0.08); }
.tag-notumor   { color:#10b981; border-color:rgba(16,185,129,0.35);  background:rgba(16,185,129,0.08);  }

/* Section headers */
.sec-head {
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #4f8ef7;
  margin-bottom: 0.9rem;
  margin-top: 0.3rem;
  padding-bottom: 0.45rem;
  border-bottom: 1px solid #1a2e44;
}

/* Info / warn boxes */
.info-box {
  background: rgba(59,130,246,0.06);
  border-left: 3px solid #3b82f6;
  border-radius: 0 8px 8px 0;
  padding: 0.85rem 1.1rem;
  margin: 0.8rem 0;
  font-size: 0.86rem;
  color: #7090aa;
  line-height: 1.6;
}
.warn-box {
  background: rgba(245,158,11,0.06);
  border-left: 3px solid #f59e0b;
  border-radius: 0 8px 8px 0;
  padding: 0.85rem 1.1rem;
  margin: 0.8rem 0;
  font-size: 0.86rem;
  color: #7090aa;
  line-height: 1.6;
}

/* EDA card */
.eda-card {
  background: #152030;
  border: 1px solid #1e3248;
  border-radius: 12px;
  padding: 1.4rem;
}

/* Probability bar rows */
.prob-row {
  display: flex;
  align-items: center;
  gap: 0.9rem;
  margin-bottom: 0.5rem;
}
.prob-label {
  width: 95px;
  font-size: 0.8rem;
  color: #6080a0;
  text-align: right;
  flex-shrink: 0;
}
.prob-track {
  flex: 1;
  background: #111d2e;
  border-radius: 4px;
  height: 6px;
}
.prob-fill {
  height: 6px;
  border-radius: 4px;
}
.prob-pct {
  width: 48px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  color: #8aa0b8;
}

/* MC uncertainty badges */
.unc-low {
  background: rgba(16,185,129,0.08);
  border: 1px solid rgba(16,185,129,0.3);
  color: #10b981;
  font-size: 0.83rem;
  font-weight: 500;
  padding: 0.4rem 1rem;
  border-radius: 8px;
  display: inline-block;
  margin: 0.5rem 0;
}
.unc-moderate {
  background: rgba(245,158,11,0.08);
  border: 1px solid rgba(245,158,11,0.3);
  color: #f59e0b;
  font-size: 0.83rem;
  font-weight: 500;
  padding: 0.4rem 1rem;
  border-radius: 8px;
  display: inline-block;
  margin: 0.5rem 0;
}
.unc-high {
  background: rgba(239,68,68,0.08);
  border: 1px solid rgba(239,68,68,0.3);
  color: #ef4444;
  font-size: 0.83rem;
  font-weight: 500;
  padding: 0.4rem 1rem;
  border-radius: 8px;
  display: inline-block;
  margin: 0.5rem 0;
}

/* Upload placeholder */
.upload-empty {
  background: #111d2e;
  border: 1.5px dashed #1e3248;
  border-radius: 12px;
  padding: 2.8rem;
  text-align: center;
}
.upload-icon { font-size: 2.2rem; margin-bottom: 0.6rem; }
.upload-text { font-size: 0.86rem; color: #3a5570; }

/* Empty result placeholder */
.result-empty {
  background: #111d2e;
  border: 1px solid #1a2e44;
  border-radius: 12px;
  padding: 3rem;
  text-align: center;
}
.result-empty-icon { font-size: 2rem; margin-bottom: 0.6rem; }
.result-empty-text { font-size: 0.84rem; color: #2a4060; font-family: 'JetBrains Mono', monospace; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FOCAL LOSS
# ─────────────────────────────────────────────
class FocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=0.25, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma; self.alpha = alpha
    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
        ce     = -y_true * tf.math.log(y_pred)
        p_t    = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        return tf.reduce_mean(self.alpha * tf.pow(1.0 - p_t, self.gamma) * ce)
    def get_config(self):
        cfg = super().get_config(); cfg.update({"gamma": self.gamma, "alpha": self.alpha}); return cfg

CUSTOM_OBJECTS = {"FocalLoss": FocalLoss}

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
CLASS_NAMES  = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
CLASS_KEYS   = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_COLORS = {"Glioma":"#f87171","Meningioma":"#fb923c","No Tumor":"#10b981","Pituitary":"#a78bfa"}
CLASS_HEX    = ["#f87171","#fb923c","#10b981","#a78bfa"]
CLASS_TAG    = {"Glioma":"tag-glioma","Meningioma":"tag-meningioma",
                "No Tumor":"tag-notumor","Pituitary":"tag-pituitary"}
CLASS_DESCS  = {
    "Glioma":    "Gliomas arise from glial cells in the brain or spine — about 30% of all brain tumors and 80% of malignant ones. Symptoms include headaches, seizures, and cognitive changes.",
    "Meningioma":"Meningiomas originate in the meninges (brain lining). Usually benign and slow-growing, they are the most common primary brain tumor (~37% of cases).",
    "No Tumor":  "No tumor detected. The MRI shows no evidence of a brain tumor — normal brain tissue without suspicious masses.",
    "Pituitary": "Pituitary tumors form in the pituitary gland at the brain's base. Usually benign adenomas that affect hormone production.",
}
CLASS_FACTS  = {
    "Glioma":    {"Grade":"II–IV (WHO)","Malignant":"~80% cases","5yr Survival":"~35%","Prevalence":"~3 per 100k"},
    "Meningioma":{"Grade":"Mostly Grade I","Malignant":"~20% cases","5yr Survival":"~70%","Prevalence":"~8 per 100k"},
    "No Tumor":  {"Grade":"N/A","Malignant":"N/A","5yr Survival":"N/A","Prevalence":"Normal brain"},
    "Pituitary": {"Grade":"Mostly benign","Malignant":"<1% cases","5yr Survival":"~97%","Prevalence":"~10% of brain tumors"},
}
TRAIN_COUNTS = {"Glioma":1321,"Meningioma":1339,"No Tumor":1595,"Pituitary":1457}
TEST_COUNTS  = {"Glioma":300,"Meningioma":306,"No Tumor":405,"Pituitary":300}

MODEL_PATHS = {
    "Ensemble 🔗 (Best Accuracy)": "ensemble",
    "DSFF-Net 🧠 (Custom Model)":  "DSFF_Net_Final.keras",
    "ResNet50 (Final)":            "ResNet50_Final.keras",
    "EfficientNetB0 (Final)":      "EfficientNetB0_Final.keras",
}
CONV_LAYERS = {
    "Ensemble 🔗 (Best Accuracy)": "conv5_block3_out",
    "DSFF-Net 🧠 (Custom Model)":  "conv5_block3_out",   # ResNet50 branch of DSFF-Net
    "ResNet50 (Final)":            "conv5_block3_out",
    "EfficientNetB0 (Final)":      "top_activation",
}
IMG_SIZE = (224, 224)

# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS, compile=False)

# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
def get_preprocess(model_choice):
    return effnet_preprocess if "EfficientNet" in model_choice else resnet_preprocess

def preprocess_pil(pil_img, model_choice):
    arr = keras_image.img_to_array(pil_img.resize(IMG_SIZE)).astype("float32")
    return get_preprocess(model_choice)(arr.copy())

# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
def run_inference(img_pil, model, model_choice="", use_tta=True):
    orig_arr = keras_image.img_to_array(img_pil.resize(IMG_SIZE)) / 255.0
    if use_tta:
        views = [img_pil, img_pil.transpose(Image.FLIP_LEFT_RIGHT),
                 img_pil.rotate(10), img_pil.rotate(-10), img_pil.rotate(5)]
        preds = np.mean([
            model.predict(np.expand_dims(preprocess_pil(v, model_choice), 0), verbose=0)[0]
            for v in views], axis=0)
    else:
        preds = model.predict(np.expand_dims(preprocess_pil(img_pil, model_choice), 0), verbose=0)[0]
    return preds, int(np.argmax(preds)), orig_arr

def run_ensemble_inference(img_pil):
    rk, ek = "ResNet50 (Final)", "EfficientNetB0 (Final)"
    weighted, used = None, []
    if os.path.exists(MODEL_PATHS[rk]):
        m = load_model(MODEL_PATHS[rk])
        if m:
            p, _, _ = run_inference(img_pil, m, rk, use_tta=True)
            w = 0.65 if os.path.exists(MODEL_PATHS[ek]) else 1.0
            weighted = p * w; used.append(f"{rk} ({int(w*100)}%)")
    if os.path.exists(MODEL_PATHS[ek]):
        m = load_model(MODEL_PATHS[ek])
        if m:
            p, _, _ = run_inference(img_pil, m, ek, use_tta=True)
            w = 0.35 if weighted is not None else 1.0
            weighted = (weighted + p * w) if weighted is not None else p * w
            used.append(f"{ek} ({int(w*100)}%)")
    if weighted is None: return None, None, None, []
    return weighted, int(np.argmax(weighted)), keras_image.img_to_array(img_pil.resize(IMG_SIZE))/255.0, used


def is_dsff(model_choice):
    return "DSFF" in model_choice

def dsff_input(img_pil):
    """Prepare named-dict input for DSFF-Net (dual preprocessed streams)."""
    rn_x = np.expand_dims(preprocess_pil(img_pil, "ResNet50 (Final)"), 0)
    en_x = np.expand_dims(preprocess_pil(img_pil, "EfficientNetB0 (Final)"), 0)
    return {"resnet_input": rn_x, "effnet_input": en_x}

def run_dsff_inference(img_pil, model, use_tta=True):
    """TTA inference for the dual-input DSFF-Net."""
    orig_arr = keras_image.img_to_array(img_pil.resize(IMG_SIZE)) / 255.0
    if use_tta:
        views = [img_pil, img_pil.transpose(Image.FLIP_LEFT_RIGHT),
                 img_pil.rotate(10), img_pil.rotate(-10), img_pil.rotate(5)]
        preds = np.mean([
            model.predict(dsff_input(v), verbose=0)[0]
            for v in views], axis=0)
    else:
        preds = model.predict(dsff_input(img_pil), verbose=0)[0]
    return preds, int(np.argmax(preds)), orig_arr

def make_dsff_gradcam(dsff_model, img_pil, pred_index):
    """Grad-CAM using the ResNet50 branch inside DSFF-Net."""
    try:
        rn_stream  = dsff_model.get_layer("resnet50_stream")
        conv_out_t = rn_stream.get_layer("conv5_block3_out").output
        gm = tf.keras.models.Model(
            inputs=dsff_model.inputs, outputs=[conv_out_t, dsff_model.output])
        x_dict = dsff_input(img_pil)
        with tf.GradientTape() as tape:
            conv_out, preds = gm(x_dict)
            cls = preds[:, pred_index]
        grads   = tape.gradient(cls, conv_out)
        pooled  = tf.reduce_mean(grads, axis=(0,1,2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return None

def mc_predict_dsff(img_pil, model, n_iter=50):
    """MC Dropout for DSFF-Net: dict input on each stochastic pass."""
    x_dict = dsff_input(img_pil)
    all_preds = np.stack([
        model(x_dict, training=True).numpy()[0]
        for _ in range(n_iter)
    ])
    mean_pred = np.mean(all_preds, axis=0)
    std_pred  = np.std(all_preds,  axis=0)
    entropy   = -np.sum(mean_pred * np.log(mean_pred + 1e-10))
    return mean_pred, std_pred, all_preds, float(entropy / np.log(4))

def timed_inference(img_pil, model, model_choice):
    t0 = time.perf_counter()
    preds = model.predict(np.expand_dims(preprocess_pil(img_pil, model_choice), 0), verbose=0)[0]
    return preds, int(np.argmax(preds)), (time.perf_counter()-t0)*1000

# ─────────────────────────────────────────────
# GRAD-CAM
# ─────────────────────────────────────────────
def make_gradcam_heatmap(prep_batch, model, conv_layer, pred_index=None):
    try:
        gm = tf.keras.models.Model(model.input,
             [model.get_layer(conv_layer).output, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = gm(prep_batch)
            if pred_index is None: pred_index = tf.argmax(preds[0])
            cls = preds[:, pred_index]
        grads   = tape.gradient(cls, conv_out)
        pooled  = tf.reduce_mean(grads, axis=(0,1,2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return None

def overlay_gradcam(img_array, heatmap, alpha=0.45):
    h, w = img_array.shape[:2]
    hr   = cv2.resize(heatmap, (w, h))
    col  = np.uint8(255 * mpl_cm.jet(hr)[:,:,:3])
    base = np.uint8(255 * np.clip(img_array, 0, 1))
    return cv2.addWeighted(base, 1-alpha, col, alpha, 0)

# ─────────────────────────────────────────────
# MC DROPOUT
# ─────────────────────────────────────────────
def mc_predict(img_pil, model, model_choice, n_iter=50):
    """N stochastic forward passes (dropout active). Returns mean, std, all preds, normalised entropy."""
    x = np.expand_dims(preprocess_pil(img_pil, model_choice), 0)
    all_preds = np.stack([model(x, training=True).numpy()[0] for _ in range(n_iter)])
    mean_pred = np.mean(all_preds, axis=0)
    std_pred  = np.std(all_preds,  axis=0)
    entropy   = -np.sum(mean_pred * np.log(mean_pred + 1e-10))
    return mean_pred, std_pred, all_preds, float(entropy / np.log(4))

def get_uncertainty_level(norm_entropy):
    if norm_entropy < 0.15:
        return ("Low", "unc-low", "✓  Low Uncertainty",
                "Predictions are highly consistent across all MC sampling iterations. The model's decision boundary is stable for this scan.")
    elif norm_entropy < 0.45:
        return ("Moderate", "unc-moderate", "⚠  Moderate Uncertainty",
                "Some variability detected across sampling iterations. The model has a clear preference but is not fully consistent — cross-check Grad-CAM activation against known anatomy.")
    else:
        return ("High", "unc-high", "⚠⚠  High Uncertainty — Recommend Specialist Review",
                "Significant variability detected. This scan likely sits near a class boundary (e.g. Glioma vs Meningioma). A specialist radiologist should review this case.")

# ─────────────────────────────────────────────
# STATISTICAL COMPARISON
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def compute_statistical_comparison(dataset_root, n_per_class=50):
    rk, ek = "ResNet50 (Final)", "EfficientNetB0 (Final)"
    if not (os.path.exists(MODEL_PATHS[rk]) and os.path.exists(MODEL_PATHS[ek])): return None
    rm, em = load_model(MODEL_PATHS[rk]), load_model(MODEL_PATHS[ek])
    if rm is None or em is None: return None
    rn_p, ef_p, true = [], [], []
    rt, et = [], []
    for ci, cls in enumerate(CLASS_KEYS):
        folder = os.path.join(dataset_root,"Testing",cls)
        if not os.path.exists(folder): continue
        paths = sorted(glob.glob(os.path.join(folder,"*.jpg")) +
                       glob.glob(os.path.join(folder,"*.png")))[:n_per_class]
        for p in paths:
            try:
                img = Image.open(p).convert("RGB")
                t0 = time.perf_counter()
                rp = int(np.argmax(rm.predict(np.expand_dims(preprocess_pil(img,rk),0),verbose=0)[0]))
                rt.append((time.perf_counter()-t0)*1000)
                t0 = time.perf_counter()
                ep = int(np.argmax(em.predict(np.expand_dims(preprocess_pil(img,ek),0),verbose=0)[0]))
                et.append((time.perf_counter()-t0)*1000)
                rn_p.append(rp); ef_p.append(ep); true.append(ci)
            except: pass
    if not rn_p: return None
    n = len(rn_p)
    rn_p = np.array(rn_p); ef_p = np.array(ef_p); true = np.array(true)
    rc = (rn_p == true); ec = (ef_p == true)
    b = int(np.sum(rc & ~ec)); c = int(np.sum(~rc & ec))
    chi2_stat = (abs(b-c)-1)**2/(b+c) if b+c > 0 else 0.0
    p_val = float(1 - chi2_dist.cdf(chi2_stat, df=1)) if b+c > 0 else 1.0
    po = (int(np.sum(rc & ec)) + int(np.sum(~rc & ~ec))) / n
    pe = ((np.sum(rc)/n * np.sum(ec)/n) + (np.sum(~rc)/n * np.sum(~ec)/n))
    kappa = (po-pe)/(1-pe) if pe < 1 else 1.0
    return {"n":n,"rn_acc":float(np.mean(rc)*100),"ef_acc":float(np.mean(ec)*100),
            "b":b,"c":c,"chi2":float(chi2_stat),"p_value":p_val,
            "significant":p_val<0.05,"kappa":float(kappa),
            "rn_ms":float(np.mean(rt)),"ef_ms":float(np.mean(et))}

# ─────────────────────────────────────────────
# EDA HELPERS
# ─────────────────────────────────────────────
def find_dataset_root():
    for c in [".","./dataset","/content"]:
        if os.path.exists(os.path.join(c,"Training")): return c
    return None

@st.cache_data(show_spinner=False)
def load_sample_images(dataset_root, n_per_class=6):
    samples = {}
    for cls in CLASS_KEYS:
        folder = os.path.join(dataset_root,"Training",cls)
        if not os.path.exists(folder): continue
        imgs = glob.glob(os.path.join(folder,"*.jpg")) + glob.glob(os.path.join(folder,"*.png"))
        if imgs:
            loaded = []
            for p in random.sample(imgs, min(n_per_class,len(imgs))):
                try: loaded.append(np.array(Image.open(p).convert("RGB").resize((200,200))))
                except: pass
            samples[cls] = loaded
    return samples

@st.cache_data(show_spinner=False)
def compute_pixel_stats(dataset_root, n_sample=150):
    stats = {}
    for cls in CLASS_KEYS:
        folder = os.path.join(dataset_root,"Training",cls)
        if not os.path.exists(folder): continue
        paths = glob.glob(os.path.join(folder,"*.jpg"))+glob.glob(os.path.join(folder,"*.png"))
        pixels = []
        for p in random.sample(paths, min(n_sample,len(paths))):
            try:
                arr = np.array(Image.open(p).convert("L").resize((64,64)))/255.0
                pixels.append(arr.flatten())
            except: pass
        if pixels:
            all_px = np.concatenate(pixels)
            stats[cls] = {"mean":float(np.mean(all_px)),"std":float(np.std(all_px)),
                          "hist":np.histogram(all_px,bins=50,range=(0,1))}
    return stats

# ─────────────────────────────────────────────
# CHART HELPERS
# ─────────────────────────────────────────────
BG, SURF = "#0d1421", "#152030"

def dark_fig(figsize=(8,4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG); ax.set_facecolor(SURF)
    ax.tick_params(colors="#5a7a95", labelsize=9)
    for sp in ax.spines.values(): sp.set_color("#1e3248")
    return fig, ax

def dark_fig_multi(rows, cols, figsize):
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    fig.patch.set_facecolor(BG)
    for ax in (axes.flat if hasattr(axes,"flat") else [axes]):
        ax.set_facecolor(SURF); ax.tick_params(colors="#5a7a95", labelsize=9)
        for sp in ax.spines.values(): sp.set_color("#1e3248")
    return fig, axes

def chart_confidence_fig(preds, pred_idx):
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    fig.patch.set_facecolor(BG); ax.set_facecolor(SURF)
    colors = [CLASS_HEX[i] if i==pred_idx else "#1e3248" for i in range(4)]
    bars = ax.barh(CLASS_NAMES, preds*100, color=colors, height=0.52, edgecolor="none")
    for bar, val, i in zip(bars, preds*100, range(4)):
        c = "#dde5f0" if i==pred_idx else "#3a5570"
        ax.text(min(val+1,97), bar.get_y()+bar.get_height()/2,
                f"{val:.1f}%", va="center", ha="left",
                color=c, fontsize=9, fontweight="600", fontfamily="monospace")
    ax.set_xlim(0,110); ax.set_xlabel("Confidence (%)", color="#456078", fontsize=8.5)
    ax.tick_params(colors="#5a7a95", labelsize=9); ax.spines[:].set_visible(False)
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASS_NAMES, color="#8aa0b8", fontsize=9.5)
    ax.grid(axis="x", color="#1e3248", linewidth=0.5, alpha=0.7)
    fig.tight_layout(); return fig

def chart_gradcam_fig(img_array, heatmap, title="Grad-CAM"):
    overlay = overlay_gradcam(img_array, heatmap)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    fig.patch.set_facecolor(BG)
    labels = ["Original MRI", "Grad-CAM Heatmap", "Overlay"]
    for ax, label, img in zip(axes, labels, [np.uint8(255*np.clip(img_array,0,1)), None, overlay]):
        ax.set_facecolor(SURF)
        if label == "Grad-CAM Heatmap":
            ax.imshow(np.uint8(255*np.clip(img_array,0,1)), alpha=0.25)
            ax.imshow(cv2.resize(heatmap, IMG_SIZE), cmap="jet", alpha=0.8)
        else:
            ax.imshow(img)
        ax.set_title(label, color="#8aa0b8", fontsize=8.5, pad=7)
        ax.axis("off")
    fig.suptitle(title, color="#456078", fontsize=8, y=0.02)
    fig.tight_layout(rect=[0,0.06,1,1]); return fig

def compute_attention_agreement(heatmap_rn, heatmap_en):
    """
    Pearson correlation between two Grad-CAM heatmaps.
    Returns r in [-1, 1]: 1 = identical attention, 0 = no correlation.
    Also returns a binary interpretation label.
    """
    h_rn = cv2.resize(heatmap_rn, IMG_SIZE).flatten().astype(np.float32)
    h_en = cv2.resize(heatmap_en, IMG_SIZE).flatten().astype(np.float32)
    # Normalise to zero mean
    h_rn -= h_rn.mean(); h_en -= h_en.mean()
    denom = np.linalg.norm(h_rn) * np.linalg.norm(h_en)
    r = float(np.dot(h_rn, h_en) / denom) if denom > 1e-8 else 0.0
    if r >= 0.70:
        level = "High"
        note  = ("Both models attend to very similar regions. "
                 "The ensemble's advantage here likely comes from averaging away noise "
                 "rather than from complementary features.")
    elif r >= 0.40:
        level = "Moderate"
        note  = ("Partially overlapping attention with some divergence. "
                 "The ensemble captures a blend of both perspectives, "
                 "explaining its marginal accuracy gain over either model alone.")
    else:
        level = "Low"
        note  = ("Models attend to largely different regions — genuine complementarity. "
                 "This is the primary reason the ensemble outperforms both individual models: "
                 "each architecture detects cues the other misses.")
    return r, level, note

def chart_dual_gradcam(img_array, heatmap_rn, heatmap_en,
                       pred_rn, conf_rn, pred_en, conf_en):
    """
    Four-panel figure:
      1. Original MRI
      2. ResNet50 Grad-CAM overlay  (with prediction label)
      3. EfficientNetB0 Grad-CAM overlay  (with prediction label)
      4. Attention difference map  (diverging: red=RN leads, blue=EN leads)
    """
    h, w = img_array.shape[:2]
    base = np.uint8(255 * np.clip(img_array, 0, 1))

    rn_resized = cv2.resize(heatmap_rn, (w, h))
    en_resized = cv2.resize(heatmap_en, (w, h))

    # Overlays
    rn_col  = np.uint8(255 * mpl_cm.jet(rn_resized)[:,:,:3])
    en_col  = np.uint8(255 * mpl_cm.jet(en_resized)[:,:,:3])
    rn_over = cv2.addWeighted(base, 0.55, rn_col, 0.45, 0)
    en_over = cv2.addWeighted(base, 0.55, en_col, 0.45, 0)

    # Difference map: positive = RN attends more, negative = EN attends more
    diff = rn_resized.astype(np.float32) - en_resized.astype(np.float32)
    diff_norm = diff / (np.abs(diff).max() + 1e-8)  # [-1, 1]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    fig.patch.set_facecolor(BG)

    panels = [
        (base,       "Original MRI",                 None),
        (rn_over,    f"ResNet50\n{pred_rn}  {conf_rn:.1f}%",    CLASS_HEX[CLASS_NAMES.index(pred_rn)]),
        (en_over,    f"EfficientNetB0\n{pred_en}  {conf_en:.1f}%", CLASS_HEX[CLASS_NAMES.index(pred_en)]),
        (diff_norm,  "Attention Difference\n← EN leads  |  RN leads →", None),
    ]

    for ax, (img, title, title_color) in zip(axes, panels):
        ax.set_facecolor(SURF)
        if title.startswith("Attention"):
            im = ax.imshow(img, cmap="RdBu_r", vmin=-1, vmax=1)
        else:
            ax.imshow(img)
        tc = title_color if title_color else "#8aa0b8"
        ax.set_title(title, color=tc, fontsize=8.5, pad=7, linespacing=1.5)
        ax.axis("off")

    # Colorbar for difference panel
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(cmap="RdBu_r",
                              norm=plt.Normalize(vmin=-1, vmax=1)),
        ax=axes[3], fraction=0.046, pad=0.04, orientation="vertical"
    )
    cbar.ax.tick_params(colors="#5a7a95", labelsize=7.5)
    cbar.set_ticks([-1, 0, 1])
    cbar.set_ticklabels(["EN", "=", "RN"], fontsize=7.5)
    cbar.outline.set_edgecolor("#1e3248")

    fig.tight_layout(rect=[0, 0, 1, 1])
    return fig

def chart_mc_uncertainty(all_preds, mean_pred, std_pred, pred_idx, n_iter):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor(BG)
    highlight = CLASS_HEX[pred_idx]
    # Violin
    ax.set_facecolor(SURF)
    data = [all_preds[:, i]*100 for i in range(4)]
    parts = ax.violinplot(data, positions=range(4), showmeans=True, showmedians=False, showextrema=True)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(highlight if i==pred_idx else "#1e3248")
        pc.set_alpha(0.75); pc.set_edgecolor(BG)
    for k in ("cbars","cmins","cmaxes"):
        if k in parts: parts[k].set_edgecolor("#3a5570"); parts[k].set_linewidth(1)
    if "cmeans" in parts: parts["cmeans"].set_edgecolor("#dde5f0"); parts["cmeans"].set_linewidth(2)
    rng = np.random.default_rng(42)
    for i in range(4):
        ax.scatter(i+rng.uniform(-0.08,0.08,n_iter), data[i], s=5,
                   color=highlight if i==pred_idx else "#253857", alpha=0.4, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASS_NAMES, color="#8aa0b8", fontsize=9)
    ax.set_ylabel("Softmax Probability (%)", color="#456078", fontsize=9)
    ax.set_title(f"Prediction Distribution  (N={n_iter} MC samples)", color="#dde5f0", fontsize=10, fontweight="600", pad=9)
    ax.set_ylim(-5,110); ax.tick_params(colors="#5a7a95")
    ax.grid(axis="y", color="#1e3248", linewidth=0.5)
    for sp in ax.spines.values(): sp.set_color("#1e3248")
    # Std bars
    ax2.set_facecolor(SURF)
    cols = [CLASS_HEX[i] if i==pred_idx else "#1e3248" for i in range(4)]
    bars = ax2.bar(CLASS_NAMES, std_pred*100, color=cols, edgecolor="none", width=0.52)
    for bar, val in zip(bars, std_pred*100):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1, f"{val:.2f}%",
                 ha="center", color="#8aa0b8", fontsize=8.5, fontweight="600", fontfamily="monospace")
    ax2.set_ylabel("Std Deviation (%)", color="#456078", fontsize=9)
    ax2.set_title("Epistemic Uncertainty per Class", color="#dde5f0", fontsize=10, fontweight="600", pad=9)
    ax2.set_xticklabels(CLASS_NAMES, color="#8aa0b8", fontsize=9)
    ax2.tick_params(colors="#5a7a95"); ax2.grid(axis="y", color="#1e3248", linewidth=0.5)
    ax2.spines[:].set_visible(False)
    fig.tight_layout(); return fig

def chart_class_distribution():
    fig, ax = dark_fig((8,4.2)); x = np.arange(4); w = 0.35
    b1 = ax.bar(x-w/2,[TRAIN_COUNTS[c] for c in CLASS_NAMES],width=w,color=CLASS_HEX,alpha=0.9,label="Training",edgecolor="none")
    b2 = ax.bar(x+w/2,[TEST_COUNTS[c] for c in CLASS_NAMES],width=w,color=CLASS_HEX,alpha=0.4,label="Testing",edgecolor="none")
    for b,v in zip(list(b1)+list(b2),[TRAIN_COUNTS[c] for c in CLASS_NAMES]+[TEST_COUNTS[c] for c in CLASS_NAMES]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+15, str(v),
                ha="center", color="#8aa0b8", fontsize=8.5, fontweight="600", fontfamily="monospace")
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES, color="#8aa0b8", fontsize=10)
    ax.set_ylabel("Images", color="#456078", fontsize=9.5)
    ax.set_title("Class Distribution — Training vs Testing", color="#dde5f0", fontsize=11.5, fontweight="600", pad=12)
    ax.legend(facecolor=SURF, edgecolor="#1e3248", labelcolor="#8aa0b8", fontsize=9)
    ax.grid(axis="y", color="#1e3248", linewidth=0.5)
    ax.set_ylim(0,max(TRAIN_COUNTS.values())*1.2); ax.spines[:].set_visible(False)
    fig.tight_layout(); return fig

def chart_pie():
    fig, axes = dark_fig_multi(1,2,(10,4.5))
    for ax, counts, title in [(axes[0],TRAIN_COUNTS,"Training Split"),(axes[1],TEST_COUNTS,"Testing Split")]:
        w,t,a = ax.pie([counts[c] for c in CLASS_NAMES], labels=CLASS_NAMES, colors=CLASS_HEX,
            autopct="%1.1f%%", startangle=140, pctdistance=0.75,
            textprops={"color":"#8aa0b8","fontsize":8.5}, wedgeprops={"linewidth":0,"edgecolor":BG})
        for x in a: x.set_color("#dde5f0"); x.set_fontweight("600"); x.set_fontsize(8.5)
        ax.set_title(title, color="#dde5f0", fontsize=11, fontweight="600")
    fig.tight_layout(); return fig

def chart_imbalance():
    fig, ax = dark_fig((7,3.5)); mx = max(TRAIN_COUNTS.values())
    bars = ax.bar(CLASS_NAMES,[TRAIN_COUNTS[c]/mx for c in CLASS_NAMES],color=CLASS_HEX,edgecolor="none",width=0.52)
    ax.axhline(1.0,color="#5a7a95",linestyle="--",linewidth=1,alpha=0.6,label="Max class")
    ax.axhline(0.8,color="#f59e0b",linestyle=":",linewidth=1,alpha=0.6,label="80% threshold")
    for b,c in zip(bars,CLASS_NAMES):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.015, f"{TRAIN_COUNTS[c]}",
                ha="center", color="#8aa0b8", fontsize=8.5, fontweight="600", fontfamily="monospace")
    ax.set_ylim(0,1.25); ax.set_ylabel("Ratio to largest class", color="#456078", fontsize=9.5)
    ax.set_title("Class Imbalance Analysis", color="#dde5f0", fontsize=11.5, fontweight="600", pad=12)
    ax.set_xticklabels(CLASS_NAMES, color="#8aa0b8", fontsize=10)
    ax.legend(facecolor=SURF, edgecolor="#1e3248", labelcolor="#8aa0b8", fontsize=9)
    ax.grid(axis="y", color="#1e3248", linewidth=0.5); ax.spines[:].set_visible(False)
    fig.tight_layout(); return fig

def chart_train_test_ratio():
    fig, ax = dark_fig((7,3))
    tr=sum(TRAIN_COUNTS.values()); te=sum(TEST_COUNTS.values()); tot=tr+te
    ax.barh(["Split"],[tr/tot*100],color="#4f8ef7",height=0.4,label=f"Training ({tr:,})",edgecolor="none")
    ax.barh(["Split"],[te/tot*100],left=[tr/tot*100],color="#f87171",height=0.4,label=f"Testing ({te:,})",edgecolor="none",alpha=0.85)
    ax.set_xlim(0,100); ax.set_xlabel("Percentage (%)", color="#456078", fontsize=9.5)
    ax.set_title(f"Train / Test Split  (Total: {tot:,} images)", color="#dde5f0", fontsize=11.5, fontweight="600", pad=12)
    ax.legend(facecolor=SURF, edgecolor="#1e3248", labelcolor="#8aa0b8", fontsize=9.5)
    ax.spines[:].set_visible(False)
    ax.text(tr/tot*100/2, 0, f"{tr/tot*100:.1f}%", ha="center", va="center", color="white", fontweight="700", fontfamily="monospace", fontsize=10.5)
    ax.text(tr/tot*100+te/tot*100/2, 0, f"{te/tot*100:.1f}%", ha="center", va="center", color="white", fontweight="700", fontfamily="monospace", fontsize=10.5)
    fig.tight_layout(); return fig

def chart_pixel_means(stats):
    fig, axes = dark_fig_multi(1,2,(10,4))
    names=list(stats.keys()); labels=[c.capitalize() if c!="notumor" else "No Tumor" for c in names]
    colors=[CLASS_HEX[CLASS_KEYS.index(c)] for c in names]
    means=[stats[c]["mean"] for c in names]; stds=[stats[c]["std"] for c in names]
    bars=axes[0].bar(labels,means,color=colors,edgecolor="none",width=0.52,yerr=stds,capsize=4,error_kw={"ecolor":"#5a7a95","elinewidth":1})
    for b,m in zip(bars,means): axes[0].text(b.get_x()+b.get_width()/2,b.get_height()+0.006,f"{m:.3f}",ha="center",color="#8aa0b8",fontsize=8.5,fontweight="600",fontfamily="monospace")
    axes[0].set_ylabel("Mean Pixel Intensity",color="#456078",fontsize=9.5); axes[0].set_title("Mean ± Std Dev",color="#dde5f0",fontsize=10.5,fontweight="600")
    axes[0].set_xticklabels(labels,color="#8aa0b8",fontsize=9.5); axes[0].grid(axis="y",color="#1e3248",linewidth=0.5); axes[0].spines[:].set_visible(False)
    bars2=axes[1].bar(labels,stds,color=colors,edgecolor="none",width=0.52,alpha=0.85)
    for b,s in zip(bars2,stds): axes[1].text(b.get_x()+b.get_width()/2,b.get_height()+0.002,f"{s:.3f}",ha="center",color="#8aa0b8",fontsize=8.5,fontweight="600",fontfamily="monospace")
    axes[1].set_ylabel("Std Deviation",color="#456078",fontsize=9.5); axes[1].set_title("Pixel Std Dev per Class",color="#dde5f0",fontsize=10.5,fontweight="600")
    axes[1].set_xticklabels(labels,color="#8aa0b8",fontsize=9.5); axes[1].grid(axis="y",color="#1e3248",linewidth=0.5); axes[1].spines[:].set_visible(False)
    fig.tight_layout(); return fig

def chart_pixel_histogram(stats):
    fig, axes = dark_fig_multi(2,2,(11,7))
    for ax,(cls,data) in zip(axes.flat,stats.items()):
        label=cls.capitalize() if cls!="notumor" else "No Tumor"; col=CLASS_HEX[CLASS_KEYS.index(cls)]
        counts,edges=data["hist"]; centers=(edges[:-1]+edges[1:])/2
        ax.bar(centers,counts,width=(edges[1]-edges[0])*0.9,color=col,alpha=0.7,edgecolor="none")
        ax.axvline(data["mean"],color="#dde5f0",linewidth=1.5,linestyle="--",label=f"Mean={data['mean']:.3f}")
        ax.set_title(label,color=col,fontsize=10.5,fontweight="600")
        ax.set_xlabel("Pixel Intensity",color="#456078",fontsize=9); ax.set_ylabel("Frequency",color="#456078",fontsize=9)
        ax.legend(facecolor=SURF,edgecolor="#1e3248",labelcolor="#8aa0b8",fontsize=8); ax.grid(axis="y",color="#1e3248",linewidth=0.4); ax.spines[:].set_visible(False)
    fig.suptitle("Pixel Intensity Distribution per Class",color="#dde5f0",fontsize=12.5,fontweight="600",y=1.01); fig.tight_layout(); return fig

def chart_pixel_overlay(stats):
    fig, ax = dark_fig((8,4.2))
    for cls,data in stats.items():
        label=cls.capitalize() if cls!="notumor" else "No Tumor"; col=CLASS_HEX[CLASS_KEYS.index(cls)]
        counts,edges=data["hist"]; centers=(edges[:-1]+edges[1:])/2; cn=counts/counts.max()
        ax.plot(centers,cn,color=col,linewidth=2,label=label,alpha=0.85)
        ax.fill_between(centers,cn,alpha=0.07,color=col)
    ax.set_xlabel("Pixel Intensity",color="#456078",fontsize=9.5); ax.set_ylabel("Normalised Frequency",color="#456078",fontsize=9.5)
    ax.set_title("Pixel Intensity Overlay — All Classes",color="#dde5f0",fontsize=11.5,fontweight="600",pad=12)
    ax.legend(facecolor=SURF,edgecolor="#1e3248",labelcolor="#8aa0b8",fontsize=9.5); ax.grid(color="#1e3248",linewidth=0.4); ax.spines[:].set_visible(False); fig.tight_layout(); return fig

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 NeuroScan AI")
    st.markdown("---")
    st.markdown("### Model")
    model_choice = st.selectbox("Select model", list(MODEL_PATHS.keys()), index=0,
        help="Ensemble combines ResNet50 + EfficientNetB0 for best accuracy.")
    st.markdown("---")
    st.markdown("### Settings")
    show_gradcam  = st.checkbox("Show Grad-CAM", value=True)
    gradcam_alpha = st.slider("Heatmap opacity", 0.2, 0.8, 0.45, 0.05,
                              disabled=not show_gradcam)
    st.markdown("---")
    st.markdown("### 🎲 MC Dropout")
    show_mc = st.checkbox("Enable uncertainty estimation", value=False,
        help="Runs N stochastic forward passes with dropout active to measure epistemic uncertainty. Only available for single models.")
    mc_n_iter = st.select_slider("Samples (N)", options=[20, 50, 100], value=50,
        disabled=not show_mc)
    if show_mc:
        st.markdown(f"<div style='font-size:0.78rem;color:#3a5570;margin-top:0.2rem'>⏱ ~{mc_n_iter*0.15:.0f}s on CPU per scan</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Dataset Path")
    auto_root    = find_dataset_root()
    dataset_root = st.text_input("Root folder", value=auto_root or "",
        placeholder="/content  or  C:/dataset",
        help="Folder containing Training/ and Testing/ subdirectories")
    if dataset_root and os.path.exists(os.path.join(dataset_root,"Training")):
        st.markdown("<div style='font-size:0.8rem;color:#10b981;padding:0.3rem 0'>✓ Dataset found</div>", unsafe_allow_html=True)
    elif dataset_root:
        st.markdown("<div style='font-size:0.8rem;color:#ef4444;padding:0.3rem 0'>✗ Training/ not found</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""<div style='font-size:0.78rem;color:#2a4060;line-height:1.7'>
        🔴 Glioma &nbsp; 🟠 Meningioma<br>🟣 Pituitary &nbsp; 🟢 No Tumor<br><br>
        <span style='color:#1e3248;font-size:0.74rem'>FYP2 · Multimedia University<br>
        Muhammad Iz'aan Khan · 241UC2415K</span></div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-badge">FYP2 · Deep Learning · Brain Tumour Classification</div>
  <div class="hero-title">Neuro<span>Scan</span> AI</div>
  <div class="hero-sub">Multi-class MRI classification using ResNet50 &amp; EfficientNetB0
      with Grad-CAM explainability and MC Dropout uncertainty quantification</div>
</div>
""", unsafe_allow_html=True)

tab_clf, tab_eda = st.tabs(["🔍  Classifier", "📊  Data Analysis"])

# ═══════════════════════════════════════════════
# TAB 1 — CLASSIFIER
# ═══════════════════════════════════════════════
with tab_clf:
    is_ensemble = model_choice == "Ensemble 🔗 (Best Accuracy)"
    is_dsff_net = is_dsff(model_choice)
    model_path  = MODEL_PATHS[model_choice]
    model       = None if is_ensemble else load_model(model_path)

    # ── Status bar ────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if is_ensemble:
            st.markdown("""<div class="card"><div class="card-label">Status</div>
                <div class="card-value" style="font-size:1rem;color:#4f8ef7">⚡ Ensemble</div>
                <div class="card-sub">ResNet50 + EfficientNetB0</div></div>""", unsafe_allow_html=True)
        else:
            ok = model is not None
            col = "#10b981" if ok else "#ef4444"
            st.markdown(f"""<div class="card"><div class="card-label">Status</div>
                <div class="card-value" style="font-size:1rem;color:{col}">{"✓ Loaded" if ok else "✗ Not found"}</div>
                <div class="card-sub">{model_choice}</div></div>""", unsafe_allow_html=True)
    with c2:
        pc = "2 models" if is_ensemble else (f"{model.count_params()/1e6:.1f}M" if model else "—")
        st.markdown(f"""<div class="card"><div class="card-label">{"Models" if is_ensemble else "Parameters"}</div>
            <div class="card-value">{pc}</div>
            <div class="card-sub">{"Weighted average" if is_ensemble else "Trainable weights"}</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="card"><div class="card-label">Classes</div>
            <div class="card-value">4</div>
            <div class="card-sub">Glioma · Meningioma · Pituitary · None</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown("""<div class="card"><div class="card-label">Input Size</div>
            <div class="card-value">224 × 224</div>
            <div class="card-sub">RGB · Architecture-specific preprocessing</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Upload + Results ──────────────────────────────────────────────
    col_up, col_res = st.columns([1, 1.6], gap="large")

    with col_up:
        st.markdown('<div class="sec-head">Upload MRI Scan</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("MRI", type=["jpg","jpeg","png"], label_visibility="collapsed")
        if uploaded:
            img_pil = Image.open(uploaded).convert("RGB")
            st.image(img_pil, caption="Uploaded scan", use_container_width=True)
        else:
            st.markdown("""<div class="upload-empty">
                <div class="upload-icon">🧠</div>
                <div class="upload-text">Drop a brain MRI here<br>(.jpg or .png)</div>
            </div>""", unsafe_allow_html=True)
            st.markdown("""<div class="info-box">Use <strong>Ensemble</strong> for best accuracy. Use
                <strong>ResNet50</strong> or <strong>EfficientNetB0</strong> to enable MC Dropout uncertainty.</div>""",
                unsafe_allow_html=True)

    with col_res:
        st.markdown('<div class="sec-head">Results</div>', unsafe_allow_html=True)
        if uploaded:
            can_predict = is_ensemble or (model is not None)
            if can_predict:
                with st.spinner("Analysing scan…"):
                    if is_ensemble:
                        preds, pred_idx, img_array, used_models = run_ensemble_inference(img_pil)
                    elif is_dsff_net:
                        preds, pred_idx, img_array = run_dsff_inference(img_pil, model)
                        used_models = []
                    else:
                        preds, pred_idx, img_array = run_inference(img_pil, model, model_choice)
                        used_models = []
                if preds is None:
                    st.markdown('<div class="warn-box">⚠ No model files found. Place the .keras files in the app folder.</div>', unsafe_allow_html=True)
                else:
                    pred_class = CLASS_NAMES[pred_idx]
                    confidence = preds[pred_idx]*100
                    tag_cls    = CLASS_TAG[pred_class]
                    dsff_line  = ("<br><span style='font-size:0.78rem;color:#a78bfa'>DSFF-Net · Dual-Stream Feature Fusion · Channel Attention Gate</span>") if is_dsff_net else ""
                    ens_line   = (f"<br><span style='font-size:0.78rem;color:#456078'>"
                                  f"Ensemble: {' + '.join(used_models)}</span>") if used_models else ""
                    st.markdown(f"""<div class="result-card">
                        <div class="result-label">Classification</div>
                        <div class="tag {tag_cls}">{pred_class.upper()}</div>
                        <div class="result-class">{pred_class}</div>
                        <div class="result-conf">Confidence: {confidence:.1f}%</div>
                        {dsff_line}{ens_line}
                        <div class="result-desc">{CLASS_DESCS[pred_class]}</div>
                    </div>""", unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown('<div class="sec-head">Class Probabilities</div>', unsafe_allow_html=True)
                    cf = chart_confidence_fig(preds, pred_idx)
                    st.pyplot(cf, use_container_width=True); plt.close(cf)

                    # Compact probability bars
                    for name, prob in zip(CLASS_NAMES, preds):
                        c = CLASS_COLORS[name]; pct = prob*100
                        st.markdown(f"""<div class="prob-row">
                            <div class="prob-label">{name}</div>
                            <div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%;background:{c}"></div></div>
                            <div class="prob-pct">{pct:.1f}%</div>
                        </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="warn-box">Model file <code>{model_path}</code> not found. Place it in the app folder.</div>', unsafe_allow_html=True)
        else:
            st.markdown("""<div class="result-empty">
                <div class="result-empty-icon">📊</div>
                <div class="result-empty-text">Awaiting MRI upload…</div>
            </div>""", unsafe_allow_html=True)

    # ── Grad-CAM ─────────────────────────────────────────────────────
    if uploaded and "preds" in dir() and preds is not None and show_gradcam:
        st.markdown("---")
        st.markdown('<div class="sec-head">Grad-CAM — Explainability</div>', unsafe_allow_html=True)
        if is_dsff_net:
            if model:
                with st.spinner("Generating Grad-CAM (ResNet50 branch of DSFF-Net)…"):
                    heatmap = make_dsff_gradcam(model, img_pil, pred_idx)
                if heatmap is not None:
                    st.markdown(f'<div class="info-box">Grad-CAM via the ResNet50 branch of DSFF-Net. Warm colours show regions that drove the <strong>{CLASS_NAMES[pred_idx]}</strong> prediction through the channel-attended feature fusion.</div>', unsafe_allow_html=True)
                    gcf = chart_gradcam_fig(img_array, heatmap,
                          title=f"DSFF-Net (ResNet50 branch) · {CLASS_NAMES[pred_idx]} ({preds[pred_idx]*100:.1f}%)")
                    st.pyplot(gcf, use_container_width=True); plt.close(gcf)
                    ov  = Image.fromarray(overlay_gradcam(img_array, heatmap, alpha=gradcam_alpha))
                    buf = io.BytesIO(); ov.save(buf, format="PNG")
                    st.download_button("⬇  Download Grad-CAM overlay", data=buf.getvalue(),
                        file_name=f"dsff_gradcam_{CLASS_NAMES[pred_idx].lower().replace(' ','_')}.png", mime="image/png")
                else:
                    st.warning("Grad-CAM failed for DSFF-Net. The resnet50_stream layer may not be accessible in the saved model.")
        else:
            gcam_key = ("ResNet50 (Final)" if is_ensemble and os.path.exists(MODEL_PATHS["ResNet50 (Final)"])
                        else (None if is_ensemble else model_choice))
            gcam_model = (load_model(MODEL_PATHS[gcam_key]) if gcam_key else None) if is_ensemble else model
            conv_layer = CONV_LAYERS.get(gcam_key or model_choice, "conv5_block3_out")
            if gcam_model:
                prep_batch = np.expand_dims(preprocess_pil(img_pil, gcam_key or model_choice), 0)
                with st.spinner("Generating Grad-CAM…"):
                    heatmap = make_gradcam_heatmap(prep_batch, gcam_model, conv_layer, pred_index=pred_idx)
                if heatmap is not None:
                    st.markdown(f'<div class="info-box">Warm colours show regions that most influenced the <strong>{CLASS_NAMES[pred_idx]}</strong> prediction.</div>', unsafe_allow_html=True)
                    gcf = chart_gradcam_fig(img_array, heatmap,
                          title=f"{gcam_key or model_choice}  ·  {CLASS_NAMES[pred_idx]}  ({preds[pred_idx]*100:.1f}%)")
                    st.pyplot(gcf, use_container_width=True); plt.close(gcf)
                    ov  = Image.fromarray(overlay_gradcam(img_array, heatmap, alpha=gradcam_alpha))
                    buf = io.BytesIO(); ov.save(buf, format="PNG")
                    st.download_button("⬇  Download Grad-CAM overlay", data=buf.getvalue(),
                        file_name=f"gradcam_{pred_class.lower().replace(' ','_')}.png", mime="image/png")
                else:
                    st.warning(f"Grad-CAM failed for layer `{conv_layer}`.")
            else:
                st.markdown('<div class="warn-box">Grad-CAM requires ResNet50_Final.keras in the app folder.</div>', unsafe_allow_html=True)

    # ── MC Dropout ───────────────────────────────────────────────────
    if uploaded and "preds" in dir() and preds is not None and show_mc:
        st.markdown("---")
        st.markdown('<div class="sec-head">🎲 MC Dropout — Epistemic Uncertainty</div>', unsafe_allow_html=True)
        if is_ensemble:
            st.markdown('<div class="warn-box">MC Dropout is not available in Ensemble mode. Select ResNet50, EfficientNetB0, or DSFF-Net to enable it.</div>', unsafe_allow_html=True)
        elif model is None:
            st.markdown('<div class="warn-box">Model not loaded.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="info-box">Running <strong>{mc_n_iter} stochastic forward passes</strong> with dropout active. This measures <em>epistemic uncertainty</em> — how stable the main prediction is under perturbation. <strong>The classification above is the result to use.</strong> MC Dropout is a confidence flag only — it does not replace the main prediction.</div>', unsafe_allow_html=True)
            with st.spinner(f"Running {mc_n_iter} MC samples…"):
                if is_dsff_net:
                    mc_mean, mc_std, mc_all, mc_entropy = mc_predict_dsff(img_pil, model, n_iter=mc_n_iter)
                else:
                    mc_mean, mc_std, mc_all, mc_entropy = mc_predict(img_pil, model, model_choice, n_iter=mc_n_iter)

            # Consistency: how many passes agree with the MAIN prediction (pred_idx from TTA)
            n_agree     = int(np.sum(np.argmax(mc_all, axis=1) == pred_idx))
            consist_pct = n_agree / mc_n_iter * 100

            unc_level, unc_css, unc_label, unc_note = get_uncertainty_level(mc_entropy)
            border_col = {"Low":"#10b981","Moderate":"#f59e0b","High":"#ef4444"}[unc_level]

            # Metric cards — no separate "MC Prediction", just uncertainty stats
            mc1, mc2, mc3, mc4 = st.columns(4)
            consist_col = "#10b981" if consist_pct >= 80 else "#f59e0b" if consist_pct >= 50 else "#ef4444"
            for col, label, val, val_color, sub in [
                (mc1, "Consistency",     f"{n_agree}/{mc_n_iter} passes",  consist_col,  f"{consist_pct:.0f}% agree with main prediction"),
                (mc2, "Mean Confidence", f"{mc_mean[pred_idx]*100:.1f}%",  "#dde5f0",    "avg probability for predicted class"),
                (mc3, "Pred. Entropy",   f"{mc_entropy:.3f}",              "#dde5f0",    "normalised [0 = certain → 1 = random]"),
                (mc4, "Top-Class σ",     f"{mc_std[pred_idx]*100:.2f}%",   "#dde5f0",    "std dev of predicted class across passes"),
            ]:
                col.markdown(f"""<div class="card"><div class="card-label">{label}</div>
                    <div class="card-value" style="font-size:1.1rem;color:{val_color}">{val}</div>
                    <div class="card-sub">{sub}</div></div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f'<div class="{unc_css}">{unc_label}</div>', unsafe_allow_html=True)
            st.markdown(f"""<div style="border-left:3px solid {border_col};background:rgba(13,20,33,0.6);
                border-radius:0 8px 8px 0;padding:0.85rem 1.1rem;margin:0.5rem 0 1.2rem 0;
                font-size:0.87rem;color:#7090aa;line-height:1.65;">{unc_note}</div>""",
                unsafe_allow_html=True)

            mcf = chart_mc_uncertainty(mc_all, mc_mean, mc_std, pred_idx, mc_n_iter)
            st.pyplot(mcf, use_container_width=True); plt.close(mcf)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="sec-head">Per-Class MC Breakdown</div>', unsafe_allow_html=True)
            for i, name in enumerate(CLASS_NAMES):
                c   = CLASS_COLORS[name]; mu = mc_mean[i]*100; sig = mc_std[i]*100
                lo  = max(0, mu - 1.96*sig); hi = min(100, mu + 1.96*sig)
                bold = "font-weight:600;" if i == pred_idx else ""
                st.markdown(f"""<div class="prob-row" style="{bold}">
                    <div class="prob-label" style="color:{c}">{name}</div>
                    <div class="prob-track" style="position:relative;height:8px">
                        <div style="position:absolute;left:{lo:.1f}%;width:{max(hi-lo,1):.1f}%;background:{c};opacity:0.2;height:8px;border-radius:4px"></div>
                        <div style="position:absolute;left:calc({mu:.1f}% - 2px);width:4px;background:{c};height:8px;border-radius:2px"></div>
                    </div>
                    <div class="prob-pct" style="width:160px;font-size:0.78rem">μ={mu:.1f}%  σ={sig:.2f}%</div>
                </div>""", unsafe_allow_html=True)
            st.markdown(f'<div style="font-size:0.75rem;color:#2a4060;margin-top:0.5rem">Highlighted class = main prediction. Bars show 95% CI (μ ± 1.96σ). N={mc_n_iter} samples. Gal &amp; Ghahramani, ICML 2016.</div>', unsafe_allow_html=True)

    # ── Dual Grad-CAM Comparison ──────────────────────────────────────
    if uploaded and "preds" in dir() and preds is not None:
        rn_path = MODEL_PATHS["ResNet50 (Final)"]
        en_path = MODEL_PATHS["EfficientNetB0 (Final)"]
        if os.path.exists(rn_path) and os.path.exists(en_path):
            st.markdown("---")
            with st.expander("🧠 Dual Grad-CAM — Model Attention Comparison", expanded=False):
                st.markdown('<div class="sec-head">How Each Model Sees This Scan</div>', unsafe_allow_html=True)
                st.markdown("""<div class="info-box">Grad-CAM heatmaps from both models on the same scan.
                    The <strong>Attention Difference</strong> panel reveals where each model focuses exclusively —
                    the architectural basis for why the ensemble outperforms either model alone.
                    Red regions = ResNet50 attends more here. Blue = EfficientNetB0 attends more.</div>""",
                    unsafe_allow_html=True)

                rn_model = load_model(rn_path)
                en_model = load_model(en_path)

                if rn_model and en_model:
                    with st.spinner("Generating dual Grad-CAM…"):
                        rn_batch = np.expand_dims(preprocess_pil(img_pil, "ResNet50 (Final)"), 0)
                        en_batch = np.expand_dims(preprocess_pil(img_pil, "EfficientNetB0 (Final)"), 0)

                        rn_preds_d = rn_model.predict(rn_batch, verbose=0)[0]
                        en_preds_d = en_model.predict(en_batch, verbose=0)[0]
                        rn_pred_idx_d = int(np.argmax(rn_preds_d))
                        en_pred_idx_d = int(np.argmax(en_preds_d))

                        hm_rn = make_gradcam_heatmap(rn_batch, rn_model, "conv5_block3_out",
                                                     pred_index=rn_pred_idx_d)
                        hm_en = make_gradcam_heatmap(en_batch, en_model, "top_activation",
                                                     pred_index=en_pred_idx_d)

                    if hm_rn is not None and hm_en is not None:
                        # Agreement score
                        agr_r, agr_level, agr_note = compute_attention_agreement(hm_rn, hm_en)

                        # Metric row
                        ag1, ag2, ag3, ag4 = st.columns(4)
                        with ag1:
                            rn_c = CLASS_COLORS[CLASS_NAMES[rn_pred_idx_d]]
                            st.markdown(f"""<div class="card"><div class="card-label">ResNet50 Predicts</div>
                                <div class="card-value" style="font-size:1rem;color:{rn_c}">{CLASS_NAMES[rn_pred_idx_d]}</div>
                                <div class="card-sub">{rn_preds_d[rn_pred_idx_d]*100:.1f}% confidence</div></div>""",
                                unsafe_allow_html=True)
                        with ag2:
                            en_c = CLASS_COLORS[CLASS_NAMES[en_pred_idx_d]]
                            st.markdown(f"""<div class="card"><div class="card-label">EfficientNetB0 Predicts</div>
                                <div class="card-value" style="font-size:1rem;color:{en_c}">{CLASS_NAMES[en_pred_idx_d]}</div>
                                <div class="card-sub">{en_preds_d[en_pred_idx_d]*100:.1f}% confidence</div></div>""",
                                unsafe_allow_html=True)
                        with ag3:
                            agreement_col = ("#10b981" if agr_level=="High"
                                            else "#f59e0b" if agr_level=="Moderate" else "#4f8ef7")
                            st.markdown(f"""<div class="card"><div class="card-label">Attention Agreement</div>
                                <div class="card-value" style="color:{agreement_col}">r = {agr_r:.2f}</div>
                                <div class="card-sub">{agr_level} spatial correlation</div></div>""",
                                unsafe_allow_html=True)
                        with ag4:
                            models_agree = CLASS_NAMES[rn_pred_idx_d] == CLASS_NAMES[en_pred_idx_d]
                            agree_col  = "#10b981" if models_agree else "#f59e0b"
                            agree_text = "Agree ✓" if models_agree else "Disagree"
                            st.markdown(f"""<div class="card"><div class="card-label">Prediction Consensus</div>
                                <div class="card-value" style="font-size:1rem;color:{agree_col}">{agree_text}</div>
                                <div class="card-sub">{"Same class" if models_agree else "Different class"}</div></div>""",
                                unsafe_allow_html=True)

                        st.markdown("<br>", unsafe_allow_html=True)

                        # Main 4-panel chart
                        dual_fig = chart_dual_gradcam(
                            img_array, hm_rn, hm_en,
                            CLASS_NAMES[rn_pred_idx_d], rn_preds_d[rn_pred_idx_d]*100,
                            CLASS_NAMES[en_pred_idx_d], en_preds_d[en_pred_idx_d]*100
                        )
                        st.pyplot(dual_fig, use_container_width=True)
                        plt.close(dual_fig)

                        # Interpretation note
                        st.markdown(f"""<div style="border-left:3px solid {agreement_col};
                            background:rgba(13,20,33,0.6);border-radius:0 8px 8px 0;
                            padding:0.85rem 1.1rem;margin:1rem 0;font-size:0.87rem;
                            color:#7090aa;line-height:1.65;">{agr_note}</div>""",
                            unsafe_allow_html=True)

                        # Side-by-side per-class confidence comparison
                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown('<div class="sec-head">Per-Class Confidence — Both Models</div>', unsafe_allow_html=True)
                        for i, name in enumerate(CLASS_NAMES):
                            c    = CLASS_COLORS[name]
                            rn_p = rn_preds_d[i] * 100
                            en_p = en_preds_d[i] * 100
                            st.markdown(f"""<div style="margin-bottom:0.6rem">
                                <div style="font-size:0.8rem;color:{c};font-weight:600;margin-bottom:0.25rem">{name}</div>
                                <div style="display:flex;align-items:center;gap:0.8rem;margin-bottom:0.15rem">
                                    <div style="width:110px;font-size:0.74rem;color:#456078">ResNet50</div>
                                    <div class="prob-track" style="flex:1"><div class="prob-fill" style="width:{rn_p:.1f}%;background:{c};opacity:0.9"></div></div>
                                    <div class="prob-pct">{rn_p:.1f}%</div>
                                </div>
                                <div style="display:flex;align-items:center;gap:0.8rem">
                                    <div style="width:110px;font-size:0.74rem;color:#456078">EfficientNetB0</div>
                                    <div class="prob-track" style="flex:1"><div class="prob-fill" style="width:{en_p:.1f}%;background:{c};opacity:0.5"></div></div>
                                    <div class="prob-pct">{en_p:.1f}%</div>
                                </div>
                            </div>""", unsafe_allow_html=True)
                        st.markdown('<div style="font-size:0.74rem;color:#2a4060;margin-top:0.4rem">Solid = ResNet50 · Faded = EfficientNetB0</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="warn-box">Grad-CAM generation failed for one or both models.</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="warn-box">Both model files needed for dual Grad-CAM.</div>', unsafe_allow_html=True)

    # ── Multi-model comparison ────────────────────────────────────────
    if uploaded:
        st.markdown("---")
        with st.expander("🔬 Run All Models — Side-by-side", expanded=False):
            st.markdown('<div class="sec-head">Multi-Model Comparison</div>', unsafe_allow_html=True)
            st.markdown('<div class="info-box">Single-pass mode (no TTA) — scores may differ slightly from the main prediction above, which uses 5-view Test Time Augmentation.</div>', unsafe_allow_html=True)
            compare_keys = [k for k in MODEL_PATHS
                             if k not in ("Ensemble 🔗 (Best Accuracy)", "DSFF-Net 🧠 (Custom Model)")]
            cc = st.columns(len(compare_keys))
            for col, k in zip(cc, compare_keys):
                with col:
                    st.markdown(f"**{k}**")
                    m = load_model(MODEL_PATHS[k])
                    if m:
                        p, pi, lat_ms = timed_inference(img_pil, m, k)
                        pc = CLASS_NAMES[pi]; ck = CLASS_TAG[pc]
                        sz = os.path.getsize(MODEL_PATHS[k])/(1024*1024) if os.path.exists(MODEL_PATHS[k]) else 0
                        st.markdown(f"""<div class="card" style="text-align:center">
                            <div class="tag {ck}" style="margin-bottom:0.5rem">{pc}</div>
                            <div class="card-value">{p[pi]*100:.1f}%</div>
                            <div class="card-sub" style="margin-top:0.5rem;border-top:1px solid #1e3248;padding-top:0.5rem">
                                ⏱ {lat_ms:.0f} ms &nbsp;|&nbsp; 💾 {sz:.0f} MB &nbsp;|&nbsp; ⚙ {m.count_params()/1e6:.1f}M
                            </div></div>""", unsafe_allow_html=True)
                        for name, prob in zip(CLASS_NAMES, p):
                            c = CLASS_COLORS[name]
                            st.markdown(f"""<div class="prob-row" style="margin-top:0.3rem">
                                <div class="prob-label" style="font-size:0.75rem">{name}</div>
                                <div class="prob-track"><div class="prob-fill" style="width:{prob*100:.1f}%;background:{c}"></div></div>
                                <div class="prob-pct" style="font-size:0.74rem">{prob*100:.0f}%</div>
                            </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="warn-box" style="font-size:0.8rem">⚠ {MODEL_PATHS[k]} not found.</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# TAB 2 — EDA
# ═══════════════════════════════════════════════
with tab_eda:
    st.markdown('<div class="sec-head">Exploratory Data Analysis — Masoud Nickparvar Brain Tumour MRI Dataset</div>', unsafe_allow_html=True)
    eda_tabs = st.tabs(["📋  Overview", "📊  Distribution", "🖼️  Sample Images", "🔬  Pixel Analysis", "🏥  Tumour Atlas", "📈  Model Performance"])

    with eda_tabs[0]:
        tr=sum(TRAIN_COUNTS.values()); te=sum(TEST_COUNTS.values()); total=tr+te
        cols = st.columns(5)
        for col, label, val, sub in zip(cols,
            ["Total Images","Training","Testing","Classes","Input Size"],
            [f"{total:,}",f"{tr:,}",f"{te:,}","4","224 × 224"],
            ["entire dataset","81.3% of data","18.7% of data","tumour types","px · RGB"]):
            col.markdown(f"""<div class="card" style="text-align:center">
                <div class="card-label">{label}</div>
                <div class="card-value">{val}</div>
                <div class="card-sub">{sub}</div></div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1.5], gap="large")
        with c1:
            rows = ""
            for name in CLASS_NAMES:
                trc=TRAIN_COUNTS[name]; tec=TEST_COUNTS[name]; tot_=trc+tec; pct=tot_/total*100; col=CLASS_COLORS[name]
                rows += f"<tr style='border-bottom:1px solid #111d2e'><td style='padding:0.4rem 0.6rem'><span style='color:{col};font-weight:600'>{name}</span></td><td style='text-align:right;font-family:JetBrains Mono,monospace;font-size:0.82rem'>{trc}</td><td style='text-align:right;font-family:JetBrains Mono,monospace;font-size:0.82rem'>{tec}</td><td style='text-align:right;font-family:JetBrains Mono,monospace;font-size:0.82rem'>{tot_}</td><td style='text-align:right;font-family:JetBrains Mono,monospace;font-size:0.82rem'>{pct:.1f}%</td></tr>"
            st.markdown(f"""<div class="eda-card"><table style="width:100%;border-collapse:collapse;font-size:0.86rem;color:#8aa0b8">
              <thead><tr style="color:#456078;font-size:0.72rem;border-bottom:1px solid #1e3248;letter-spacing:0.05em">
                <th style="text-align:left;padding:0.4rem 0.6rem">CLASS</th><th style="text-align:right">TRAIN</th>
                <th style="text-align:right">TEST</th><th style="text-align:right">TOTAL</th><th style="text-align:right">SHARE</th>
              </tr></thead><tbody>{rows}</tbody></table></div>""", unsafe_allow_html=True)
        with c2:
            f = chart_train_test_ratio(); st.pyplot(f, use_container_width=True); plt.close(f)
        st.markdown('<div class="info-box"><strong>Dataset:</strong> Masoud Nickparvar Brain Tumour MRI Dataset (Kaggle, 2021) — 7,023 labelled T1-weighted MRI scans across four tumour classes.</div>', unsafe_allow_html=True)

    with eda_tabs[1]:
        f = chart_class_distribution(); st.pyplot(f, use_container_width=True); plt.close(f)
        st.markdown("<br>", unsafe_allow_html=True)
        d1, d2 = st.columns(2, gap="large")
        with d1:
            st.markdown("#### Proportional Split")
            f = chart_pie(); st.pyplot(f, use_container_width=True); plt.close(f)
        with d2:
            st.markdown("#### Class Imbalance")
            f = chart_imbalance(); st.pyplot(f, use_container_width=True); plt.close(f)
            st.markdown('<div class="info-box">Mild imbalance addressed during training with class weights and Focal Loss (γ=2.0).</div>', unsafe_allow_html=True)

    with eda_tabs[2]:
        st.markdown("### Representative MRI Samples")
        ds_ok = dataset_root and os.path.exists(os.path.join(dataset_root,"Training"))
        if not ds_ok:
            st.markdown('<div class="warn-box">Set the dataset path in the sidebar to load sample images.</div>', unsafe_allow_html=True)
        else:
            with st.spinner("Loading samples…"):
                samples = load_sample_images(dataset_root, n_per_class=6)
            for name, key in zip(CLASS_NAMES, CLASS_KEYS):
                if key not in samples: continue
                col = CLASS_COLORS[name]
                st.markdown(f"""<div style="font-size:0.76rem;font-weight:600;color:{col};letter-spacing:0.08em;
                    text-transform:uppercase;margin:1.3rem 0 0.6rem;border-left:3px solid {col};padding-left:0.75rem">{name}</div>""",
                    unsafe_allow_html=True)
                ic = st.columns(len(samples[key]))
                for c, arr in zip(ic, samples[key]): c.image(arr, use_container_width=True)
            st.markdown('<div class="info-box">Random samples from the Training set. Notice the visual similarity between Meningioma and No Tumor — the primary source of confusion for the model.</div>', unsafe_allow_html=True)

    with eda_tabs[3]:
        st.markdown("### Pixel Intensity Analysis")
        ds_ok = dataset_root and os.path.exists(os.path.join(dataset_root,"Training"))
        if not ds_ok:
            st.markdown('<div class="warn-box">Set the dataset path in the sidebar to enable pixel analysis.</div>', unsafe_allow_html=True)
        else:
            with st.spinner("Computing pixel statistics…"):
                pstats = compute_pixel_stats(dataset_root, n_sample=150)
            if pstats:
                pa1, pa2 = st.columns(2, gap="large")
                with pa1:
                    st.markdown("#### Mean & Std Deviation")
                    f = chart_pixel_means(pstats); st.pyplot(f, use_container_width=True); plt.close(f)
                with pa2:
                    st.markdown("#### Distribution Overlay")
                    f = chart_pixel_overlay(pstats); st.pyplot(f, use_container_width=True); plt.close(f)
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Per-Class Histogram")
                f = chart_pixel_histogram(pstats); st.pyplot(f, use_container_width=True); plt.close(f)

    with eda_tabs[4]:
        st.markdown("### Tumour Atlas — Clinical Reference")
        st.markdown('<div class="info-box">Clinical information about each tumour class. For academic reference only — not a substitute for professional medical advice.</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        for name, key in zip(CLASS_NAMES, CLASS_KEYS):
            col = CLASS_COLORS[name]; facts = CLASS_FACTS[name]
            fact_html = "".join([
                f"<span style='display:inline-block;background:#111d2e;border:1px solid #1e3248;"
                f"border-radius:7px;padding:0.3rem 0.8rem;margin:0.25rem 0.25rem 0 0;font-size:0.78rem;"
                f"color:#6080a0'><span style='color:#456078'>{k}: </span>{v}</span>"
                for k, v in facts.items()])
            st.markdown(f"""<div style="background:#152030;border:1px solid #1e3248;border-left:4px solid {col};
                border-radius:0 12px 12px 0;padding:1.4rem 1.8rem;margin-bottom:1rem">
                <div style="font-size:1rem;font-weight:700;color:{col};margin-bottom:0.5rem">{name}</div>
                <div style="font-size:0.87rem;color:#6080a0;line-height:1.7;margin-bottom:0.8rem">{CLASS_DESCS[name]}</div>
                {fact_html}</div>""", unsafe_allow_html=True)
        st.markdown('<div class="warn-box">⚠ For academic and research purposes only. Do not use for medical diagnosis.</div>', unsafe_allow_html=True)

    with eda_tabs[5]:
        st.markdown("### Model Performance & Statistical Analysis")
        st.markdown('<div class="info-box">Performance computed on a 1,600-image balanced test set (400 per class). Statistical significance test run on a 200-image stratified sample (50 per class).</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown('<div class="sec-head">Overall Accuracy</div>', unsafe_allow_html=True)
        pm1, pm2, pm3 = st.columns(3)
        for col, name, acc, f1, color in [
            (pm1, "ResNet50",        91.81, 0.9163, "#4f8ef7"),
            (pm2, "EfficientNetB0",  89.50, 0.8923, "#fb923c"),
            (pm3, "DSFF-Net (Ours)", 93.88, 0.9378, "#a78bfa"),
        ]:
            col.markdown(f"""<div class="card" style="border-top:3px solid {color}">
                <div class="card-label">{name}</div>
                <div class="card-value" style="color:{color}">{acc:.2f}%</div>
                <div class="card-sub">Macro F1 = {f1:.4f}</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sec-head">Per-Class Results (n = 1,600)</div>', unsafe_allow_html=True)

        per_class = {
            "Glioma":    {"rn":(0.9572,0.7825,0.8611),"ef":(0.9174,0.7500,0.8253),"df":(0.9649,0.8250,0.8895)},
            "Meningioma":{"rn":(0.8500,0.8925,0.8707),"ef":(0.8504,0.8525,0.8514),"df":(0.8834,0.9475,0.9144)},
            "No Tumor":  {"rn":(0.9434,1.0000,0.9709),"ef":(0.9149,0.9950,0.9533),"df":(0.9368,1.0000,0.9674)},
            "Pituitary": {"rn":(0.9301,0.9975,0.9626),"ef":(0.8993,0.9825,0.9391),"df":(0.9776,0.9825,0.9800)},
        }
        per_class["Glioma"]["df"]    = (0.9649, 0.8250, 0.8895)
        per_class["Meningioma"]["df"] = (0.8834, 0.9475, 0.9144)
        per_class["No Tumor"]["df"]   = (0.9368, 1.0000, 0.9674)
        per_class["Pituitary"]["df"]  = (0.9776, 0.9825, 0.9800)
        hdr = "<tr style='color:#456078;font-size:0.72rem;letter-spacing:0.05em;border-bottom:1px solid #1e3248'><th style='text-align:left;padding:0.4rem 0.6rem'>CLASS</th><th style='text-align:center'>P (RN)</th><th style='text-align:center'>R (RN)</th><th style='text-align:center'>F1 (RN)</th><th style='color:#1e3248'>│</th><th style='text-align:center'>P (EN)</th><th style='text-align:center'>R (EN)</th><th style='text-align:center'>F1 (EN)</th><th style='color:#1e3248'>│</th><th style='text-align:center;color:#a78bfa'>F1 (DSFF)</th></tr>"
        rows = ""
        for cls, vals in per_class.items():
            c = CLASS_COLORS[cls]; rp,rr,rf=vals["rn"]; ep,er,ef_=vals["ef"]; dp,dr,df_=vals.get("df",(0,0,0))
            rows += f"<tr style='border-bottom:1px solid #111d2e'><td style='padding:0.38rem 0.6rem'><span style='color:{c};font-weight:600'>{cls}</span></td><td style='text-align:center;font-family:JetBrains Mono,monospace;font-size:0.8rem'>{rp:.4f}</td><td style='text-align:center;font-family:JetBrains Mono,monospace;font-size:0.8rem'>{rr:.4f}</td><td style='text-align:center;font-family:JetBrains Mono,monospace;font-size:0.8rem;font-weight:600'>{rf:.4f}</td><td style='color:#1e3248'>│</td><td style='text-align:center;font-family:JetBrains Mono,monospace;font-size:0.8rem'>{ep:.4f}</td><td style='text-align:center;font-family:JetBrains Mono,monospace;font-size:0.8rem'>{er:.4f}</td><td style='text-align:center;font-family:JetBrains Mono,monospace;font-size:0.8rem;font-weight:600'>{ef_:.4f}</td><td style='color:#1e3248'>│</td><td style='text-align:center;font-family:JetBrains Mono,monospace;font-size:0.8rem;font-weight:600;color:#a78bfa'>{df_:.4f}</td></tr>"
        st.markdown(f"""<div class="eda-card"><table style="width:100%;border-collapse:collapse;font-size:0.84rem;color:#8aa0b8">
            <thead>{hdr}</thead><tbody>{rows}</tbody>
            <tfoot><tr style="border-top:1px solid #1e3248;color:#456078;font-size:0.72rem;letter-spacing:0.03em">
                <td style="padding:0.35rem 0.6rem">MACRO AVG</td>
                <td style="text-align:center;font-family:JetBrains Mono,monospace">0.9202</td><td style="text-align:center;font-family:JetBrains Mono,monospace">0.9181</td><td style="text-align:center;font-family:JetBrains Mono,monospace;font-weight:600">0.9163</td>
                <td style="color:#1e3248">│</td>
                <td style="text-align:center;font-family:JetBrains Mono,monospace">0.8955</td><td style="text-align:center;font-family:JetBrains Mono,monospace">0.8950</td><td style="text-align:center;font-family:JetBrains Mono,monospace;font-weight:600">0.8923</td><td style="color:#1e3248">│</td><td style="text-align:center;font-family:JetBrains Mono,monospace;font-weight:600;color:#a78bfa">0.9378</td>
            </tr></tfoot></table>
            <div style="font-size:0.73rem;color:#2a4060;margin-top:0.6rem">RN = ResNet50 &nbsp;·&nbsp; EN = EfficientNetB0 &nbsp;·&nbsp; DSFF = DSFF-Net (Custom) &nbsp;·&nbsp; P = Precision &nbsp;·&nbsp; R = Recall</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sec-head">Statistical Significance Test</div>', unsafe_allow_html=True)
        st.markdown("""<div class="info-box"><strong>McNemar's test</strong> checks whether ResNet50 and EfficientNetB0
            make <em>statistically different errors</em> on the same images.
            <strong>Cohen's Kappa</strong> measures inter-model agreement on correct vs incorrect predictions.</div>""",
            unsafe_allow_html=True)

        ds_ok = dataset_root and os.path.exists(os.path.join(dataset_root,"Testing"))
        if not ds_ok:
            st.markdown('<div class="warn-box">Set the dataset path in the sidebar to run the statistical test.</div>', unsafe_allow_html=True)
        elif not (os.path.exists(MODEL_PATHS.get("ResNet50 (Final)","")) and
                  os.path.exists(MODEL_PATHS.get("EfficientNetB0 (Final)",""))):
            st.markdown('<div class="warn-box">Both ResNet50_Final.keras and EfficientNetB0_Final.keras are required.</div>', unsafe_allow_html=True)
        else:
            with st.spinner("Running statistical comparison (50 images / class)…"):
                stats = compute_statistical_comparison(dataset_root, n_per_class=50)
            if stats:
                sig_col  = "#10b981" if stats["significant"] else "#f59e0b"
                sig_text = "Significant ✓" if stats["significant"] else "Not Significant"
                s1,s2,s3,s4 = st.columns(4)
                for col, label, val, sub in [
                    (s1, "Sample Size",   f"{stats['n']}",         "images evaluated"),
                    (s2, "McNemar χ²",    f"{stats['chi2']:.3f}", f"p = {stats['p_value']:.4f}"),
                    (s3, "Significance",  sig_text,               "α = 0.05"),
                    (s4, "Cohen's Kappa", f"{stats['kappa']:.3f}", "inter-model agreement"),
                ]:
                    col.markdown(f"""<div class="card">
                        <div class="card-label">{label}</div>
                        <div class="card-value" style="font-size:1.1rem;color:{sig_col if label=='Significance' else '#dde5f0'}">{val}</div>
                        <div class="card-sub">{sub}</div></div>""", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                total_disc = stats["b"] + stats["c"]
                st.markdown(f"""<div class="eda-card">
                    <div style="font-size:0.72rem;font-weight:600;letter-spacing:0.08em;color:#4f8ef7;margin-bottom:0.9rem">DISCORDANT PAIRS  (n={total_disc})</div>
                    <div style="display:flex;gap:2rem;align-items:center">
                        <div style="flex:1;background:#111d2e;border-radius:10px;padding:0.9rem;text-align:center">
                            <div style="font-family:JetBrains Mono,monospace;font-size:1.5rem;color:#4f8ef7;font-weight:600">{stats["b"]}</div>
                            <div style="font-size:0.8rem;color:#456078;margin-top:0.3rem">ResNet50 ✓ &nbsp;/&nbsp; EfficientNetB0 ✗</div>
                        </div>
                        <div style="font-size:1.1rem;color:#1e3248">vs</div>
                        <div style="flex:1;background:#111d2e;border-radius:10px;padding:0.9rem;text-align:center">
                            <div style="font-family:JetBrains Mono,monospace;font-size:1.5rem;color:#fb923c;font-weight:600">{stats["c"]}</div>
                            <div style="font-size:0.8rem;color:#456078;margin-top:0.3rem">ResNet50 ✗ &nbsp;/&nbsp; EfficientNetB0 ✓</div>
                        </div>
                    </div>
                    <div style="font-size:0.84rem;color:#5a7a95;margin-top:0.9rem;padding-top:0.7rem;border-top:1px solid #1e3248">
                        {'<strong style="color:#10b981">ResNet50 outperforms EfficientNetB0</strong> on discordant cases.' if stats["b"]>stats["c"] else '<strong style="color:#fb923c">EfficientNetB0 outperforms ResNet50</strong> on discordant cases.'}
                        {'  The difference is statistically significant (p &lt; 0.05).' if stats["significant"] else '  The difference is not statistically significant at α = 0.05.'}
                    </div></div>""", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="sec-head">Inference Latency (CPU, single image)</div>', unsafe_allow_html=True)
                sp1, sp2 = st.columns(2)
                for col, name, ms, color in [
                    (sp1, "ResNet50",       stats["rn_ms"], "#4f8ef7"),
                    (sp2, "EfficientNetB0", stats["ef_ms"], "#fb923c"),
                ]:
                    fps = 1000/ms if ms > 0 else 0
                    col.markdown(f"""<div class="card" style="border-left:3px solid {color}">
                        <div class="card-label">{name}</div>
                        <div class="card-value" style="color:{color}">{ms:.0f} ms</div>
                        <div class="card-sub">~{fps:.1f} FPS</div></div>""", unsafe_allow_html=True)
            else:
                st.markdown('<div class="warn-box">Statistical comparison failed. Check model files and dataset path.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""<div style="text-align:center;color:#1a2e44;font-size:0.75rem;padding:0.8rem;font-family:'JetBrains Mono',monospace">
  NEUROSCAN AI &nbsp;·&nbsp; FYP2 &nbsp;·&nbsp; MULTIMEDIA UNIVERSITY &nbsp;·&nbsp; MUHAMMAD IZ'AAN KHAN 241UC2415K<br>
  <span style="color:#111d2e">For academic and research purposes only — not a clinical diagnostic tool</span>
</div>""", unsafe_allow_html=True)