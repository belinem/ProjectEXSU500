"""Streamlit interface: left atrium segmentation of a 3D cardiac MRI with the three models of the project.

run from the project folder with:  streamlit run app/app.py
"""
import json
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw images only, no window (the default Tk backend crashes inside streamlit)
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from skimage.measure import marching_cubes

# if the file is run with "python app/app.py" (or the run button of VS Code), restart it with streamlit
if __name__ == "__main__" and not st.runtime.exists():
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", __file__] + sys.argv[1:]
    sys.exit(cli.main())

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from unet import device, make_model, predict
from utils import RESULTS, SPLITS, dice, keep_largest_component, normalize, otsu_segment, rf_segment

MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "Task02_Heart"

MODELS = {"unet": "3D U-Net", "random_forest": "Random forest", "otsu": "Otsu baseline"}
COLORS = {"otsu": "#2a78d6", "random_forest": "#eb6834", "unet": "#1baf7a"}
TRAIN_SPACING = (1.25, 1.25, 1.37)  # voxel size of all the training volumes (mm)

st.set_page_config(page_title="Left atrium segmentation - EXSU 500", layout="wide")

# notice required by the course: fixed at the top of the page, so it stays visible when scrolling
st.markdown("""
<style>
.notice {position: fixed; top: 3.2rem; left: 0; right: 0; z-index: 999; padding: 0.55rem 1rem;
         background: #fff4e5; border-bottom: 2px solid #f59e0b; color: #7c2d12; text-align: center;
         font-size: 0.95rem;}
.block-container {padding-top: 6.5rem;}
</style>
<div class="notice">⚠️ <b>Course prototype for research and educational purposes only.</b>
It is <b>not a medical device</b> and is <b>not for clinical use</b>.</div>
""", unsafe_allow_html=True)


# models and results (loaded once, then kept in memory)

@st.cache_resource
def load_models():
    prior = json.loads((MODEL_DIR / "la_prior.json").read_text())
    box = (slice(*prior["box"][0]), slice(*prior["box"][1]), slice(None))
    configs = json.loads((RESULTS / "chosen_configs.json").read_text())
    rf = joblib.load(MODEL_DIR / "rf_seed0.joblib")
    unet = make_model().to(device)
    unet.load_state_dict(torch.load(MODEL_DIR / "unet_seed0.pt", map_location=device))
    return prior["centroid"], box, configs, rf, unet


@st.cache_data
def load_results():
    summary = pd.read_csv(RESULTS / "test_summary.csv")
    calibration = pd.read_csv(RESULTS / "test_calibration.csv")
    return summary, calibration


def test_value(summary, model, metric):
    row = summary[(summary["model"] == model) & (summary["metric"] == metric)].iloc[0]
    return row["mean"], row["ci_low"], row["ci_high"]


# input: read and check the volume, never crash on a bad file

def read_volume(path):
    """Returns (volume, spacing, problems). problems is a list of messages: empty if the file can be used."""
    try:
        img = nib.load(path)
        x = np.asarray(img.get_fdata(dtype=np.float32))
    except Exception:
        return None, None, ["The file could not be read as a NIfTI image (.nii or .nii.gz)."]
    if x.ndim == 4 and x.shape[3] == 1:
        x = x[..., 0]
    if x.ndim != 3:
        return None, None, [f"Expected a 3D volume, got an image with {x.ndim} dimensions."]
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    problems = []
    if min(x.shape) < 32 or max(x.shape) > 640:
        problems.append(f"Unexpected size {x.shape}: each dimension should be between 32 and 640 voxels.")
    if not np.isfinite(x).all():
        problems.append("The image contains missing or infinite values.")
    elif x.std() == 0:
        problems.append("The image is empty (all voxels have the same value).")
    if min(spacing) <= 0:
        problems.append("The voxel size in the file header is not valid.")
    return x, spacing, problems


def read_upload(file):
    suffix = ".nii.gz" if file.name.endswith(".gz") else ".nii"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(file.getvalue())
        return read_volume(path)


DATA_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar"


@st.cache_resource(show_spinner="Downloading the example scans (first visit only, about a minute)...")
def download_examples():
    """Online, the dataset is not in the repository: the example scans are extracted from the MSD archive."""
    if (DATA_DIR / "imagesTr" / f"{SPLITS['test'][0]}.nii.gz").exists():
        return
    keep = {f"Task02_Heart/{d}/{c}.nii.gz" for c in SPLITS["test"] for d in ("imagesTr", "labelsTr")}
    try:
        # the archive is read as a stream: only the test patients and the unlabelled images are written to disk
        with urllib.request.urlopen(DATA_URL, timeout=60) as response, tarfile.open(fileobj=response, mode="r|") as tar:
            for member in tar:
                name = member.name
                if name in keep or (name.startswith("Task02_Heart/imagesTs/la_") and name.endswith(".nii.gz")):
                    tar.extract(member, ROOT / "data", filter="data")
    except Exception:
        st.warning("The example scans could not be downloaded. You can still upload your own file.")


def sample_scans():
    """Held-out test patients (with manual segmentation) and the unlabelled MSD test images, if available."""
    download_examples()
    scans = {}
    for c in SPLITS["test"]:
        if (DATA_DIR / "imagesTr" / f"{c}.nii.gz").exists():
            scans[f"{c} (test patient, manual segmentation available)"] = c
    for p in sorted(DATA_DIR.glob("imagesTs/la_*.nii.gz")):
        scans[f"{p.name[:-7]} (no manual segmentation)"] = p.name[:-7]
    return scans


# segmentation

def run_model(name, x, spacing):
    """LA mask and probability map (None for Otsu, which gives no probability)."""
    centroid, box, configs, rf, unet = load_models()
    xn = normalize(x)
    if name == "otsu":
        return otsu_segment(xn, centroid, box, **configs["otsu"]), None
    if name == "random_forest":
        return rf_segment(rf, xn, box, configs["random_forest"]["threshold"])
    prob = predict(unet, xn)
    return keep_largest_component(prob >= 0.5), prob


def volume_ml(mask, spacing):
    return float(mask.sum() * np.prod(spacing) / 1000)


# drawing

def show_slice(ax, x, mask, prob, ref, layer):
    lo, hi = np.percentile(x, [1, 99.5])
    ax.imshow(np.rot90(x), cmap="gray", vmin=lo, vmax=hi)
    if layer == "Probability map" and prob is not None:
        ax.imshow(np.rot90(np.ma.masked_less(prob, 0.05)), cmap="inferno", vmin=0, vmax=1, alpha=0.6)
    elif layer != "Image only" and mask.any():
        ax.imshow(np.rot90(np.ma.masked_where(~mask, mask)), cmap="autumn_r", alpha=0.45)
    if ref is not None and ref.any():
        ax.contour(np.rot90(ref.astype(float)), levels=[0.5], colors="white", linewidths=0.8)
    ax.axis("off")


def mesh(mask, spacing, color, opacity, name):
    verts, faces, _, _ = marching_cubes(mask.astype(np.float32), level=0.5, step_size=2, spacing=spacing)
    return go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                     color=color, opacity=opacity, name=name, showlegend=True)


# sidebar: input and model

st.sidebar.header("1. MRI volume")
scans = sample_scans()
sources = (["Example scan"] if scans else []) + ["Upload a file"]
source = st.sidebar.radio("Input", sources)

x = spacing = ref = None
scan_id = None
if source == "Example scan":
    label = st.sidebar.selectbox("Scan", list(scans))
    case = scans[label]
    folder = "imagesTr" if case in SPLITS["test"] else "imagesTs"
    x, spacing, problems = read_volume(DATA_DIR / folder / f"{case}.nii.gz")
    if case in SPLITS["test"]:
        ref = np.asarray(nib.load(DATA_DIR / "labelsTr" / f"{case}.nii.gz").dataobj) > 0
    scan_id = case
else:
    st.sidebar.caption("3D cardiac MRI in NIfTI format, like the Medical Segmentation Decathlon heart task "
                       "(mono-modal, about 1.25 x 1.25 x 1.37 mm voxels).")
    file = st.sidebar.file_uploader("NIfTI file (.nii or .nii.gz)", type=["nii", "gz"])
    problems = []
    if file is not None:
        x, spacing, problems = read_upload(file)
        scan_id = f"{file.name}-{file.size}"

st.sidebar.header("2. Model")
model = st.sidebar.radio("Model", list(MODELS), format_func=MODELS.get,
                         help="The 3D U-Net is the best model on the held-out test set.")
run = st.sidebar.button("Segment the left atrium", type="primary", width="stretch",
                        disabled=x is None or bool(problems))

st.sidebar.divider()
st.sidebar.caption("EXSU 500, McGill University, Fall 2026. Data: Medical Segmentation Decathlon, "
                   "Task02 Heart (CC-BY-SA 4.0).")


# main page

st.title("Left atrium segmentation from 3D cardiac MRI")
st.write("This tool outlines the **left atrium** in a 3D MRI of the heart and measures its **volume**. "
         "Three models trained in this project can be compared: a simple intensity threshold (Otsu), "
         "a random forest and a 3D U-Net.")

for p in problems:
    st.error(f"Invalid input: {p}")
if x is None:
    if not problems:
        st.info("Choose an example scan or upload a file in the left panel to begin.")
    st.stop()
if problems:
    st.stop()

if any(abs(s - t) / t > 0.2 for s, t in zip(spacing, TRAIN_SPACING)):
    st.warning(f"The voxel size of this image ({spacing[0]:.2f} x {spacing[1]:.2f} x {spacing[2]:.2f} mm) is "
               "different from the training images. The volume is not resampled, so results may be unreliable.")

st.caption(f"Volume: {x.shape[0]} x {x.shape[1]} x {x.shape[2]} voxels, "
           f"voxel size {spacing[0]:.2f} x {spacing[1]:.2f} x {spacing[2]:.2f} mm")

if run:
    with st.spinner(f"Running the {MODELS[model]}... (up to a minute for the U-Net without a GPU)"):
        try:
            mask, prob = run_model(model, x, spacing)
            st.session_state["result"] = {"scan": scan_id, "model": model, "mask": mask, "prob": prob}
        except Exception as e:
            st.error(f"The segmentation failed on this image ({type(e).__name__}). "
                     "The models expect a volume similar to the training data (at least 256 x 256 voxels in-plane).")

res = st.session_state.get("result")
if res is None or res["scan"] != scan_id or res["model"] != model:
    res = None
mask = res["mask"] if res else np.zeros(x.shape, dtype=bool)
prob = res["prob"] if res else None

summary, calibration = load_results()

# key numbers
if res:
    if not mask.any():
        st.warning("The model did not find a left atrium in this image.")
    vol = volume_ml(mask, spacing)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted LA volume", f"{vol:.0f} mL")
    if prob is not None:
        # volume if only confident voxels are kept (p >= 0.9) or if all plausible voxels are kept (p >= 0.1)
        v_low = volume_ml(keep_largest_component(prob >= 0.9), spacing)
        v_high = volume_ml(keep_largest_component(prob >= 0.1), spacing)
        c2.metric("Plausible volume range", f"{v_low:.0f} - {v_high:.0f} mL",
                  help="LA volume when only voxels with a probability of at least 0.9 are kept, and when all "
                       "voxels with a probability of at least 0.1 are kept. A narrow range means a confident model.")
    else:
        c2.metric("Plausible volume range", "not available", help="The Otsu baseline gives no probability.")
    err, err_lo, err_hi = test_value(summary, model, "abs_volume_error_ml")
    d, d_lo, d_hi = test_value(summary, model, "dice")
    c3.metric("Typical volume error (test set)", f"± {err:.0f} mL",
              help=f"Mean absolute volume error on the 5 held-out test patients, 95% CI {err_lo:.0f}-{err_hi:.0f} mL.")
    if ref is not None:
        c4.metric("Overlap with the manual segmentation", f"Dice {dice(mask, ref):.2f}",
                  delta=f"{vol - volume_ml(ref, spacing):+.0f} mL vs manual", delta_color="off")
    else:
        c4.metric("Overlap on the test set", f"Dice {d:.2f}", help=f"95% CI {d_lo:.2f}-{d_hi:.2f}, 5 patients.")
    st.caption(f"For reference, one published study associated an LA volume above 153 mL with a higher risk of "
               f"atrial fibrillation recurrence after ablation (Park et al., 2024). This tool does not make any "
               f"clinical prediction.")
else:
    st.info(f"Click **Segment the left atrium** in the left panel to run the {MODELS[model]}.")

tab_slices, tab_3d, tab_conf, tab_about = st.tabs(
    ["Slices", "3D view", "Confidence and calibration", "About the models"])

with tab_slices:
    layers = ["Segmentation", "Probability map", "Image only"] if prob is not None else ["Segmentation", "Image only"]
    a, b = st.columns([2, 1])
    layer = a.radio("Overlay", layers, horizontal=True)
    zoom = b.toggle("Zoom on the heart", value=True)
    if ref is not None:
        st.caption("White line: manual segmentation by an expert (reference).")

    # start on the slices that cut through the middle of the LA
    focus = mask if mask.any() else ref if ref is not None and ref.any() else None
    centre = np.argwhere(focus).mean(0).astype(int) if focus is not None else np.array(x.shape) // 2
    if zoom:
        # crop to the region where the LA can be found (box of the training LAs, with a margin)
        _, box, _, _, _ = load_models()
        crop = [slice(max(box[0].start - 40, 0), box[0].stop + 40), slice(max(box[1].start - 40, 0), box[1].stop + 40)]
    else:
        crop = [slice(None), slice(None)]

    cols = st.columns(3)
    views = [("Acquisition plane", 2), ("Orthogonal view 1", 0), ("Orthogonal view 2", 1)]
    for col, (title, axis) in zip(cols, views):
        with col:
            i = st.slider(title, 0, x.shape[axis] - 1, int(centre[axis]), key=f"slice{axis}")
            sl = [crop[0], crop[1], slice(None)]
            sl[axis] = i
            sl = tuple(sl)
            fig, ax = plt.subplots(figsize=(4, 4))
            show_slice(ax, x[sl], mask[sl], None if prob is None else prob[sl], None if ref is None else ref[sl], layer)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    if layer == "Probability map":
        st.caption("Probability map: bright = the model is sure the voxel belongs to the left atrium, "
                   "dark red = uncertain. Uncertain voxels are mostly at the border of the atrium "
                   "and at the junction with the pulmonary veins.")

with tab_3d:
    if mask.any():
        traces = [mesh(mask, spacing, COLORS[model], 0.9, MODELS[model])]
        if ref is not None:
            traces.append(mesh(ref, spacing, "lightgrey", 0.25, "Manual segmentation"))
        fig = go.Figure(traces)
        fig.update_layout(scene=dict(xaxis_title="mm", yaxis_title="mm", zaxis_title="mm", aspectmode="data"),
                          margin=dict(l=0, r=0, t=0, b=0), height=550, legend=dict(x=0, y=1))
        st.caption("Drag to rotate, scroll to zoom.")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Run a segmentation to see the left atrium in 3D.")

with tab_conf:
    if model == "otsu":
        st.write("The Otsu baseline is a fixed intensity rule: it gives no probability, so its only measure of "
                 "confidence is its error on the test set (see *About the models*).")
    else:
        st.write("**Can the probabilities of the model be trusted?** Each point groups voxels of the 5 test "
                 "patients with a similar predicted probability. If the model is well calibrated, a probability "
                 "of 0.8 means that about 80% of these voxels are truly left atrium, and the points lie on the "
                 "diagonal.")
        cal = calibration[calibration["model"] == model]
        fig = go.Figure([
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"),
                       name="Perfect calibration"),
            go.Scatter(x=cal["mean_predicted"], y=cal["fraction_la"], mode="lines+markers",
                       line=dict(color=COLORS[model]), name=MODELS[model]),
        ])
        fig.update_layout(xaxis_title="Predicted LA probability", yaxis_title="Observed fraction of LA voxels",
                          width=480, height=420, margin=dict(t=10), xaxis_range=[0, 1], yaxis_range=[0, 1])
        st.plotly_chart(fig)
        if model == "unet":
            st.write("The U-Net curve follows the diagonal: its probabilities are reliable, and the probability "
                     "map can be read as a map of where the model is unsure.")
        else:
            st.write("The random forest curve is below the diagonal: it is over-confident, because it was trained on "
                     "as many LA voxels as background voxels. This is why its segmentation uses a threshold of 0.9 "
                     "instead of 0.5, chosen by cross-validation.")

with tab_about:
    st.write("**Results on the held-out test set** (5 patients never used for training or tuning, mean over 3 "
             "training seeds, 95% bootstrap confidence intervals).")
    metrics = {"dice": "Dice", "hd95_mm": "HD95 (mm)", "abs_volume_error_ml": "Volume error (mL)",
               "sensitivity": "Sensitivity", "precision": "Precision"}
    table = pd.DataFrame({MODELS[m]: {name: "{:.2f} [{:.2f}, {:.2f}]".format(*test_value(summary, m, k))
                                       for k, name in metrics.items()} for m in MODELS}).T
    st.table(table)
    st.markdown("""
- **Data**: 20 cardiac MRI volumes of the Medical Segmentation Decathlon (Task02 Heart, King's College London),
  19 different patients, all from a single centre.
  15 volumes were used for training and cross-validation, 5 for the final test.
- **Otsu baseline**: brightest intensity class around the usual position of the left atrium.
- **Random forest**: classifies each voxel from 9 handcrafted features (smoothed intensities, gradients, position).
- **3D U-Net**: convolutional neural network trained on 3D patches (MONAI).
- **Limitations**: very small test set (5 patients), one hospital and one type of MRI sequence. The models have not
  been tested on other scanners, other sequences, children, or hearts after surgery, and should not be used on them.
  The pulmonary veins and the left atrial appendage are a frequent source of disagreement.
""")
