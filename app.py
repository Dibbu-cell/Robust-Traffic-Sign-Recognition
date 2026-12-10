
import io

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

from PIL import Image

from utils.inference import (
    ROOT,
    LOCK,
    MODEL_NAMES,
    CORRUPTIONS,
    load_model,
    prepare_image,
    corrupt_image,
    predict,
    gradcam
)

from utils.architecture_explorer import render_architecture_explorer

st.set_page_config(
    page_title="Robust Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

st.markdown("""
<style>
.block-container {
    max-width: 1400px;
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 14px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_model(name):
    return load_model(name)


@st.cache_data
def read_csv(filename):
    return pd.read_csv(RESULTS / filename)


def display_figure(filename):

    path = FIGURES / filename

    if path.exists():
        st.image(str(path), width="stretch")


def display_matching_figures(prefix):

    for path in sorted(FIGURES.glob(f"{prefix}*.png")):
        st.image(str(path), width="stretch")


def show_prediction(result):

    st.subheader(result["class_name"])

    c1, c2 = st.columns(2)

    c1.metric(
        "Confidence",
        f'{result["confidence"] * 100:.2f}%'
    )

    c2.metric(
        "Forward latency",
        f'{result["latency_ms"]:.2f} ms'
    )

    frame = pd.DataFrame(result["top5"])

    frame["Probability"] *= 100

    st.bar_chart(
        frame.set_index("Class")["Probability"],
        horizontal=True
    )

    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Probability": st.column_config.NumberColumn(
                "Probability (%)",
                format="%.2f"
            )
        }
    )


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

st.title("🚦 Robust Traffic Sign Recognition")

st.markdown(
    "### Resource-Efficient Lightweight Residual CNNs"
)

st.caption(
    "Deep Learning Research Project | GTSRB | "
    "43 Classes | Seven Trained Models"
)

m1, m2, m3, m4 = st.columns(4)

m1.metric("Clean Accuracy", "98.47%")
m2.metric("Clean Macro F1", "97.93%")
m3.metric("Parameter Reduction", "97.20%")
m4.metric("Corrupted Macro F1", "85.70%")

st.caption(
    "Metrics above describe A0 — Full Lightweight Residual CNN on the official test set. "
    "Parameter reduction is relative to adapted ResNet-18."
)

st.sidebar.title("Project Information")

st.sidebar.markdown("""
**Dataset:** GTSRB

**Training images:** 31,349

**Validation images:** 7,830

**Test images:** 12,630

**Models:** 7

**Ablation studies:** 4

**Corruption conditions:** 15

**Deployment:** PyTorch CPU inference
""")

st.sidebar.markdown(
    "[GitHub Repository]"
    "(https://github.com/Dibbu-cell/"
    "Robust-Traffic-Sign-Recognition)"
)

tabs = st.tabs([
    "Interactive Recognition",
    "Model Architecture Explorer",
    "Research Results",
    "Ablation Studies",
    "Explainability & Methodology"
])

# ------------------------------------------------------------
# Tab 1: Interactive recognition
# ------------------------------------------------------------

with tabs[0]:

    st.header("Live Model Inference")

    st.info(
        "Upload a cropped traffic sign. This application "
        "classifies traffic signs; it does not detect signs "
        "within full road scenes."
    )

    with st.form("recognition_form"):

        left, right = st.columns([1, 1])

        with left:

            uploaded = st.file_uploader(
                "Upload traffic sign image",
                type=["jpg", "jpeg", "png", "webp"]
            )

            primary = st.selectbox(
                "Primary model",
                list(MODEL_NAMES),
                index=1,
                format_func=lambda x: MODEL_NAMES[x]
            )

            comparison = st.selectbox(
                "Comparison model",
                list(MODEL_NAMES),
                index=4,
                format_func=lambda x: MODEL_NAMES[x]
            )

        with right:

            corruption = st.selectbox(
                "Synthetic corruption",
                list(CORRUPTIONS),
                index=0
            )

            severity = st.slider(
                "Severity",
                1, 3, 3
            )

            seed = st.number_input(
                "Corruption seed",
                min_value=0,
                max_value=2147483647,
                value=42
            )

            enable_cam = st.checkbox(
                "Generate Grad-CAM",
                value=True
            )

        submitted = st.form_submit_button(
            "Run Recognition and Compare Models",
            type="primary",
            width="stretch"
        )

    if submitted:

        if uploaded is None:

            st.warning("Please upload an image first.")

        else:

            try:

                with st.spinner(
                    "Loading models and running inference..."
                ):

                    original = prepare_image(
                        Image.open(
                            io.BytesIO(uploaded.getvalue())
                        )
                    )

                    corrupted = corrupt_image(
                        original,
                        corruption,
                        severity,
                        seed
                    )

                    model_a = get_model(primary)
                    model_b = get_model(comparison)

                    with LOCK:

                        a_clean = predict(model_a, original)
                        a_corrupt = predict(model_a, corrupted)

                        b_clean = predict(model_b, original)
                        b_corrupt = predict(model_b, corrupted)

                        cam_a = None
                        cam_b = None

                        if enable_cam:

                            cam_a = gradcam(
                                model_a, corrupted
                            )

                            cam_b = gradcam(
                                model_b, corrupted
                            )

                            assert cam_a["predicted_class"] == (
                                a_corrupt["class_id"]
                            )

                            assert cam_b["predicted_class"] == (
                                b_corrupt["class_id"]
                            )

                st.success("Inference completed successfully")

                c1, c2 = st.columns(2)

                with c1:

                    st.image(
                        Image.fromarray(original).resize(
                            (256, 256)
                        ),
                        caption="Original model input",
                        width=256
                    )

                with c2:

                    st.image(
                        Image.fromarray(corrupted).resize(
                            (256, 256)
                        ),
                        caption=f"{corruption} — Severity {severity}",
                        width=256
                    )

                st.subheader("Prediction Comparison")

                comparison_table = pd.DataFrame([
                    {
                        "Model": MODEL_NAMES[primary],
                        "Input": "Original",
                        "Prediction": a_clean["class_name"],
                        "Confidence (%)": (
                            a_clean["confidence"] * 100
                        ),
                        "Latency (ms)": a_clean["latency_ms"]
                    },
                    {
                        "Model": MODEL_NAMES[primary],
                        "Input": "Corrupted",
                        "Prediction": a_corrupt["class_name"],
                        "Confidence (%)": (
                            a_corrupt["confidence"] * 100
                        ),
                        "Latency (ms)": a_corrupt["latency_ms"]
                    },
                    {
                        "Model": MODEL_NAMES[comparison],
                        "Input": "Original",
                        "Prediction": b_clean["class_name"],
                        "Confidence (%)": (
                            b_clean["confidence"] * 100
                        ),
                        "Latency (ms)": b_clean["latency_ms"]
                    },
                    {
                        "Model": MODEL_NAMES[comparison],
                        "Input": "Corrupted",
                        "Prediction": b_corrupt["class_name"],
                        "Confidence (%)": (
                            b_corrupt["confidence"] * 100
                        ),
                        "Latency (ms)": b_corrupt["latency_ms"]
                    }
                ])

                st.dataframe(
                    comparison_table.round(3),
                    hide_index=True,
                    width="stretch"
                )

                c1, c2 = st.columns(2)

                with c1:

                    st.markdown(
                        f"#### {MODEL_NAMES[primary]}"
                    )

                    show_prediction(a_corrupt)

                    if cam_a is not None:

                        st.image(
                            cam_a["overlay"],
                            caption="Grad-CAM: Predicted class",
                            width=256
                        )

                        st.caption(
                            cam_a["target_layer"]
                        )

                with c2:

                    st.markdown(
                        f"#### {MODEL_NAMES[comparison]}"
                    )

                    show_prediction(b_corrupt)

                    if cam_b is not None:

                        st.image(
                            cam_b["overlay"],
                            caption="Grad-CAM: Predicted class",
                            width=256
                        )

                        st.caption(
                            cam_b["target_layer"]
                        )

                st.caption(
                    "Confidence is a softmax probability, "
                    "not a guarantee of correctness. "
                    "Latency excludes preprocessing and "
                    "Grad-CAM computation."
                )

            except Exception as error:

                st.error(f"Inference failed: {error}")

# ------------------------------------------------------------
# Tab 2: Research results
# ------------------------------------------------------------



# ------------------------------------------------------------
# Tab 2: Model Architecture Explorer
# ------------------------------------------------------------

with tabs[1]:

    render_architecture_explorer()


with tabs[2]:

    st.header("Experimental Results")

    performance = read_csv(
        "final_performance_efficiency_comparison.csv"
    )

    performance = performance.copy()

    performance["Model"] = (
        performance["Experiment"]
        .map(MODEL_NAMES)
        .fillna(performance["Model"])
    )

    leaderboard = performance[[
        "Model",
        "Parameters",
        "MMACs",
        "CleanAccuracy",
        "CleanMacroF1",
        "MeanCorruptionAccuracy",
        "MeanCorruptionMacroF1"
    ]].copy()

    for col in [
        "CleanAccuracy",
        "CleanMacroF1",
        "MeanCorruptionAccuracy",
        "MeanCorruptionMacroF1"
    ]:
        leaderboard[col] *= 100

    leaderboard = leaderboard.sort_values(
        "MeanCorruptionMacroF1",
        ascending=False
    )

    st.dataframe(
        leaderboard.round(3),
        hide_index=True,
        width="stretch"
    )

    st.subheader("Clean vs Corrupted Macro F1 (%)")

    st.bar_chart(
        leaderboard.set_index("Model")[[
            "CleanMacroF1",
            "MeanCorruptionMacroF1"
        ]]
    )

    st.subheader("Resource Efficiency")

    c1, c2, c3 = st.columns(3)

    c1.metric("A0 Parameters", "312,907")
    c2.metric("A0 MACs", "49.12 M")
    c3.metric("A0 Checkpoint", "1.218 MiB")

    st.markdown("""
    A0 achieves higher observed clean and corrupted macro F1
    than adapted ResNet-18 while requiring substantially
    fewer parameters and multiply-accumulate operations.

    Their training augmentation differs, so this comparison
    does not isolate the effect of architecture alone.
    """)

    display_matching_figures("56_")
    display_matching_figures("57_")
    display_matching_figures("58_")

    with st.expander("Inference efficiency benchmarks"):

        st.dataframe(
            read_csv(
                "inference_benchmark_results.csv"
            ).round(4),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "These are previously measured Colab CPU/GPU "
            "benchmarks, not Streamlit server benchmarks."
        )

# ------------------------------------------------------------
# Tab 3: Ablation studies
# ------------------------------------------------------------

with tabs[3]:

    st.header("Controlled Ablation Experiments")

    ablations = read_csv(
        "statistics/final_ablation_effects.csv"
    )

    ablations = ablations.copy()

    ablations.insert(
        1,
        "Model Description",
        ablations["Experiment"]
        .map(MODEL_NAMES)
        .fillna(ablations["Experiment"])
    )

    st.dataframe(
        ablations.round(4),
        hide_index=True,
        width="stretch"
    )

    st.markdown("""
    | Experiment | Removed component |
    |---|---|
    | A1 | Residual connections |
    | A2 | Batch normalization |
    | A3 | Corruption augmentation |
    | A4 | Global average pooling |

    **Strongest controlled finding:** A0 and A3 have the
    same architecture and initial weights. Corruption
    augmentation improves mean corrupted macro F1 by
    approximately 9.77 percentage points.
    """)

    display_matching_figures("23B_01")
    display_matching_figures("23B_03")
    display_matching_figures("23B_04")
    display_matching_figures("23B_05")
    display_matching_figures("23B_08")

    st.subheader("Statistical Analysis")

    st.dataframe(
        read_csv(
            "statistics/paired_bootstrap_results.csv"
        ).round(4),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Bootstrap intervals quantify test-image sampling "
        "uncertainty for accuracy, not training-seed "
        "variability or macro F1."
    )

# ------------------------------------------------------------
# Tab 4: Explainability and methodology
# ------------------------------------------------------------

with tabs[4]:

    st.header("Explainability and Research Methodology")

    st.markdown("""
    ### Experimental pipeline

    1. GTSRB dataset integrity audit.
    2. Removal of a training track containing exact
       train-test duplicates.
    3. Class-stratified, track-aware training/validation split.
    4. RGB resizing to 32 × 32.
    5. Training-set normalization.
    6. Training seven models using AdamW.
    7. Validation macro-F1 checkpoint selection.
    8. Evaluation on the unchanged official test set.
    9. Fifteen synthetic corruption conditions.
    10. Statistical, efficiency and Grad-CAM analysis.

    ### Model selection

    A0 is the original proposed model and has the highest
    observed clean and mean corrupted test macro F1.

    A2 is the model selected using validation macro F1
    before test evaluation.

    ### Research limitations

    - Experiments use one training seed.
    - Corruptions are synthetic.
    - Evaluation uses cropped German traffic signs.
    - Indian road generalization is not established.
    - Grad-CAM provides qualitative explanations,
      not causal proof.
    - This is a research prototype, not a certified
      autonomous-driving system.
    """)

    with st.expander("Failure analysis"):

        display_matching_figures("25_01")
        display_matching_figures("25_02")
        display_matching_figures("25_03")
        display_matching_figures("25_04")
        display_matching_figures("25_05")

    with st.expander("Grad-CAM research examples"):

        display_matching_figures("25_06")
        display_matching_figures("25_07")
        display_matching_figures("25_08")

    with st.expander("Confidence calibration"):

        display_matching_figures("25_09")

        st.dataframe(
            read_csv(
                "failure_analysis/calibration_summary.csv"
            ).round(4),
            hide_index=True,
            width="stretch"
        )

st.divider()

st.caption(
    "LNMIIT | Deep Learning Research Project | "
    "GTSRB Traffic Sign Recognition"
)
