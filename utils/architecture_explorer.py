
import html
import torch
import torch.nn as nn
import pandas as pd
import streamlit as st

from utils.inference import ROOT, CONFIG

from models.baseline_cnn import BaselineCNN
from models.lightweight_residual_cnn import (
    LightweightResidualCNN
)
from models.adapted_resnet18 import AdaptedResNet18


# ============================================================
# 1. Descriptive model names
# ============================================================

MODEL_LABELS = {
    "baseline_cnn": "Baseline — Standard CNN",

    "A0_full_model":
        "A0 — Full Lightweight Residual CNN",

    "A1_no_residual":
        "A1 — CNN Without Skip Connections",

    "A2_no_batchnorm":
        "A2 — Residual CNN Without BatchNorm",

    "A3_no_corruption":
        "A3 — Residual CNN With Standard Training",

    "A4_no_gap":
        "A4 — Residual CNN With Flatten Classifier",

    "resnet18":
        "Reference — Adapted ResNet-18"
}


MODEL_DESCRIPTIONS = {
    "baseline_cnn": (
        "A conventional CNN with three convolutional "
        "blocks. Each block uses convolution, batch "
        "normalization, ReLU and max pooling. "
        "It establishes the reference performance."
    ),

    "A0_full_model": (
        "The original proposed model. It combines "
        "residual connections, batch normalization, "
        "global average pooling and corruption-aware "
        "training to achieve robust classification "
        "with relatively few parameters."
    ),

    "A1_no_residual": (
        "Removes all residual shortcuts, including "
        "projection shortcuts. The main convolutional "
        "path remains unchanged. This investigates "
        "the contribution of residual learning."
    ),

    "A2_no_batchnorm": (
        "Replaces batch normalization with identity "
        "operations and enables convolution biases. "
        "This model achieved the highest validation "
        "macro F1 before official test evaluation."
    ),

    "A3_no_corruption": (
        "Uses exactly the same architecture as A0 "
        "but without synthetic corruption augmentation "
        "during training. Standard geometric and color "
        "augmentations are retained."
    ),

    "A4_no_gap": (
        "Replaces global average pooling with an "
        "identity operation. All 8192 spatial features "
        "are flattened and passed to the classifier, "
        "increasing the number of parameters."
    ),

    "resnet18": (
        "A larger reference residual architecture "
        "trained from scratch. The initial convolution "
        "is adapted to 3x3 with stride 1, and the "
        "initial max pooling operation is removed "
        "for 32x32 traffic sign images."
    )
}


# ============================================================
# 2. Build architecture without loading trained weights
# ============================================================

def build_architecture(name):

    # Preserve the existing PyTorch random state.
    with torch.random.fork_rng(devices=[]):

        if name == "baseline_cnn":

            model = BaselineCNN(
                num_classes=43,
                dropout=0.2
            )

        elif name == "resnet18":

            model = AdaptedResNet18(
                num_classes=43,
                dropout=0.2
            )

        else:

            cfg = CONFIG["ablation_configs"][name]

            model = LightweightResidualCNN(
                num_classes=43,
                dropout=0.2,
                use_residual=cfg["use_residual"],
                use_bn=cfg["use_bn"],
                use_gap=cfg["use_gap"]
            )

    return model.cpu().eval()


# ============================================================
# 3. Architecture component flags
# ============================================================

def component_flags(name):

    if name == "baseline_cnn":

        return {
            "Residual": False,
            "BatchNorm": True,
            "GAP": True,
            "Corruption Training": False
        }

    if name == "resnet18":

        return {
            "Residual": True,
            "BatchNorm": True,
            "GAP": True,
            "Corruption Training": False
        }

    cfg = CONFIG["ablation_configs"][name]

    return {
        "Residual": cfg["use_residual"],
        "BatchNorm": cfg["use_bn"],
        "GAP": cfg["use_gap"],
        "Corruption Training": cfg["corruption_training"]
    }


# ============================================================
# 4. Tensor shape formatting
# ============================================================

def format_shape(tensor):

    return " x ".join(
        str(x) for x in tensor.shape[1:]
    )


def count_parameters(module):

    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad
    )


# ============================================================
# 5. Mathematical layer descriptions
# ============================================================

def explain_layer(module):

    if isinstance(module, nn.Conv2d):

        kh, kw = module.kernel_size

        cin = module.in_channels
        cout = module.out_channels

        weights = (
            kh * kw * cin * cout
            // module.groups
        )

        biases = (
            cout if module.bias is not None else 0
        )

        formula = (
            f"({kh} x {kw} x {cin} x {cout}) "
            f"/ {module.groups} + {biases} "
            f"= {weights + biases:,}"
        )

        description = (
            f"Extracts spatial features using "
            f"{cout} filters of size {kh} x {kw}. "
            f"Stride: {module.stride}. "
            f"Padding: {module.padding}. "
            f"Bias: {module.bias is not None}."
        )

    elif isinstance(module, nn.BatchNorm2d):

        channels = module.num_features

        formula = (
            f"2 x {channels} = {2 * channels:,}"
            if module.affine else "0"
        )

        description = (
            "Normalizes channel activations. "
            "The trainable parameters are gamma "
            "and beta for each channel. Running "
            "mean and variance are non-trainable "
            "buffers."
        )

    elif isinstance(module, nn.Linear):

        nin = module.in_features
        nout = module.out_features

        bias = (
            nout if module.bias is not None else 0
        )

        formula = (
            f"({nin:,} x {nout}) + {bias} "
            f"= {nin * nout + bias:,}"
        )

        description = (
            f"Maps {nin:,} input features to "
            f"{nout} output logits."
        )

    elif isinstance(module, nn.ReLU):

        formula = "0"

        description = (
            "Introduces nonlinearity using "
            "ReLU(x) = max(0, x)."
        )

    elif isinstance(module, nn.MaxPool2d):

        formula = "0"

        description = (
            "Reduces spatial dimensions by selecting "
            "the maximum activation within each window."
        )

    elif isinstance(module, nn.AdaptiveAvgPool2d):

        formula = "0"

        description = (
            "Averages spatial activations within each "
            "channel to produce a compact representation."
        )

    elif isinstance(module, nn.Flatten):

        formula = "0"

        description = (
            "Reshapes spatial feature maps into "
            "a one-dimensional feature vector."
        )

    elif isinstance(module, nn.Dropout):

        formula = "0"

        description = (
            f"Randomly drops activations with "
            f"probability {module.p} during training. "
            "Disabled during inference."
        )

    elif isinstance(module, nn.Identity):

        formula = "0"

        description = (
            "Passes its input unchanged. Used to "
            "replace removed architectural operations."
        )

    else:

        formula = str(count_parameters(module))

        description = module.__class__.__name__

    return description, formula


# ============================================================
# 6. Actual PyTorch forward-hook inspection
# ============================================================

@st.cache_data(show_spinner=False)
def inspect_architecture(name):

    model = build_architecture(name)

    records = []
    handles = []

    def make_hook(layer_name):

        def hook(module, inputs, output):

            description, formula = explain_layer(module)

            records.append({
                "Layer": layer_name,
                "Operation": module.__class__.__name__,
                "Input Shape": format_shape(inputs[0]),
                "Output Shape": format_shape(output),
                "Parameters": count_parameters(module),
                "Description": description,
                "Formula": formula
            })

        return hook

    # Register hooks on individual leaf modules.
    for layer_name, module in model.named_modules():

        if layer_name and not list(module.children()):

            handles.append(
                module.register_forward_hook(
                    make_hook(layer_name)
                )
            )

    try:

        with torch.inference_mode():

            output = model(
                torch.zeros(1, 3, 32, 32)
            )

    finally:

        for handle in handles:

            handle.remove()

    total_parameters = count_parameters(model)

    assert tuple(output.shape) == (1, 43)

    # A module may be executed multiple times.
    # Count each distinct parameterized module once.
    unique_records = (
        pd.DataFrame(records)
        .drop_duplicates(subset=["Layer"])
    )

    assert int(
        unique_records["Parameters"].sum()
    ) == total_parameters

    return records, total_parameters


# ============================================================
# 7. High-level architecture stages
# ============================================================

def get_stages(name):

    if name == "baseline_cnn":

        return [
            (
                "Input RGB Image",
                "3 x 32 x 32",
                "32x32 RGB image after normalization."
            ),
            (
                "Convolution Block 1",
                "32 x 16 x 16",
                "Conv 3x3, BatchNorm, ReLU, MaxPool 2x2."
            ),
            (
                "Convolution Block 2",
                "64 x 8 x 8",
                "Conv 3x3, BatchNorm, ReLU, MaxPool 2x2."
            ),
            (
                "Convolution Block 3",
                "128 x 4 x 4",
                "Conv 3x3, BatchNorm, ReLU, MaxPool 2x2."
            ),
            (
                "Global Average Pooling",
                "128 x 1 x 1",
                "Average each of the 128 feature maps."
            ),
            (
                "Flatten + Dropout",
                "128",
                "Flatten features; dropout probability 0.2."
            ),
            (
                "Linear Classifier",
                "43",
                "128 input features mapped to 43 logits."
            )
        ]

    if name == "resnet18":

        return [
            (
                "Input RGB Image",
                "3 x 32 x 32",
                "Normalized RGB image."
            ),
            (
                "Adapted Stem",
                "64 x 32 x 32",
                "Conv 3x3, stride 1, BN, ReLU; no max pooling."
            ),
            (
                "Residual Stage 1",
                "64 x 32 x 32",
                "Two basic residual blocks."
            ),
            (
                "Residual Stage 2",
                "128 x 16 x 16",
                "Two blocks; first block downsamples."
            ),
            (
                "Residual Stage 3",
                "256 x 8 x 8",
                "Two blocks; first block downsamples."
            ),
            (
                "Residual Stage 4",
                "512 x 4 x 4",
                "Two blocks; first block downsamples."
            ),
            (
                "Global Average Pooling",
                "512 x 1 x 1",
                "Average the spatial feature maps."
            ),
            (
                "Flatten + Dropout",
                "512",
                "Flatten features; dropout probability 0.2."
            ),
            (
                "Linear Classifier",
                "43",
                "512 input features mapped to 43 logits."
            )
        ]

    flags = component_flags(name)

    block = (
        "Residual Block"
        if flags["Residual"]
        else "Sequential Block"
    )

    norm = (
        "BatchNorm"
        if flags["BatchNorm"]
        else "Identity normalization"
    )

    stages = [
        (
            "Input RGB Image",
            "3 x 32 x 32",
            "Normalized RGB image."
        ),
        (
            "Convolution Stem",
            "32 x 32 x 32",
            f"Conv 3x3, stride 1, {norm}, ReLU."
        ),
        (
            f"{block} 1",
            "32 x 32 x 32",
            "Two 3x3 convolutions, stride 1."
        ),
        (
            f"{block} 2",
            "64 x 16 x 16",
            "First convolution uses stride 2."
        ),
        (
            f"{block} 3",
            "128 x 8 x 8",
            "First convolution uses stride 2."
        )
    ]

    if flags["GAP"]:

        stages.extend([
            (
                "Global Average Pooling",
                "128 x 1 x 1",
                "Average each spatial feature map."
            ),
            (
                "Flatten + Dropout",
                "128",
                "Compact 128-dimensional representation."
            ),
            (
                "Linear Classifier",
                "43",
                "128 input features mapped to 43 logits."
            )
        ])

    else:

        stages.extend([
            (
                "Identity Pooling",
                "128 x 8 x 8",
                "No spatial averaging is performed."
            ),
            (
                "Flatten + Dropout",
                "8192",
                "Preserve all 128 x 8 x 8 activations."
            ),
            (
                "Linear Classifier",
                "43",
                "8192 input features mapped to 43 logits."
            )
        ])

    return stages


# ============================================================
# 8. SVG network architecture visualization
# ============================================================

def architecture_svg(stages, selected):

    width = 540
    height = len(stages) * 90 + 90

    colors = [
        "#475569",
        "#2563eb",
        "#0f766e",
        "#0f766e",
        "#0f766e",
        "#7c3aed",
        "#7c3aed",
        "#b45309"
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}">',

        '<defs>'
        '<marker id="arrow" markerWidth="8" '
        'markerHeight="8" refX="6" refY="3" '
        'orient="auto">'
        '<path d="M0,0 L6,3 L0,6 Z" fill="#94a3b8"/>'
        '</marker>'
        '</defs>'
    ]

    for i, (title, shape, _) in enumerate(stages):

        y = 12 + i * 90

        color = colors[min(i, len(colors) - 1)]

        border = (
            "#f59e0b" if i == selected else color
        )

        stroke_width = 5 if i == selected else 1

        parts.append(
            f'<rect x="65" y="{y}" width="410" '
            f'height="64" rx="10" fill="{color}" '
            f'stroke="{border}" '
            f'stroke-width="{stroke_width}"/>'
        )

        parts.append(
            f'<text x="270" y="{y + 25}" '
            f'font-family="Arial" font-size="17" '
            f'font-weight="bold" fill="white" '
            f'text-anchor="middle">'
            f'{html.escape(title)}</text>'
        )

        parts.append(
            f'<text x="270" y="{y + 47}" '
            f'font-family="Arial" font-size="15" '
            f'fill="#e2e8f0" text-anchor="middle">'
            f'{html.escape(shape)}</text>'
        )

        parts.append(
            f'<line x1="270" y1="{y + 64}" '
            f'x2="270" y2="{y + 88}" '
            f'stroke="#94a3b8" stroke-width="2" '
            f'marker-end="url(#arrow)"/>'
        )

    y = 12 + len(stages) * 90

    parts.append(
        f'<rect x="65" y="{y}" width="410" '
        f'height="60" rx="10" fill="#334155"/>'
        f'<text x="270" y="{y + 25}" '
        f'font-family="Arial" font-size="17" '
        f'fill="white" text-anchor="middle">'
        f'Softmax during inference</text>'
        f'<text x="270" y="{y + 45}" '
        f'font-family="Arial" font-size="14" '
        f'fill="white" text-anchor="middle">'
        f'43 class probabilities</text>'
    )

    parts.append("</svg>")

    return "".join(parts)


# ============================================================
# 9. Residual block SVG visualization
# ============================================================

def residual_svg(use_residual, use_bn, projection):

    norm = "BatchNorm" if use_bn else "Identity"

    operations = [
        ("Input x", "#475569"),
        ("Conv 3x3", "#2563eb"),
        (norm, "#7c3aed"),
        ("ReLU", "#15803d"),
        ("Conv 3x3", "#2563eb"),
        (norm, "#7c3aed")
    ]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'viewBox="0 0 600 650">'
    ]

    for i, (label, color) in enumerate(operations):

        y = 15 + i * 75

        parts.append(
            f'<rect x="45" y="{y}" width="280" '
            f'height="52" rx="8" fill="{color}"/>'
            f'<text x="185" y="{y + 32}" '
            f'font-family="Arial" font-size="17" '
            f'fill="white" text-anchor="middle">'
            f'{label}</text>'
        )

        parts.append(
            f'<path d="M185 {y + 52} V{y + 75}" '
            f'stroke="#94a3b8" stroke-width="2"/>'
        )

    if use_residual:

        shortcut = (
            "Conv 1x1, stride 2"
            if projection else "Identity shortcut"
        )

        parts.append(
            '<path d="M325 41 H460 V200" '
            'fill="none" stroke="#f59e0b" '
            'stroke-width="3"/>'
        )

        parts.append(
            '<rect x="350" y="200" width="230" '
            'height="70" rx="8" fill="#b45309"/>'
            '<text x="465" y="228" font-size="15" '
            'font-family="Arial" fill="white" '
            'text-anchor="middle">'
            f'{shortcut}</text>'
        )

        extra = (
            norm if projection else "S(x) = x"
        )

        parts.append(
            '<text x="465" y="250" font-size="14" '
            'font-family="Arial" fill="white" '
            'text-anchor="middle">'
            f'{extra}</text>'
            '<path d="M465 270 V480 H205" '
            'fill="none" stroke="#f59e0b" '
            'stroke-width="3"/>'
            '<circle cx="185" cy="480" r="20" '
            'fill="#b45309"/>'
            '<text x="185" y="487" font-size="24" '
            'fill="white" text-anchor="middle">+</text>'
            '<path d="M185 500 V525" '
            'stroke="#94a3b8" stroke-width="2"/>'
        )

    else:

        parts.append(
            '<path d="M185 465 V525" '
            'stroke="#94a3b8" stroke-width="2"/>'
            '<text x="450" y="250" '
            'font-size="17" font-family="Arial" '
            'fill="#94a3b8" text-anchor="middle">'
            'No residual shortcut</text>'
        )

    parts.append(
        '<rect x="45" y="525" width="280" '
        'height="52" rx="8" fill="#15803d"/>'
        '<text x="185" y="557" font-size="17" '
        'font-family="Arial" fill="white" '
        'text-anchor="middle">ReLU</text>'
        '<path d="M185 577 V600" '
        'stroke="#94a3b8" stroke-width="2"/>'
        '<text x="185" y="625" font-size="17" '
        'font-family="Arial" fill="#94a3b8" '
        'text-anchor="middle">Output</text>'
        '</svg>'
    )

    return "".join(parts)


# ============================================================
# 10. Read actual experimental results
# ============================================================

@st.cache_data
def load_performance():

    return pd.read_csv(
        ROOT / "results"
        / "final_performance_efficiency_comparison.csv"
    )


# ============================================================
# 11. Main interactive architecture explorer
# ============================================================

def render_architecture_explorer():

    st.header("Model Architecture Explorer")

    st.caption(
        "Explore all seven trained model architectures, "
        "tensor dimensions, parameter calculations "
        "and experimental findings."
    )

    name = st.selectbox(
        "Select model architecture",
        list(MODEL_LABELS),
        index=1,
        format_func=lambda x: MODEL_LABELS[x],
        key="architecture_model"
    )

    st.subheader(MODEL_LABELS[name])

    st.write(MODEL_DESCRIPTIONS[name])

    flags = component_flags(name)

    records, total_params = inspect_architecture(name)

    performance = load_performance()

    row = performance.loc[
        performance["Experiment"] == name
    ].iloc[0]

    assert total_params == int(row["Parameters"])

    # --------------------------------------------------------
    # Performance metrics
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Trainable Parameters",
        f"{total_params:,}"
    )

    c2.metric(
        "Computational Cost",
        f'{row["MMACs"]:.2f} MMACs'
    )

    c3.metric(
        "Clean Accuracy",
        f'{row["CleanAccuracy"] * 100:.2f}%'
    )

    c4.metric(
        "Corrupted Macro F1",
        f'{row["MeanCorruptionMacroF1"] * 100:.2f}%'
    )

    # --------------------------------------------------------
    # Component flags
    # --------------------------------------------------------

    st.subheader("Model Components")

    cols = st.columns(4)

    for col, (component, enabled) in zip(
        cols, flags.items()
    ):

        col.metric(
            component,
            "Enabled" if enabled else "Disabled"
        )

    if name == "A3_no_corruption":

        st.info(
            "A3 and A0 have identical architectures "
            "and parameter counts. Only their "
            "training augmentation differs."
        )

    if name == "A2_no_batchnorm":

        st.info(
            "A2 was selected using validation macro F1. "
            "A0 achieved the highest observed clean "
            "and mean corrupted test macro F1."
        )

    # --------------------------------------------------------
    # Interactive architecture diagram
    # --------------------------------------------------------

    st.divider()

    st.subheader("Interactive Architecture Diagram")

    stages = get_stages(name)

    selected = st.selectbox(
        "Highlight and inspect a network stage",
        list(range(len(stages))),
        format_func=lambda i: (
            f"{i + 1}. {stages[i][0]}"
        ),
        key=f"architecture_stage_{name}"
    )

    left, right = st.columns([1, 1])

    with left:

        st.image(
            architecture_svg(stages, selected),
            width="stretch"
        )

    with right:

        title, shape, description = stages[selected]

        st.markdown(f"### {title}")

        st.metric("Output Dimensions", shape)

        st.write(description)

        st.caption(
            "Tensor dimensions exclude the batch dimension."
        )

        st.markdown("#### Complete Tensor Flow")

        st.dataframe(
            pd.DataFrame([
                {
                    "Stage": stage[0],
                    "Output": stage[1]
                }
                for stage in stages
            ]),
            hide_index=True,
            width="stretch"
        )

    # --------------------------------------------------------
    # Internal residual block explorer
    # --------------------------------------------------------

    if name != "baseline_cnn":

        st.divider()

        st.subheader("Internal Block Explorer")

        block_type = st.radio(
            "Block type",
            [
                "Same-resolution block",
                "Downsampling block"
            ],
            horizontal=True,
            key=f"block_type_{name}"
        )

        projection = (
            block_type == "Downsampling block"
        )

        left, right = st.columns(2)

        with left:

            st.image(
                residual_svg(
                    flags["Residual"],
                    flags["BatchNorm"],
                    projection
                ),
                width="stretch"
            )

        with right:

            if flags["Residual"]:

                st.latex(
                    r"y=\operatorname{ReLU}(F(x)+S(x))"
                )

                if projection:

                    st.write(
                        "The shortcut uses a 1x1 "
                        "convolution with stride 2 "
                        "to match spatial dimensions "
                        "and output channels."
                    )

                    st.latex(
                        r"S(x)=W_s*x"
                    )

                    if flags["BatchNorm"]:

                        st.caption(
                            "Batch normalization follows "
                            "the projection convolution."
                        )

                else:

                    st.write(
                        "The input and output dimensions "
                        "are identical, allowing an "
                        "identity shortcut."
                    )

                    st.latex(r"S(x)=x")

            else:

                st.latex(
                    r"y=\operatorname{ReLU}(F(x))"
                )

                st.write(
                    "The shortcut is completely removed. "
                    "Only the main convolutional path "
                    "contributes to the output."
                )

            st.markdown("#### Convolution output size")

            st.latex(
                r"H_{out}="
                r"\left\lfloor"
                r"\frac{H_{in}+2P-K}{S}"
                r"\right\rfloor+1"
            )

            st.caption(
                "Formula shown for dilation = 1."
            )

            if projection:

                st.write(
                    "The first 3x3 convolution uses "
                    "stride 2 and padding 1."
                )

                st.latex(
                    r"\left\lfloor"
                    r"\frac{32+2-3}{2}"
                    r"\right\rfloor+1=16"
                )

            else:

                st.latex(
                    r"\frac{32+2-3}{1}+1=32"
                )

    # --------------------------------------------------------
    # Actual layer-wise inspection
    # --------------------------------------------------------

    st.divider()

    st.subheader("Actual PyTorch Layer Inspection")

    st.caption(
        "Shapes are measured using a dummy forward pass "
        "through the real model definition. No trained "
        "checkpoint is loaded for this inspection."
    )

    frame = pd.DataFrame(records)

    st.dataframe(
        frame[[
            "Layer",
            "Operation",
            "Input Shape",
            "Output Shape",
            "Parameters"
        ]],
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Rows follow execution order. Residual additions "
        "and functional operations are not separate "
        "leaf-module rows. Reused modules can appear "
        "multiple times."
    )

    layer_index = st.selectbox(
        "Inspect mathematical details of a layer",
        list(range(len(records))),
        format_func=lambda i: (
            records[i]["Layer"]
            + " — "
            + records[i]["Operation"]
        ),
        key=f"architecture_leaf_{name}"
    )

    item = records[layer_index]

    st.markdown(f'### {item["Layer"]}')

    c1, c2, c3 = st.columns(3)

    c1.metric("Input", item["Input Shape"])
    c2.metric("Output", item["Output Shape"])

    c3.metric(
        "Parameters",
        f'{item["Parameters"]:,}'
    )

    st.write(item["Description"])

    st.markdown("**Parameter calculation**")

    st.code(
        item["Formula"],
        language="text"
    )

    st.success(
        f"Verified total trainable parameters: "
        f"{total_params:,}"
    )

    # --------------------------------------------------------
    # Classifier parameter comparison
    # --------------------------------------------------------

    st.divider()

    st.subheader("Classifier Parameter Calculation")

    if name == "resnet18":

        features = 512

    elif flags["GAP"]:

        features = 128

    else:

        features = 8192

    st.latex(
        r"N_{params}=N_{in}N_{out}+N_{out}"
    )

    st.latex(
        f"({features}\\times43)+43"
        f"={features * 43 + 43}"
    )

    if name == "A4_no_gap":

        st.warning(
            "Removing GAP increases classifier "
            "parameters from 5,547 to 352,299."
        )

    # --------------------------------------------------------
    # Experimental comparison
    # --------------------------------------------------------

    st.divider()

    st.subheader("Comparison Against Full Model A0")

    reference = performance.loc[
        performance["Experiment"] == "A0_full_model"
    ].iloc[0]

    metrics = [
        (
            "Clean Macro F1",
            "CleanMacroF1"
        ),
        (
            "Corrupted Macro F1",
            "MeanCorruptionMacroF1"
        )
    ]

    cols = st.columns(2)

    for col, (label, field) in zip(cols, metrics):

        value = float(row[field]) * 100

        delta = (
            float(row[field])
            - float(reference[field])
        ) * 100

        col.metric(
            label,
            f"{value:.2f}%",
            f"{delta:+.2f} pp vs A0"
        )

    comparison = pd.DataFrame({
        "Metric": [
            "Clean Accuracy",
            "Clean Macro F1",
            "Corrupted Accuracy",
            "Corrupted Macro F1"
        ],
        "Selected Model": [
            row["CleanAccuracy"] * 100,
            row["CleanMacroF1"] * 100,
            row["MeanCorruptionAccuracy"] * 100,
            row["MeanCorruptionMacroF1"] * 100
        ],
        "Full Model A0": [
            reference["CleanAccuracy"] * 100,
            reference["CleanMacroF1"] * 100,
            reference["MeanCorruptionAccuracy"] * 100,
            reference["MeanCorruptionMacroF1"] * 100
        ]
    })

    st.bar_chart(
        comparison.set_index("Metric")
    )

    # --------------------------------------------------------
    # All-model component comparison
    # --------------------------------------------------------

    st.divider()

    st.subheader("All Seven Models at a Glance")

    component_rows = []

    for key, label in MODEL_LABELS.items():

        cfg = component_flags(key)

        component_rows.append({
            "Model": label,
            **{
                k: "Yes" if v else "No"
                for k, v in cfg.items()
            }
        })

    st.dataframe(
        pd.DataFrame(component_rows),
        hide_index=True,
        width="stretch"
    )

    st.subheader("Resource Efficiency Comparison")

    resources = performance[[
        "Experiment",
        "Parameters",
        "MMACs",
        "CheckpointMiB"
    ]].copy()

    resources["Model"] = resources[
        "Experiment"
    ].map(MODEL_LABELS)

    st.dataframe(
        resources[[
            "Model",
            "Parameters",
            "MMACs",
            "CheckpointMiB"
        ]].round(3),
        hide_index=True,
        width="stretch"
    )

    chart_metric = st.selectbox(
        "Select resource metric",
        ["Parameters", "MMACs", "CheckpointMiB"],
        key="architecture_resource_metric"
    )

    st.bar_chart(
        resources.set_index("Model")[chart_metric],
        horizontal=True
    )

    st.caption(
        "All experimental metrics come from the saved "
        "research results. Architecture inspection does "
        "not perform training or test-set evaluation."
    )
