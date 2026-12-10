
import json
import time
import hashlib
import threading

from pathlib import Path

import numpy as np
import torch
import cv2

from PIL import Image
from torchvision import transforms

from models.baseline_cnn import BaselineCNN

from models.lightweight_residual_cnn import (
    LightweightResidualCNN
)

from models.adapted_resnet18 import AdaptedResNet18

from utils.corruptions import apply_corruption

ROOT = Path(__file__).resolve().parents[1]

DEVICE = torch.device("cpu")

torch.set_num_threads(1)

LOCK = threading.RLock()

with open(ROOT / "configs" / "runtime_config.json") as f:
    CONFIG = json.load(f)

with open(
    ROOT / "configs" / "final_evaluation_protocol.json"
) as f:
    PROTOCOL = json.load(f)

CLASS_NAMES = {
    int(k): v
    for k, v in CONFIG["class_names"].items()
}

MODEL_NAMES = {
    "baseline_cnn": "Baseline — Standard CNN",
    "A0_full_model": "A0 — Full Lightweight Residual CNN",
    "A1_no_residual": "A1 — CNN Without Skip Connections",
    "A2_no_batchnorm": "A2 — Residual CNN Without BatchNorm",
    "A3_no_corruption": "A3 — Residual CNN With Standard Training",
    "A4_no_gap": "A4 — Residual CNN With Flatten Classifier",
    "resnet18": "Reference — Adapted ResNet-18"
}

CORRUPTIONS = {
    "None": None,
    "Motion Blur": "motion_blur",
    "Low Light": "low_light",
    "Gaussian Noise": "gaussian_noise",
    "Fog": "fog",
    "Occlusion": "occlusion"
}

EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=CONFIG["mean"],
        std=CONFIG["std"]
    )
])


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def load_model(name):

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

    path = ROOT / "checkpoints" / f"{name}.pth"

    assert sha256_file(path) == (
        PROTOCOL["checkpoint_sha256"][name]
    ), f"Checkpoint integrity failure: {name}"

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["trained"] is True
    assert checkpoint["experiment"] == name

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    return model.to(DEVICE).float().eval()


def prepare_image(image):

    return np.asarray(
        image.convert("RGB").resize(
            (32, 32),
            Image.Resampling.BILINEAR
        ),
        dtype=np.uint8
    ).copy()


def make_tensor(image):

    return EVAL_TRANSFORM(
        Image.fromarray(image)
    ).unsqueeze(0).to(DEVICE)


def corrupt_image(image, corruption, severity, seed):

    corruption_type = CORRUPTIONS[corruption]

    if corruption_type is None:
        return image.copy()

    rng = np.random.default_rng(int(seed))

    result = apply_corruption(
        image.copy(),
        corruption_type,
        int(severity),
        rng=rng
    )

    return np.asarray(result, dtype=np.uint8)


@torch.inference_mode()
def predict(model, image):

    tensor = make_tensor(image)

    start = time.perf_counter()

    logits = model(tensor)

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    probabilities = torch.softmax(
        logits, dim=1
    )[0].cpu().numpy()

    indices = np.argsort(-probabilities)[:5]

    class_id = int(indices[0])

    return {
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "confidence": float(probabilities[class_id]),
        "probabilities": probabilities,
        "latency_ms": latency_ms,
        "top5": [
            {
                "Class": CLASS_NAMES[int(i)],
                "Probability": float(probabilities[i])
            }
            for i in indices
        ]
    }


def find_target_layer(model):

    if hasattr(model, "stage3"):

        candidates = [
            (f"stage3.{name}", module)
            for name, module in
            model.stage3.named_modules()
            if isinstance(module, torch.nn.Conv2d)
            and module.kernel_size != (1, 1)
        ]

    else:

        candidates = [
            (name, module)
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Conv2d)
            and module.kernel_size != (1, 1)
        ]

    return candidates[-1]


@torch.enable_grad()
def gradcam(model, image, target_class=None):

    layer_name, target_layer = find_target_layer(model)

    captured = {}

    def forward_hook(module, inputs, output):

        captured["activations"] = output.detach().clone()

        def gradient_hook(gradient):
            captured["gradients"] = gradient.detach()

        output.register_hook(gradient_hook)

    handle = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        model.eval()
        model.zero_grad(set_to_none=True)

        tensor = make_tensor(image)
        tensor.requires_grad_(True)

        logits = model(tensor)

        predicted_class = int(
            logits.argmax(dim=1).item()
        )

        if target_class is None:
            target_class = predicted_class

        logits[0, int(target_class)].backward()

        activations = captured["activations"][0]
        gradients = captured["gradients"][0]

        weights = gradients.mean(
            dim=(1, 2),
            keepdim=True
        )

        cam = torch.relu(
            (weights * activations).sum(dim=0)
        )

        cam = torch.nn.functional.interpolate(
            cam[None, None],
            size=(32, 32),
            mode="bilinear",
            align_corners=False
        )[0, 0]

        cam = cam - cam.min()

        if cam.max().item() > 0:
            cam = cam / cam.max()

        heatmap = cam.detach().cpu().numpy()

        colored = cv2.applyColorMap(
            np.uint8(255 * heatmap),
            cv2.COLORMAP_JET
        )

        colored = cv2.cvtColor(
            colored,
            cv2.COLOR_BGR2RGB
        )

        overlay = cv2.addWeighted(
            image, 0.55,
            colored, 0.45,
            0
        )

        return {
            "overlay": Image.fromarray(overlay).resize(
                (256, 256),
                Image.Resampling.BILINEAR
            ),
            "heatmap": heatmap,
            "target_layer": layer_name,
            "predicted_class": predicted_class
        }

    finally:

        handle.remove()
        model.zero_grad(set_to_none=True)
