
import sys
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from utils.inference import (
    ROOT,
    DEVICE,
    MODEL_NAMES,
    CORRUPTIONS,
    load_model,
    prepare_image,
    make_tensor,
    corrupt_image,
    predict,
    gradcam,
    sha256_file
)

reference_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])

references = np.load(
    reference_path,
    allow_pickle=False
)

images = references["images"]
labels = references["labels"]

assert DEVICE.type == "cpu"

print("\nISOLATED CPU VERIFICATION")
print("=" * 75)

print("PyTorch version:", torch.__version__)
print("Inference device:", DEVICE)
print("CPU threads:", torch.get_num_threads())
print("Project root:", ROOT)

with open(
    ROOT / "configs" / "final_evaluation_protocol.json"
) as f:

    protocol = json.load(f)

# ------------------------------------------------------------
# A. Preprocessing verification
# ------------------------------------------------------------

for image in images:

    prepared = prepare_image(
        Image.fromarray(image)
    )

    assert np.array_equal(
        prepared,
        image
    )

    tensor = make_tensor(prepared)

    assert tuple(tensor.shape) == (
        1, 3, 32, 32
    )

    assert torch.isfinite(tensor).all()

print("\n[PASS] Preprocessing verification")

# ------------------------------------------------------------
# B. Corruption verification
# ------------------------------------------------------------

corruption_records = []

print("\nCORRUPTION VERIFICATION")
print("-" * 75)

for name, corruption_type in CORRUPTIONS.items():

    if corruption_type is None:
        continue

    for severity in [1, 2, 3]:

        actual = corrupt_image(
            images[0],
            name,
            severity,
            42
        )

        expected = references[
            f"corruption__{corruption_type}__{severity}"
        ]

        identical = np.array_equal(
            actual,
            expected
        )

        max_difference = int(
            np.abs(
                actual.astype(np.int32)
                - expected.astype(np.int32)
            ).max()
        )

        assert identical, (
            f"Corruption mismatch: {name}, {severity}"
        )

        corruption_records.append({
            "Corruption": name,
            "Severity": severity,
            "PixelIdentical": bool(identical),
            "MaxPixelDifference": max_difference
        })

        print(
            f"[PASS] {name:20s} "
            f"Severity {severity}"
        )

# ------------------------------------------------------------
# C. Model state fingerprint
# ------------------------------------------------------------

def model_state_hash(model):

    h = hashlib.sha256()

    for name, tensor in model.state_dict().items():

        h.update(name.encode())

        array = (
            tensor.detach()
            .cpu()
            .contiguous()
            .numpy()
        )

        h.update(array.tobytes())

    return h.hexdigest()

# ------------------------------------------------------------
# D. Model inference and Grad-CAM verification
# ------------------------------------------------------------

model_records = []

print("\nMODEL VERIFICATION")
print("=" * 75)

for name in MODEL_NAMES:

    print(f"\nMODEL: {name}")
    print("-" * 75)

    checkpoint_path = (
        ROOT / "checkpoints" / f"{name}.pth"
    )

    expected_hash = (
        protocol["checkpoint_sha256"][name]
    )

    assert sha256_file(
        checkpoint_path
    ) == expected_hash

    load_start = time.perf_counter()

    model = load_model(name)

    load_seconds = (
        time.perf_counter() - load_start
    )

    assert not model.training

    assert all(
        parameter.device.type == "cpu"
        for parameter in model.parameters()
    )

    before_hash = model_state_hash(model)

    predictions = []
    probabilities = []
    latencies = []

    # Warm-up
    for _ in range(3):
        predict(model, images[0])

    for image in images:

        result = predict(
            model,
            image
        )

        predictions.append(
            result["class_id"]
        )

        probabilities.append(
            result["probabilities"]
        )

        latencies.append(
            result["latency_ms"]
        )

    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)

    assert probabilities.shape == (
        len(images), 43
    )

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6
    )

    expected_predictions = references[
        f"{name}_predictions"
    ].reshape(-1)

    expected_probabilities = references[
        f"{name}_probabilities"
    ]

    agreement = float(
        np.mean(
            predictions == expected_predictions
        )
    )

    max_probability_difference = float(
        np.abs(
            probabilities - expected_probabilities
        ).max()
    )

    mean_probability_difference = float(
        np.abs(
            probabilities - expected_probabilities
        ).mean()
    )

    assert agreement == 1.0, (
        f"Prediction mismatch: {name}"
    )

    assert max_probability_difference < 0.001, (
        f"Probability mismatch: {name}"
    )

    # Test Grad-CAM on a clean and a corrupted image.
    gradcam_count = 0
    nonzero_count = 0

    cam_images = [
        images[0],
        corrupt_image(
            images[0],
            "Occlusion",
            3,
            42
        )
    ]

    for cam_image in cam_images:

        prediction = predict(
            model,
            cam_image
        )

        cam_result = gradcam(
            model,
            cam_image
        )

        heatmap = cam_result["heatmap"]

        assert heatmap.shape == (32, 32)
        assert np.isfinite(heatmap).all()

        assert heatmap.min() >= 0
        assert heatmap.max() <= 1.000001

        assert cam_result[
            "predicted_class"
        ] == prediction["class_id"]

        assert cam_result[
            "overlay"
        ].size == (256, 256)

        gradcam_count += 1

        nonzero_count += int(
            heatmap.max() > 0
        )

    after_hash = model_state_hash(model)

    assert before_hash == after_hash, (
        f"Model state modified: {name}"
    )

    assert sha256_file(
        checkpoint_path
    ) == expected_hash

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    state_memory = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    ) / 1024**2

    model_records.append({
        "Experiment": name,
        "Model": MODEL_NAMES[name],
        "VerificationImages": len(images),
        "PredictionAgreementPercent": agreement * 100,
        "MaxProbabilityDifference": max_probability_difference,
        "MeanProbabilityDifference": mean_probability_difference,
        "VerificationSampleAccuracy": float(
            np.mean(predictions == labels)
        ),
        "Parameters": parameters,
        "ModelStateMemoryMiB": state_memory,
        "MeanLatencyMs": float(np.mean(latencies)),
        "MedianLatencyMs": float(np.median(latencies)),
        "ModelLoadSeconds": load_seconds,
        "GradCAMTestsPassed": gradcam_count,
        "NonzeroGradCAMMaps": nonzero_count,
        "WeightsUnchanged": True,
        "CheckpointVerified": True
    })

    print(
        "Prediction agreement:",
        f"{agreement * 100:.2f}%"
    )

    print(
        "Maximum probability difference:",
        f"{max_probability_difference:.8f}"
    )

    print(
        "Mean CPU latency:",
        f"{np.mean(latencies):.3f} ms"
    )

    print("Grad-CAM tests passed:", gradcam_count)
    print("Nonzero Grad-CAM maps:", nonzero_count)
    print("Model weights unchanged: YES")
    print("Checkpoint integrity: PASSED")

    del model

# ------------------------------------------------------------
# E. Save verification results
# ------------------------------------------------------------

model_df = pd.DataFrame(model_records)

corruption_df = pd.DataFrame(
    corruption_records
)

model_df.to_csv(
    output_path / "deployment_model_verification.csv",
    index=False
)

corruption_df.to_csv(
    output_path / "deployment_corruption_verification.csv",
    index=False
)

summary = {
    "verified_models": len(model_df),
    "verification_images_per_model": len(images),
    "covered_classes": len(np.unique(labels)),
    "verified_predictions": int(
        len(model_df) * len(images)
    ),
    "all_predictions_identical": bool(
        (
            model_df["PredictionAgreementPercent"] == 100
        ).all()
    ),
    "maximum_probability_difference": float(
        model_df["MaxProbabilityDifference"].max()
    ),
    "verified_corruption_conditions": len(corruption_df),
    "all_corruptions_pixel_identical": bool(
        corruption_df["PixelIdentical"].all()
    ),
    "gradcam_tests_passed": int(
        model_df["GradCAMTestsPassed"].sum()
    ),
    "nonzero_gradcam_maps": int(
        model_df["NonzeroGradCAMMaps"].sum()
    ),
    "total_model_state_memory_mib": float(
        model_df["ModelStateMemoryMiB"].sum()
    ),
    "all_weights_unchanged": bool(
        model_df["WeightsUnchanged"].all()
    ),
    "checkpoint_integrity_verified": True,
    "device": str(DEVICE),
    "pytorch_version": torch.__version__,
    "new_training_performed": False
}

with open(
    output_path / "deployment_verification_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )

print("\n" + "=" * 75)
print("ISOLATED VERIFICATION COMPLETED")
print("=" * 75)

print(json.dumps(summary, indent=4))
