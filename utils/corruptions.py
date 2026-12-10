
import json
import cv2
import numpy as np
import math
import random

from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "configs" / "runtime_config.json") as f:
    CONFIG = json.load(f)

CORRUPTION_TYPES = CONFIG["corruption_types"]

CORRUPTION_CONFIG = {
    name: {
        int(k): v for k, v in values.items()
    }
    for name, values in
    CONFIG["corruption_config"].items()
}

SEVERITY_LEVELS = [1, 2, 3]
IMAGE_SIZE = CONFIG["image_size"]
SEED = CONFIG["seed"]


import numpy as np
import cv2 as cv2

def apply_motion_blur(image, severity, rng):

    kernel_size = CORRUPTION_CONFIG[
        "motion_blur"
    ][severity]

    kernel = np.zeros(

        (kernel_size, kernel_size),

        dtype=np.float32
    )

    center = kernel_size // 2

    kernel[center, :] = 1.0

    angle = float(rng.uniform(0, 180))

    rotation_matrix = cv2.getRotationMatrix2D(

        (center, center),

        angle,

        1.0
    )

    kernel = cv2.warpAffine(

        kernel,

        rotation_matrix,

        (kernel_size, kernel_size),

        flags=cv2.INTER_LINEAR
    )

    kernel /= kernel.sum()

    return cv2.filter2D(

        image,

        ddepth=-1,

        kernel=kernel,

        borderType=cv2.BORDER_REFLECT_101
    )


def to_uint8(image):

    return np.clip(
        np.rint(image), 0, 255
    ).astype(np.uint8)


def apply_low_light(image, severity, rng):

    factor = CORRUPTION_CONFIG[
        "low_light"
    ][severity]

    return to_uint8(

        image.astype(np.float32) * factor
    )


def apply_gaussian_noise(image, severity, rng):

    sigma = CORRUPTION_CONFIG[
        "gaussian_noise"
    ][severity]

    noise = rng.normal(

        0.0,

        sigma,

        size=image.shape
    )

    return to_uint8(

        image.astype(np.float32) + noise
    )


def apply_fog(image, severity, rng):

    beta = CORRUPTION_CONFIG[
        "fog"
    ][severity]

    return to_uint8(

        (1.0 - beta)

        * image.astype(np.float32)

        + beta * 255.0
    )


def apply_occlusion(image, severity, rng):

    occluded = image.copy()

    height, width = image.shape[:2]

    area_ratio = CORRUPTION_CONFIG[
        "occlusion"
    ][severity]

    patch_height = max(

        1,

        round(height * np.sqrt(area_ratio))
    )

    patch_width = max(

        1,

        round(width * np.sqrt(area_ratio))
    )

    top = int(

        rng.integers(
            0, height - patch_height + 1
        )
    )

    left = int(

        rng.integers(
            0, width - patch_width + 1
        )
    )

    occluded[

        top:top + patch_height,

        left:left + patch_width

    ] = 64

    return occluded


def apply_corruption(

    image,

    corruption_type,

    severity,

    rng=None
):

    if corruption_type not in CORRUPTION_FUNCTIONS:

        raise ValueError(corruption_type)

    if severity not in SEVERITY_LEVELS:

        raise ValueError(severity)

    if rng is None:

        rng = np.random.default_rng()

    image = np.asarray(
        image, dtype=np.uint8
    )

    corrupted = CORRUPTION_FUNCTIONS[
        corruption_type
    ](

        image,

        severity,

        rng
    )

    assert corrupted.shape == image.shape

    assert corrupted.dtype == np.uint8

    return corrupted


CORRUPTION_FUNCTIONS = {
    'motion_blur': apply_motion_blur,
    'low_light': apply_low_light,
    'gaussian_noise': apply_gaussian_noise,
    'fog': apply_fog,
    'occlusion': apply_occlusion,
}
