"""Shared thread-safe PIL image normalization utilities for Phases 1 and 2."""

import threading

import numpy as np
from PIL import Image

# Python's warnings.catch_warnings() mutates the global filter list and is not thread-safe.
WARNINGS_LOCK: threading.Lock = threading.Lock()


def normalize_pil_mode_to_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL Image mode cleanly into 8-bit RGB without warnings or 16/32-bit clipping."""
    if image.mode == "RGB":
        return image
    if image.mode in ("I;16", "I;16L", "I;16B", "I;16N"):
        arr_16 = np.asarray(image)
        arr_8 = (arr_16 >> 8).astype(np.uint8)
        return Image.fromarray(arr_8, mode="L").convert("RGB")
    if image.mode == "I":
        arr_32 = np.asarray(image, dtype=np.int64)
        max_val = int(arr_32.max()) if arr_32.size else 0
        min_val = int(arr_32.min()) if arr_32.size else 0
        if min_val >= 0 and 255 < max_val <= 65535:
            arr_8 = (arr_32 >> 8).astype(np.uint8)
        elif max_val > 255 and max_val > min_val:
            scaled = (arr_32 - min_val) * (255.0 / float(max_val - min_val))
            arr_8 = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
        else:
            arr_8 = np.clip(arr_32, 0, 255).astype(np.uint8)
        return Image.fromarray(arr_8, mode="L").convert("RGB")
    if image.mode == "F":
        arr_f = np.asarray(image, dtype=np.float32)
        finite = np.nan_to_num(arr_f, nan=0.0, posinf=255.0, neginf=0.0)
        fmax = float(finite.max()) if finite.size else 0.0
        fmin = float(finite.min()) if finite.size else 0.0
        if 0.0 <= fmin and 0.0 < fmax <= 1.0:
            arr_8 = np.clip(finite * 255.0, 0.0, 255.0).astype(np.uint8)
        elif -1.0 <= fmin < 0.0 < fmax <= 1.0:
            arr_8 = np.clip(finite, 0.0, 1.0)
            arr_8 = (arr_8 * 255.0).astype(np.uint8)
        else:
            arr_8 = np.clip(finite, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr_8, mode="L").convert("RGB")
    if image.mode == "PA" or (image.mode == "P" and "transparency" in image.info):
        return image.convert("RGBA").convert("RGB")
    return image.convert("RGB")
