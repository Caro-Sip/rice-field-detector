"""RGB-only vegetation and water/soil index computations.

No near-infrared band is assumed (standard drone RGB camera), so we rely
on Excess Green (ExG) and Excess Green minus Excess Red (ExGR) as proxies
for live vegetation, plus an HSV-based heuristic to split non-vegetated
pixels into standing water vs. bare/dry soil.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def compute_vegetation_indices(bgr_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Excess Green (ExG) and Excess Green minus Excess Red (ExGR)
    from a BGR uint8 image. Returns float32 arrays, same H x W as input.
    """
    img = bgr_image.astype(np.float32) / 255.0
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    total = r + g + b + 1e-6
    r_n, g_n, b_n = r / total, g / total, b / total

    exg = 2 * g_n - r_n - b_n
    exr = 1.4 * r_n - g_n
    exgr = exg - exr

    return exg, exgr


def compute_water_soil_masks(bgr_image: np.ndarray, veg_mask: np.ndarray
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split non-vegetated pixels into standing water vs. bare/dry soil.

    Flooded paddy water tends to be darker, lower-saturation, and often
    reflects sky (higher blue ratio) compared to dry tilled soil, which
    is brighter and browner.
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)

    b = bgr_image[:, :, 0].astype(np.float32)
    g = bgr_image[:, :, 1].astype(np.float32)
    r = bgr_image[:, :, 2].astype(np.float32)
    blue_dominant = (b > r) & (b > g * 0.9)

    non_veg = ~veg_mask
    water_mask = non_veg & (((v < 110) & (s < 90)) | blue_dominant)
    soil_mask = non_veg & ~water_mask

    return water_mask, soil_mask
