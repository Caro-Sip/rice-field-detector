"""Per-tile classification: vegetation masking + planting-stage decision rule."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

import cv2
import numpy as np

from .indices import compute_vegetation_indices, compute_water_soil_masks


class FieldStage(str, Enum):
    NOT_PREPPED = "not_prepped_bare_soil"
    PREPPED_NO_SPROUT = "prepped_flooded_no_sprout"
    PLANTED_SPROUTED = "planted_sprouted"


@dataclass
class TileResult:
    row: int
    col: int
    x: int
    y: int
    w: int
    h: int
    green_coverage: float
    water_coverage: float
    soil_coverage: float
    mean_exg: float
    stage: FieldStage
    confidence: float


def classify_tile(bgr_tile: np.ndarray, veg_threshold: float
                   ) -> Tuple[np.ndarray, float, float, float, float]:
    """
    Classify a single image tile's vegetation/water/soil composition.

    Returns (veg_mask, green_coverage, water_coverage, soil_coverage, mean_exg).
    """
    exg, exgr = compute_vegetation_indices(bgr_tile)

    veg_mask = (exgr > veg_threshold) & (exg > veg_threshold)

    # Morphological opening to remove speckle noise
    veg_mask_u8 = (veg_mask.astype(np.uint8)) * 255
    kernel = np.ones((3, 3), np.uint8)
    veg_mask_u8 = cv2.morphologyEx(veg_mask_u8, cv2.MORPH_OPEN, kernel)
    veg_mask = veg_mask_u8 > 0

    water_mask, soil_mask = compute_water_soil_masks(bgr_tile, veg_mask)

    total_px = veg_mask.size
    green_coverage = float(veg_mask.sum()) / total_px
    water_coverage = float(water_mask.sum()) / total_px
    soil_coverage = float(soil_mask.sum()) / total_px
    mean_exg = float(exg.mean())

    return veg_mask, green_coverage, water_coverage, soil_coverage, mean_exg


def stage_from_coverage(green_coverage: float, water_coverage: float, soil_coverage: float,
                         sprout_threshold: float) -> Tuple[FieldStage, float]:
    """
    Apply the decision rule and return (stage, confidence).

    Confidence is the normalized distance of green_coverage from the
    sprout threshold -- tiles near the boundary get low confidence and
    should be flagged for manual review.
    """
    if green_coverage >= sprout_threshold:
        stage = FieldStage.PLANTED_SPROUTED
        margin = green_coverage - sprout_threshold
    else:
        if water_coverage > soil_coverage:
            stage = FieldStage.PREPPED_NO_SPROUT
        else:
            stage = FieldStage.NOT_PREPPED
        margin = sprout_threshold - green_coverage

    confidence = float(min(1.0, margin / max(sprout_threshold, 1e-6)))
    return stage, confidence
