"""End-to-end pipeline: load image -> tile -> classify each tile -> annotate."""

from __future__ import annotations

from dataclasses import asdict
from typing import List, Tuple

import cv2
import numpy as np

from .classify import FieldStage, TileResult, classify_tile, stage_from_coverage
from .config import DetectorConfig
from .tiling import tile_image

_COLOR_MAP = {
    FieldStage.NOT_PREPPED: (60, 60, 200),         # red-ish: bare soil, needs prep
    FieldStage.PREPPED_NO_SPROUT: (200, 180, 60),  # blue-ish: flooded/prepped
    FieldStage.PLANTED_SPROUTED: (60, 200, 60),    # green: planted
}


def analyze_field_image(image_path: str, config: DetectorConfig
                         ) -> Tuple[np.ndarray, List[TileResult]]:
    """
    Run the full pipeline on one drone image.

    Returns (annotated_overlay_image, list_of_tile_results).
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    overlay = image.copy()
    results: List[TileResult] = []

    for (row, col, x, y, w, h) in tile_image(image, config.tile_rows, config.tile_cols):
        tile = image[y:y + h, x:x + w]
        _, green_cov, water_cov, soil_cov, mean_exg = classify_tile(tile, config.veg_threshold)
        stage, confidence = stage_from_coverage(
            green_cov, water_cov, soil_cov, config.sprout_threshold
        )

        results.append(TileResult(
            row=row, col=col, x=x, y=y, w=w, h=h,
            green_coverage=round(green_cov, 4),
            water_coverage=round(water_cov, 4),
            soil_coverage=round(soil_cov, 4),
            mean_exg=round(mean_exg, 4),
            stage=stage,
            confidence=round(confidence, 3),
        ))

        color = _COLOR_MAP[stage]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        label = f"{stage.value} ({green_cov*100:.0f}%g)"
        # Get text size for the background rectangle
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        # Draw a dark, contrasting background rectangle
        cv2.rectangle(overlay, (x + 5, y + 20 - text_h - 2), 
                      (x + 5 + text_w, y + 20 + baseline - 2), (0, 0, 0), cv2.FILLED)
        # Draw main text
        cv2.putText(overlay, label, (x + 5, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    return overlay, results


def results_to_dicts(results: List[TileResult]) -> List[dict]:
    """Convenience helper for JSON serialization."""
    return [asdict(r) for r in results]
