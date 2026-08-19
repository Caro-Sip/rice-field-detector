import cv2
import numpy as np
import pytest

from rice_detector.config import DetectorConfig
from rice_detector.pipeline import analyze_field_image


@pytest.fixture
def synthetic_field(tmp_path):
    """4-quadrant image: soil, water, sprouted green, soil."""
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    img[0:200, 0:200] = (60, 100, 150)   # bare soil
    img[0:200, 200:400] = (140, 90, 60)  # water
    img[200:400, 0:200] = (40, 160, 60)  # sprouted green
    img[200:400, 200:400] = (70, 110, 140)  # bare soil

    path = tmp_path / "synthetic_field.jpg"
    cv2.imwrite(str(path), img)
    return str(path)


def test_analyze_field_image_classifies_quadrants(synthetic_field):
    config = DetectorConfig(veg_threshold=0.06, sprout_threshold=0.08, tile_rows=2, tile_cols=2)
    overlay, results = analyze_field_image(synthetic_field, config)

    assert overlay.shape == (400, 400, 3)
    assert len(results) == 4

    stages = {r.stage.value for r in results}
    assert "planted_sprouted" in stages
    assert "not_prepped_bare_soil" in stages or "prepped_flooded_no_sprout" in stages
