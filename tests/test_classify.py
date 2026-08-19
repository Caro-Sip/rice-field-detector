import numpy as np

from rice_detector.classify import FieldStage, classify_tile, stage_from_coverage


def make_solid_tile(bgr_color, size=40):
    tile = np.zeros((size, size, 3), dtype=np.uint8)
    tile[:, :] = bgr_color
    return tile


def test_classify_tile_green_gives_high_coverage():
    tile = make_solid_tile((40, 160, 60))  # strongly green
    _, green_cov, _, _, _ = classify_tile(tile, veg_threshold=0.06)
    assert green_cov > 0.8


def test_classify_tile_soil_gives_low_green_coverage():
    tile = make_solid_tile((60, 100, 150))  # brownish soil
    _, green_cov, _, soil_cov, _ = classify_tile(tile, veg_threshold=0.06)
    assert green_cov < 0.1
    assert soil_cov > 0.5


def test_stage_from_coverage_planted():
    stage, confidence = stage_from_coverage(
        green_coverage=0.5, water_coverage=0.0, soil_coverage=0.5, sprout_threshold=0.08
    )
    assert stage == FieldStage.PLANTED_SPROUTED
    assert confidence > 0


def test_stage_from_coverage_not_prepped():
    stage, _ = stage_from_coverage(
        green_coverage=0.0, water_coverage=0.1, soil_coverage=0.9, sprout_threshold=0.08
    )
    assert stage == FieldStage.NOT_PREPPED


def test_stage_from_coverage_prepped_flooded():
    stage, _ = stage_from_coverage(
        green_coverage=0.0, water_coverage=0.9, soil_coverage=0.1, sprout_threshold=0.08
    )
    assert stage == FieldStage.PREPPED_NO_SPROUT
