import numpy as np

from rice_detector.indices import compute_vegetation_indices, compute_water_soil_masks


def test_green_patch_has_high_exg():
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[:, :] = (40, 160, 60)  # BGR: strongly green
    exg, exgr = compute_vegetation_indices(img)
    assert exg.mean() > 0.15
    assert exgr.mean() > 0.1


def test_brown_soil_has_low_exg():
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[:, :] = (60, 100, 150)  # BGR: brownish soil
    exg, _ = compute_vegetation_indices(img)
    assert exg.mean() < 0.1


def test_water_soil_masks_are_mutually_exclusive():
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[:10, :] = (140, 90, 60)   # darker, blue-leaning -> water-ish
    img[10:, :] = (60, 110, 150)  # brighter, brownish -> soil-ish
    veg_mask = np.zeros((20, 20), dtype=bool)  # no vegetation for this test

    water_mask, soil_mask = compute_water_soil_masks(img, veg_mask)
    assert not np.any(water_mask & soil_mask)
    assert np.all(water_mask | soil_mask)  # every non-veg pixel classified as one or the other
