"""Split a large drone image into a grid of sections for per-tile classification."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def tile_image(image: np.ndarray, n_rows: int, n_cols: int
               ) -> List[Tuple[int, int, int, int, int, int]]:
    """Return list of (row, col, x, y, w, h) tile coordinates covering the image."""
    H, W = image.shape[:2]
    tile_h, tile_w = H // n_rows, W // n_cols
    tiles = []
    for row in range(n_rows):
        for col in range(n_cols):
            x, y = col * tile_w, row * tile_h
            w = tile_w if col < n_cols - 1 else W - x
            h = tile_h if row < n_rows - 1 else H - y
            tiles.append((row, col, x, y, w, h))
    return tiles
