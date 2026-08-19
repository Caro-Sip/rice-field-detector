"""Load tunable thresholds from configs/thresholds.yaml.

Keeping these out of code means field calibration (Phase 2 of the
project plan) is a config edit, not a code change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "thresholds.yaml"


@dataclass
class DetectorConfig:
    veg_threshold: float = 0.06
    sprout_threshold: float = 0.08
    tile_rows: int = 4
    tile_cols: int = 4

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> "DetectorConfig":
        path = Path(path)
        if not path.exists():
            return cls()
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(
            veg_threshold=data.get("veg_threshold", cls.veg_threshold),
            sprout_threshold=data.get("sprout_threshold", cls.sprout_threshold),
            tile_rows=data.get("tile_rows", cls.tile_rows),
            tile_cols=data.get("tile_cols", cls.tile_cols),
        )
