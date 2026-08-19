"""Command-line entrypoint: python -m rice_detector.cli --image field.jpg --out results/"""

from __future__ import annotations

import argparse
import json
import os

import cv2

from .config import DetectorConfig
from .pipeline import analyze_field_image, results_to_dicts


def main():
    parser = argparse.ArgumentParser(
        description="Detect rice field planting stage from drone RGB imagery."
    )
    parser.add_argument("--image", required=True, help="Path to input drone image (jpg/png).")
    parser.add_argument("--config", default=None,
                         help="Path to thresholds.yaml (defaults to configs/thresholds.yaml).")
    parser.add_argument("--tiles", nargs=2, type=int, default=None, metavar=("ROWS", "COLS"),
                         help="Override grid size from config.")
    parser.add_argument("--out", default="outputs", help="Output directory for overlay + report.")
    args = parser.parse_args()

    config = DetectorConfig.from_yaml(args.config) if args.config else DetectorConfig.from_yaml()
    if args.tiles:
        config.tile_rows, config.tile_cols = args.tiles

    os.makedirs(args.out, exist_ok=True)

    overlay, results = analyze_field_image(args.image, config)

    overlay_path = os.path.join(args.out, "overlay.png")
    report_path = os.path.join(args.out, "report.json")

    cv2.imwrite(overlay_path, overlay)
    with open(report_path, "w") as f:
        json.dump(results_to_dicts(results), f, indent=2, default=str)

    counts = {}
    for r in results:
        counts[r.stage.value] = counts.get(r.stage.value, 0) + 1

    print(f"Analyzed {len(results)} tiles from {args.image}")
    for stage, count in counts.items():
        print(f"  {stage}: {count} tile(s)")
    print(f"\nOverlay image: {overlay_path}")
    print(f"Detailed report: {report_path}")


if __name__ == "__main__":
    main()
