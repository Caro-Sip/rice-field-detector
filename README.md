# rice-detector

Rule-based detection of rice-field planting stage from drone RGB imagery.
Classifies each section of a field image as:

- `not_prepped_bare_soil` — dry, untilled soil
- `prepped_flooded_no_sprout` — tilled/flooded paddy, ready but not yet planted
- `planted_sprouted` — green rice stems/seedlings visible

This is a **v1 rule-based baseline** using Excess Green (ExG) and
Excess Green minus Excess Red (ExGR) vegetation indices computed
directly from RGB pixels — no labeled training data required. See
"Roadmap" below for the planned upgrade path once labeled data exists.

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

## Usage

```bash
rice-detector --image field.jpg --out outputs/
```

or without installing as a package:

```bash
python -m rice_detector.cli --image field.jpg --out outputs/
```

Outputs:
- `outputs/overlay.png` — annotated image with per-section classification
- `outputs/report.json` — structured per-tile results (coverage %, confidence, stage)

## Configuration

Detection thresholds live in `configs/thresholds.yaml`, not in code —
edit that file to calibrate against real imagery. See the comments in
that file for a calibration walkthrough.

## Project layout

```
src/rice_detector/    # package source
  indices.py          # ExG/ExGR + water/soil index computation
  classify.py         # per-tile classification + stage decision rule
  tiling.py           # image grid splitting
  config.py           # loads configs/thresholds.yaml
  pipeline.py          # ties it together: load -> tile -> classify -> annotate
  cli.py              # command-line entrypoint
tests/                # pytest unit tests (mirrors src/ layout)
configs/              # tunable thresholds (no code changes needed to calibrate)
data/                 # drone imagery (gitignored -- not committed)
  raw/                # untouched drone captures
  labeled/            # growing labeled dataset for future ML phase
outputs/              # generated overlays + reports (gitignored)
```

## Running tests

```bash
pytest
```

## Roadmap

1. **Now:** rule-based ExG/ExGR classification (this repo).
2. **Calibration:** once real drone imagery exists, tune
   `configs/thresholds.yaml` against known examples.
3. **Passive labeling:** every classification made in normal use is a
   candidate label — save corrected results into `data/labeled/` as
   your team reviews output.
4. **Lightweight ML:** once a few hundred labeled tiles exist, train a
   small classifier (e.g. `RandomForestClassifier`) on features like
   `green_coverage`, `water_coverage`, `mean_exg`.
5. **CNN (optional):** only if accuracy needs outstrip what the
   simpler model gives, once a large labeled dataset exists.
