# Datasets: provenance, licensing & remapping

GeoVision never downloads data for you. Obtain each dataset from its official
source, comply with its license, and keep raw data out of Git (`data/` and
`*.tif/*.png` are git-ignored).

Every dataset is mapped into the canonical taxonomy (`configs/classes.yaml`) via
an explicit remap config. Mapping rules worth knowing:

- Classes a dataset does **not** label become `ignore_index` (255). We never
  fabricate labels — e.g. `walking_path` is only produced from datasets that
  actually annotate pedestrian paths (none of the three below do), and we never
  derive walking paths from roads.
- Semantic compromises (e.g. "agriculture" → `grassland`) are documented inline
  in the remap YAML.
- Splits are scene/region-aware to prevent geographic leakage.

## LoveDA

- **Source:** https://github.com/Junjue-Wang/LoveDA — Wang et al., *LoveDA: A
  Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation*
  (NeurIPS 2021 Datasets & Benchmarks).
- **License:** CC BY-NC 4.0 (non-commercial).
- **Native labels:** 0 no-data, 1 background, 2 building, 3 road, 4 water,
  5 barren, 6 forest, 7 agriculture.
- **Remap:** [`configs/remap/loveda.yaml`](../configs/remap/loveda.yaml).
  `agriculture → grassland`, `forest → vegetation`. Splits reuse the official
  Train/Val folders (Rural + Urban domains). The official Test set has no public
  labels and is skipped by the manifest builder.

## LandCover.ai

- **Source:** https://landcover.ai.linuxpolska.com/ — Boguszewski et al.,
  *LandCover.ai* (CVPRW 2021).
- **License:** CC BY-NC-SA 4.0 (check current terms).
- **Native labels:** 0 background, 1 building, 2 woodland, 3 water, 4 road.
- **Remap:** [`configs/remap/landcover_ai.yaml`](../configs/remap/landcover_ai.yaml).
  `woodland → vegetation`. Splits reuse the official `train.txt/val.txt/test.txt`
  tile lists.

## DeepGlobe Land Cover

- **Source:** https://competitions.codalab.org/competitions/18468 — Demir et al.,
  *DeepGlobe 2018* (CVPRW 2018).
- **License:** research use per the challenge terms.
- **Native labels (RGB-encoded):** urban_land, agriculture, rangeland, forest,
  water, barren, unknown(→ignore).
- **Remap:** [`configs/remap/deepglobe.yaml`](../configs/remap/deepglobe.yaml).
  `urban_land → building`, `agriculture`+`rangeland → grassland`,
  `forest → vegetation`. Only the challenge `train` split carries masks, so the
  manifest builder splits those scenes with a seeded hold-out (no scene appears
  in both train and val).

## Adding a new dataset

1. Write `configs/remap/<name>.yaml` (type `index` or `rgb`), mapping native
   values/colors to canonical ids, with anything unmapped → `ignore`.
2. Add a scanner to `scripts/prepare_dataset.py` that emits a manifest CSV with
   scene/region-aware splits.
3. Verify alignment with `scripts/inspect_data.py` **before** training.
