# SwinTrust: CT & CXR Cross-Modality Research Pipeline

`SwinTrust_CT_CXR_Research_Pipeline.ipynb` is a single self-contained, publication-oriented
research pipeline implementing **SwinTrust** — an explainable, calibration-aware Swin Transformer
framework for cross-modality chest CT and X-ray disease classification and weakly-supervised
localization.

It targets a local Windows Anaconda + CUDA environment (RTX 5090, 32 GB VRAM) and stays portable
to Linux / Colab. It defaults to a fast **smoke-test** mode; a configurable **full-experiment**
mode is gated behind an explicit safety assertion.

## Quick start
1. Open the notebook in Jupyter/JupyterLab.
2. Edit the four paths in the configuration cell: `NIH_ROOT`, `VINDR_ROOT`, `LIDC_ROOT`, `OUTPUT_ROOT`.
3. Run top-to-bottom. It stays in `RUN_MODE="smoke"` by default.
4. For a full run (after a green smoke test): set `RUN_MODE="full"` and `ALLOW_FULL_RUN=True`.

## Datasets (reconciled with what each can actually support)
- **NIH ChestX-ray14** — multi-label CXR classification (localization only if a BBox CSV is present).
- **VinDr-CXR** — image-level CXR classification + box-supervised heatmap evaluation.
- **LIDC-IDRI** — CT-slice pulmonary-nodule classification + slice-level localization when annotations exist.

Cross-modality positives are matched by **shared disease semantics** (`pulmonary_nodule_or_mass`),
**not** patient identity or paired acquisition. These are not paired CT–X-ray datasets.

## Regenerating the notebook
The notebook has **no runtime dependency** on any local `.py` module. The scripts in
`notebook_build/` only *generate* the `.ipynb` (each code cell is syntax-validated at build time):

```
cd notebook_build && python build_notebook.py
```
