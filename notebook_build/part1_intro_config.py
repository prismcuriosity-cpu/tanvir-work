def add(md, code):
    md(r'''
# SwinTrust: Explainable, Calibration-Aware Swin Transformer for Cross-Modality Chest CT & X-Ray

**An Explainable, Calibration-Aware Swin Transformer Framework for Cross-Modality Chest CT and X-Ray Disease Classification and Weakly-Supervised Localization**

This notebook is a single self-contained, publication-oriented research pipeline. It is designed to run in a **local Windows Anaconda + CUDA** environment (RTX 5090, 32 GB VRAM, 32 GB RAM) and remains reasonably portable to Linux / Google Colab.

### What this notebook does (and does *not*) claim
The three datasets used here — **NIH ChestX-ray14**, **VinDr-CXR**, and **LIDC-IDRI** — are **not** patient-paired CT↔X-ray studies. Accordingly this pipeline implements **semantic cross-modality alignment** (matching by shared disease *concept*, e.g. pulmonary nodule/mass), **never** paired/registered CT-to-X-ray correspondence. See the *Scientific Limitations* section at the end.

### Execution model
* Defaults to a fast **smoke-test** mode (`RUN_MODE = "smoke"`, `ALLOW_FULL_RUN = False`).
* A configurable **full-experiment** mode is gated behind an explicit safety assertion.
* The notebook is executable top-to-bottom and **fails early with informative errors** on missing data, invalid DICOM, missing annotations, patient leakage, NaNs, or unsupported labels.

### Stage map
* **Stage A** — Environment + data validation, DICOM/CT preprocessing, metadata, leakage checks, dataset figures, smoke test.
* **Stage B** — Single-modality baselines (NIH / VinDr / LIDC Swin, DenseNet baseline).
* **Stage C** — Shared pulmonary-lesion task (shared encoder, modality heads, no alignment).
* **Stage D** — Semantic cross-modality alignment (supervised contrastive).
* **Stage E** — Explainability + weak localization (Swin Grad-CAM, attention, box evaluation).
* **Stage F** — Calibration & uncertainty (temperature, MC-dropout, conformal, selective, EDL, ensemble).
* **Stage G** — Ablation, bootstrap intervals, journal figures/tables, reproducibility report.

> **Nothing in this notebook fabricates results.** Every metric, figure, and table is computed from data you actually provide. When a dataset or annotation is absent, the notebook records that fact and skips the dependent analysis rather than inventing numbers.
''')

    md(r'''
## 0. Environment setup (install non-PyTorch dependencies)

**Read this before running anything.**

* This cell is **commented out on purpose**. It never runs automatically.
* It **does not** install or replace PyTorch / CUDA / NVIDIA drivers — your Anaconda environment already owns those, and reinstalling can break RTX 5090 (`sm_120`) support.
* Install PyTorch yourself, once, matching your CUDA. For an RTX 5090 you need a recent build (PyTorch >= 2.5 with CUDA >= 12.4; nightly/cu128 may be required until stable wheels ship `sm_120`). Example (run in your Anaconda prompt, **not** here):

  ```
  # conda create -n swintrust python=3.11 -y && conda activate swintrust
  # pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
  ```

Only the **non-PyTorch** dependencies are listed below.
''')

    code(r'''
# ==========================================================================
# OPTIONAL DEPENDENCY INSTALL  --  COMMENTED OUT ON PURPOSE.
# Uncomment and run ONCE in a fresh environment. Never auto-installs torch.
# ==========================================================================
# %pip install timm pydicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg
# %pip install pandas numpy scikit-learn scipy matplotlib
# %pip install albumentations opencv-python-headless
# %pip install captum grad-cam tqdm psutil
# %pip install datasets pyarrow umap-learn iterative-stratification
# %pip install openpyxl jinja2
#
# NOTE: do NOT run `pip install torch` here if torch already works for your
# RTX 5090. Verify with the hardware-diagnostic cell below first.
print("Setup cell is inert by design. Uncomment the lines above to install non-PyTorch deps.")
''')

    md(r'''
## 1. Configuration

All tunable behaviour lives in the dataclasses below and in the **path block**. Edit the **four dataset/output paths** to match your machine; everything else has a conservative default. Paths are handled with `pathlib.Path` and never hardcoded elsewhere.
''')

    code(r'''
from __future__ import annotations
import os
import sys
import json
import time
import math
import random
import logging
import platform
import warnings
import hashlib
import subprocess
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd


def trapz_compat(y, x):
    """Trapezoidal integration that works on both numpy 1.x (trapz) and 2.x (trapezoid)."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


# --------------------------------------------------------------------------
# >>> EDIT THESE FOUR PATHS FOR YOUR MACHINE <<<
# --------------------------------------------------------------------------
NIH_ROOT   = Path(r"D:\Datasets\NIH_ChestXray14")
VINDR_ROOT = Path(r"D:\Datasets\VinDr-CXR")
LIDC_ROOT  = Path(r"D:\Datasets\LIDC-IDRI")
OUTPUT_ROOT = Path(r"D:\Research\SwinTrust_Outputs")

PROPOSAL_PATH = Path(r"proposal.md")   # optional; only read if present

# --------------------------------------------------------------------------
# Run-mode switches (safety gate for full experiments)
# --------------------------------------------------------------------------
RUN_MODE = "smoke"          # "smoke" or "full"
ALLOW_FULL_RUN = False       # must be flipped to True (with a passed smoke test) to run "full"
ALLOW_DATA_DOWNLOAD = False   # HuggingFace / remote downloads only when True
RANDOM_SEED = 42

assert RUN_MODE in ("smoke", "full"), f"RUN_MODE must be 'smoke' or 'full', got {RUN_MODE!r}"
print(f"RUN_MODE={RUN_MODE}  ALLOW_FULL_RUN={ALLOW_FULL_RUN}  ALLOW_DATA_DOWNLOAD={ALLOW_DATA_DOWNLOAD}")
''')

    code(r'''
@dataclass
class SmokeConfig:
    """Fast subset settings so the whole pipeline exercises end-to-end in minutes."""
    samples_per_dataset: int = 32
    epochs: int = 1
    batch_size: int = 4
    num_workers: int = 2          # 0 or 2 on Windows; kept conservative
    image_size: int = 224
    ensemble_size: int = 1
    mc_passes: int = 2


@dataclass
class FullConfig:
    """Conservative full-run defaults for a single 32 GB RTX 5090. Tune upward only after a green smoke test."""
    epochs: int = 30
    batch_size: int = 16
    grad_accum_steps: int = 2
    num_workers: int = 2
    image_size: int = 224          # start at 224; 384 only after 224 succeeds; never begin at 512
    early_stopping_patience: int = 7
    ensemble_size: int = 3
    mc_passes: int = 20


@dataclass
class ModelConfig:
    backbone: str = "swin_tiny_patch4_window7_224"   # default (never Swin-Base while debugging)
    pretrained: bool = True
    drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    mc_dropout_rate: float = 0.2
    proj_dim: int = 128            # shared pulmonary-lesion projection head dim
    use_gradient_checkpointing: bool = True
    freeze_encoder: bool = False
    layerwise_lr_decay: float = 0.75


@dataclass
class OptimConfig:
    lr: float = 2e-4
    weight_decay: float = 0.05
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    use_amp: bool = True
    prefer_bf16: bool = True
    use_ema: bool = False
    ema_decay: float = 0.999


@dataclass
class LossConfig:
    use_focal: bool = True
    focal_gamma: float = 2.0
    lambda_align: float = 0.5      # semantic contrastive alignment weight
    lambda_loc: float = 0.1        # weak-localization / attention-prior weight
    lambda_cal: float = 0.1        # calibration / evidential weight
    supcon_temperature: float = 0.1
    use_evidential: bool = False   # EDL head; opt-in


@dataclass
class CacheConfig:
    max_cache_gb: float = 8.0      # bounded preprocessing cache; reported before use
    enable_disk_cache: bool = True


@dataclass
class PipelineConfig:
    run_mode: str = RUN_MODE
    seed: int = RANDOM_SEED
    smoke: SmokeConfig = field(default_factory=SmokeConfig)
    full: FullConfig = field(default_factory=FullConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    # CT windowing (center, width) in Hounsfield units
    ct_lung_window: tuple = (-600.0, 1500.0)
    ct_mediastinal_window: tuple = (40.0, 400.0)
    ct_active_window: str = "lung"          # "lung" or "mediastinal"
    # localization
    heatmap_threshold_quantile: float = 0.5  # tuned on validation, not test
    iou_thresholds: tuple = (0.1, 0.25, 0.5)
    # conformal / selective
    conformal_alpha: float = 0.1             # target 1-alpha coverage
    selective_coverages: tuple = (0.7, 0.8, 0.9)

    @property
    def image_size(self) -> int:
        return self.smoke.image_size if self.run_mode == "smoke" else self.full.image_size

    @property
    def batch_size(self) -> int:
        return self.smoke.batch_size if self.run_mode == "smoke" else self.full.batch_size

    @property
    def num_workers(self) -> int:
        return self.smoke.num_workers if self.run_mode == "smoke" else self.full.num_workers

    @property
    def epochs(self) -> int:
        return self.smoke.epochs if self.run_mode == "smoke" else self.full.epochs


CFG = PipelineConfig(run_mode=RUN_MODE, seed=RANDOM_SEED)
print("Effective config for this run:")
print(f"  image_size={CFG.image_size}  batch_size={CFG.batch_size}  "
      f"num_workers={CFG.num_workers}  epochs={CFG.epochs}")
print(f"  backbone={CFG.model.backbone}")
''')

    md(r'''
### 1.1 Output directory layout

Created programmatically. Nothing is written outside `OUTPUT_ROOT`.
''')

    code(r'''
OUTPUT_SUBDIRS = {
    "checkpoints": OUTPUT_ROOT / "checkpoints",
    "cache":       OUTPUT_ROOT / "cache",
    "fig_dataset":      OUTPUT_ROOT / "figures" / "dataset",
    "fig_training":     OUTPUT_ROOT / "figures" / "training",
    "fig_classification": OUTPUT_ROOT / "figures" / "classification",
    "fig_calibration":  OUTPUT_ROOT / "figures" / "calibration",
    "fig_localization": OUTPUT_ROOT / "figures" / "localization",
    "fig_cross_modality": OUTPUT_ROOT / "figures" / "cross_modality",
    "metrics":     OUTPUT_ROOT / "metrics",
    "predictions": OUTPUT_ROOT / "predictions",
    "logs":        OUTPUT_ROOT / "logs",
    "tables":      OUTPUT_ROOT / "tables",
    "reports":     OUTPUT_ROOT / "reports",
}


def create_output_dirs() -> None:
    """Create the full OUTPUT_ROOT tree and verify it is writable (fail early otherwise)."""
    for name, path in OUTPUT_SUBDIRS.items():
        path.mkdir(parents=True, exist_ok=True)
    # Permission probe.
    probe = OUTPUT_ROOT / ".write_probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise PermissionError(
            f"OUTPUT_ROOT is not writable: {OUTPUT_ROOT}\n{exc}\n"
            "Fix the path in the configuration cell or your folder permissions."
        ) from exc
    print(f"Output tree ready under: {OUTPUT_ROOT}")


create_output_dirs()
''')

    md(r'''
### 1.2 Logging & reproducibility

We use the `logging` module (not bare prints) for pipeline events, and set deterministic seeds. Determinism has a small speed cost; we document it rather than hiding it.
''')

    code(r'''
def setup_logging(log_dir: Path) -> logging.Logger:
    """Configure a logger that writes to both stdout and a timestamped file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"swintrust_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logger = logging.getLogger("swintrust")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    logger.propagate = False
    logger.info("Logging to %s", log_path)
    return logger


LOG = setup_logging(OUTPUT_SUBDIRS["logs"])


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python/numpy/torch. `deterministic=True` trades a little speed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # Opt into deterministic algorithms where available; warn_only avoids hard crashes.
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:  # older torch
                pass
        else:
            torch.backends.cudnn.benchmark = True
    except ImportError:
        LOG.warning("torch not importable while seeding; will be validated in diagnostics.")


set_seed(CFG.seed, deterministic=True)
LOG.info("Seeded everything with seed=%d (deterministic=True).", CFG.seed)
''')
