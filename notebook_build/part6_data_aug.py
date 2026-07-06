def add(md, code):
    md(r'''
## 8. Datasets, lazy loading, bounded cache & augmentation

* Images/DICOMs are loaded **lazily** per item — never preloaded into RAM.
* A **bounded** in-memory LRU cache (configurable max size) avoids re-decoding hot samples; its estimated size is reported before use.
* Medically-reasonable augmentation via **Albumentations** when available (synchronized image+box transforms), with a NumPy fallback. Horizontal/vertical flips are **off by default** (laterality matters in chest imaging); boxes are transformed in lockstep with the image.
''')

    code(r'''
import torch
from torch.utils.data import Dataset, DataLoader
from collections import OrderedDict


class BoundedArrayCache:
    """Simple LRU cache of decoded float32 images with a hard byte budget."""
    def __init__(self, max_gb: float):
        self.max_bytes = int(max_gb * (1024 ** 3))
        self.store: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self.cur_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: str):
        if key in self.store:
            self.store.move_to_end(key)
            self.hits += 1
            return self.store[key]
        self.misses += 1
        return None

    def put(self, key: str, arr: np.ndarray) -> None:
        nb = arr.nbytes
        if nb > self.max_bytes:
            return  # single item bigger than budget: skip caching
        while self.cur_bytes + nb > self.max_bytes and self.store:
            _, old = self.store.popitem(last=False)
            self.cur_bytes -= old.nbytes
        self.store[key] = arr
        self.cur_bytes += nb

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"items": len(self.store), "used_gb": round(self.cur_bytes / (1024 ** 3), 3),
                "max_gb": round(self.max_bytes / (1024 ** 3), 3),
                "hit_rate": round(self.hits / total, 3) if total else 0.0}


IMG_CACHE = BoundedArrayCache(CFG.cache.max_cache_gb)


def estimate_cache_footprint(image_size: int, n_items: int, channels: int = 1) -> float:
    """Report the GB a fully-populated cache of n_items float32 images would take."""
    per = image_size * image_size * channels * 4  # float32
    gb = per * n_items / (1024 ** 3)
    print(f"Estimated cache footprint for {n_items} imgs @ {image_size}px x{channels}ch (float32): "
          f"{gb:.2f} GB (cache budget: {CFG.cache.max_cache_gb} GB).")
    return gb
''')

    code(r'''
def build_transforms(image_size: int, train: bool):
    """Return an Albumentations transform (image+bbox synced) or a NumPy fallback callable.

    Medically-conservative: small rotate/shift/scale, mild brightness/contrast; NO flips by
    default; no destructive crops. Grayscale->3ch happens here, at the final stage.
    """
    if HAS_ALBUMENTATIONS:
        import albumentations as A
        bbox_params = A.BboxParams(format="pascal_voc", label_fields=["cls"], min_visibility=0.2)
        if train:
            tfm = A.Compose([
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.08, rotate_limit=8,
                                   border_mode=0, p=0.6),
                A.RandomResizedCrop(size=(image_size, image_size), scale=(0.85, 1.0), ratio=(0.9, 1.1), p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.4),
                A.Resize(image_size, image_size),
            ], bbox_params=bbox_params)
        else:
            tfm = A.Compose([A.Resize(image_size, image_size)], bbox_params=bbox_params)

        def _apply(img2d, boxes=None, cls=None):
            boxes = boxes if boxes is not None else []
            cls = cls if cls is not None else []
            out = tfm(image=img2d.astype(np.float32), bboxes=boxes, cls=cls)
            im = to_three_channel(out["image"])
            return im, out["bboxes"], out["cls"]
        return _apply

    # ---- NumPy fallback (resize only; boxes rescaled proportionally) ----
    def _fallback(img2d, boxes=None, cls=None):
        h, w = img2d.shape[:2]
        im = np.asarray(Image.fromarray((img2d * 255).astype(np.uint8)).resize(
            (image_size, image_size), Image.BILINEAR), dtype=np.float32) / 255.0
        sx, sy = image_size / w, image_size / h
        nb = []
        for b in (boxes or []):
            x0, y0, x1, y1 = b
            nb.append([x0 * sx, y0 * sy, x1 * sx, y1 * sy])
        return to_three_channel(im), nb, (cls or [])
    return _fallback


# ImageNet normalization (Swin from timm expects it after 3-channel replication).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_chw(img_hwc: np.ndarray) -> "torch.Tensor":
    """[H,W,3] float[0,1] -> normalized CHW float tensor."""
    img = (img_hwc - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()
''')

    code(r'''
class ChestImageDataset(Dataset):
    """Lazy multi-label chest-image dataset (X-ray PNG, X-ray DICOM, or CT DICOM).

    Rows come from a metadata DataFrame with columns: image_path, modality, and the
    provided label columns. Decoding is per-item and cached in a bounded LRU cache.
    """
    def __init__(self, df: "pd.DataFrame", label_cols: list[str], image_size: int,
                 train: bool, modality_default: str = "xray"):
        self.df = df.reset_index(drop=True)
        self.label_cols = label_cols
        self.image_size = image_size
        self.train = train
        self.modality_default = modality_default
        self.tfm = build_transforms(image_size, train)
        # Validate that label columns exist and are numeric-coercible (fail early).
        for c in label_cols:
            if c not in self.df.columns:
                raise KeyError(f"Label column {c!r} not in dataset frame.")
        self.labels = self.df[label_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def _decode(self, path: Path, modality: str) -> np.ndarray:
        key = str(path)
        cached = IMG_CACHE.get(key)
        if cached is not None:
            return cached
        suffix = path.suffix.lower()
        if modality == "ct":
            img, _ = load_ct_dicom(path, window=CFG.ct_active_window)
        elif suffix in (".dcm", ".dicom"):
            img, _ = load_xray_dicom(path)
        else:
            img, _ = load_plain_image(path)
        IMG_CACHE.put(key, img)
        return img

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        modality = row.get("modality", self.modality_default)
        path = Path(row["image_path"])
        img2d = self._decode(path, modality)
        img_hwc, _boxes, _cls = self.tfm(img2d, boxes=[], cls=[])
        x = normalize_chw(img_hwc)
        y = torch.from_numpy(self.labels[idx])
        mod_id = 0 if modality == "xray" else 1
        return {"image": x, "label": y, "modality": mod_id, "index": idx}


def make_loader(dataset: ChestImageDataset, batch_size: int, shuffle: bool,
                num_workers: int, sampler=None) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=(shuffle and sampler is None),
        sampler=sampler, num_workers=num_workers, pin_memory=PIN_MEMORY,
        drop_last=False, persistent_workers=(num_workers > 0),
    )


print("ChestImageDataset + loaders ready.")
''')

    md(r'''
### 8.1 Augmentation visualization

Shows the effect of the training transforms (and, where boxes exist, that boxes move with the image).
''')

    code(r'''
import matplotlib
matplotlib.use("Agg")  # headless-safe; figures are saved to disk
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
    "font.family": "DejaVu Sans", "axes.grid": False, "figure.autolayout": True,
})
# Colorblind-safe categorical palette (Wong).
CB_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


def save_figure(fig, subdir_key: str, name: str) -> dict:
    """Save a figure as PNG(300dpi) + PDF + SVG, returning the written paths."""
    base = OUTPUT_SUBDIRS[subdir_key] / name
    paths = {}
    for ext in ("png", "pdf", "svg"):
        p = base.with_suffix(f".{ext}")
        try:
            fig.savefig(p, bbox_inches="tight")
            paths[ext] = str(p)
        except Exception as exc:  # some backends choke on svg text; keep going
            LOG.warning("Could not save %s: %s", p, exc)
    plt.close(fig)
    return paths


def visualize_augmentation(dataset: ChestImageDataset, n: int = 4, name: str = "augmentation_demo"):
    """Draw n augmented versions of the first sample to demonstrate the pipeline."""
    if len(dataset) == 0:
        LOG.warning("Empty dataset; skipping augmentation viz.")
        return None
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    if n == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        item = dataset[0]
        img = item["image"].numpy().transpose(1, 2, 0)
        img = (img * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
        ax.imshow(img)
        ax.set_title(f"aug #{i+1}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Training augmentation samples", fontsize=11)
    return save_figure(fig, "fig_dataset", name)


print("Augmentation visualization helper ready.")
''')
