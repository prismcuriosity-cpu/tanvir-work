def add(md, code):
    md(r'''
## 3. DICOM & image preprocessing

Reusable, defensive loaders:

* **X-ray DICOM** — modality LUT, VOI LUT / window center-width (handles multi-valued fields), `MONOCHROME1` inversion, NaN/inf removal, percentile fallback, float normalization, original size preserved. Grayscale is replicated to 3 channels **only at the final transform stage**.
* **CT DICOM** — `RescaleSlope`/`RescaleIntercept` → Hounsfield units, configurable windowing (lung / mediastinal), spatial-metadata capture, graceful handling of corrupted slices.
* **NIH PNG/JPEG** — standard PIL path; **no** CT-specific processing.

Every loader returns a normalized float32 array in `[0, 1]` plus a small metadata dict; invalid inputs raise informative errors rather than returning silent garbage.
''')

    code(r'''
from PIL import Image

class ImageLoadError(RuntimeError):
    """Raised when an image / DICOM cannot be decoded into a valid array."""


def _sanitize_float_array(arr: np.ndarray) -> np.ndarray:
    """Remove NaN/inf; raise if the array is entirely non-finite."""
    arr = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        raise ImageLoadError("Array contains no finite values (all NaN/inf).")
    if not finite.all():
        # Replace non-finite with the finite min so downstream windowing stays valid.
        arr = np.where(finite, arr, np.nanmin(arr[finite]))
    return arr


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _first_value(v) -> float:
    """DICOM window fields may be single-valued or multi-valued (MultiValue). Take the first."""
    try:
        if isinstance(v, (list, tuple)) or hasattr(v, "__iter__") and not isinstance(v, (str, bytes)):
            return float(list(v)[0])
        return float(v)
    except Exception as exc:
        raise ImageLoadError(f"Could not parse DICOM numeric field {v!r}: {exc}") from exc


def load_xray_dicom(path: Path) -> tuple[np.ndarray, dict]:
    """Load a chest X-ray DICOM into a normalized float32 array in [0,1].

    Applies modality LUT, then VOI LUT (or window center/width), inverts MONOCHROME1,
    and falls back to 1-99 percentile clipping when no windowing metadata exists.
    Returns (image, meta) where meta records original (H, W) and photometric info.
    """
    if not HAS_PYDICOM:
        raise ImageLoadError("pydicom not installed; cannot read DICOM.")
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
    try:
        ds = pydicom.dcmread(str(path))
        raw = ds.pixel_array
    except Exception as exc:  # noqa: BLE001
        raise ImageLoadError(f"Failed to read X-ray DICOM {path}: {exc}") from exc

    arr = raw.astype(np.float32)
    try:
        arr = apply_modality_lut(arr, ds).astype(np.float32)
    except Exception:
        pass  # modality LUT optional

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    applied_voi = False
    try:
        voi = apply_voi_lut(arr, ds)
        if voi is not None and np.isfinite(voi).any():
            arr = voi.astype(np.float32)
            applied_voi = True
    except Exception:
        applied_voi = False

    if not applied_voi:
        wc = getattr(ds, "WindowCenter", None)
        ww = getattr(ds, "WindowWidth", None)
        if wc is not None and ww is not None:
            c, w = _first_value(wc), _first_value(ww)
            if w > 0:
                lo, hi = c - w / 2.0, c + w / 2.0
                arr = np.clip(arr, lo, hi)
        else:
            arr = _sanitize_float_array(arr)
            lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
            arr = np.clip(arr, lo, hi)

    arr = _sanitize_float_array(arr)
    img = _minmax_norm(arr)
    if photometric == "MONOCHROME1":
        img = 1.0 - img  # invert so bones are bright, consistent with MONOCHROME2

    meta = {
        "orig_h": int(img.shape[0]),
        "orig_w": int(img.shape[1]),
        "photometric": photometric,
        "applied_voi": applied_voi,
        "modality": str(getattr(ds, "Modality", "")),
    }
    return img, meta


def load_ct_dicom(path: Path, window: str = "lung",
                  ct_windows: Optional[dict] = None) -> tuple[np.ndarray, dict]:
    """Load a CT DICOM slice, convert to Hounsfield units, apply a configurable window.

    Returns (image[0,1], meta). meta captures HU stats, spacing, thickness, orientation,
    and de-identified geometric keys used for slice sorting and leakage checks.
    """
    if not HAS_PYDICOM:
        raise ImageLoadError("pydicom not installed; cannot read DICOM.")
    import pydicom
    try:
        ds = pydicom.dcmread(str(path))
        raw = ds.pixel_array.astype(np.float32)
    except Exception as exc:  # noqa: BLE001
        raise ImageLoadError(f"Failed to read CT DICOM {path}: {exc}") from exc

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    hu = raw * slope + intercept
    hu = _sanitize_float_array(hu)

    windows = ct_windows or {"lung": CFG.ct_lung_window, "mediastinal": CFG.ct_mediastinal_window}
    if window not in windows:
        raise ImageLoadError(f"Unknown CT window {window!r}; choices: {list(windows)}")
    center, width = windows[window]
    lo, hi = center - width / 2.0, center + width / 2.0
    img = _minmax_norm(np.clip(hu, lo, hi))

    # Spatial metadata (used for sorting & consistency checks). No PHI is retained.
    ipp = getattr(ds, "ImagePositionPatient", None)
    iop = getattr(ds, "ImageOrientationPatient", None)
    ps = getattr(ds, "PixelSpacing", None)
    meta = {
        "orig_h": int(img.shape[0]),
        "orig_w": int(img.shape[1]),
        "hu_min": float(np.min(hu)),
        "hu_max": float(np.max(hu)),
        "slope": slope,
        "intercept": intercept,
        "window": window,
        "window_center": center,
        "window_width": width,
        "instance_number": int(getattr(ds, "InstanceNumber", -1) or -1),
        "slice_location": float(getattr(ds, "SliceLocation", float("nan")) or float("nan")),
        "z_position": float(ipp[2]) if ipp is not None and len(ipp) == 3 else float("nan"),
        "slice_thickness": float(getattr(ds, "SliceThickness", float("nan")) or float("nan")),
        "pixel_spacing": [float(x) for x in ps] if ps is not None else None,
        "orientation": [float(x) for x in iop] if iop is not None else None,
    }
    return img, meta


def load_plain_image(path: Path) -> tuple[np.ndarray, dict]:
    """Load a NIH PNG/JPEG as a normalized grayscale float32 array. No CT processing."""
    try:
        with Image.open(path) as im:
            mode = im.mode
            g = im.convert("L")
            arr = np.asarray(g, dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        raise ImageLoadError(f"Failed to read image {path}: {exc}") from exc
    arr = _sanitize_float_array(arr)
    img = _minmax_norm(arr)
    return img, {"orig_h": int(img.shape[0]), "orig_w": int(img.shape[1]), "pil_mode": mode}


def to_three_channel(img2d: np.ndarray) -> np.ndarray:
    """Replicate a single-channel [H,W] image to [H,W,3] at the FINAL transform stage only."""
    if img2d.ndim == 3 and img2d.shape[-1] == 3:
        return img2d
    if img2d.ndim != 2:
        raise ImageLoadError(f"Expected 2D grayscale, got shape {img2d.shape}")
    return np.repeat(img2d[..., None], 3, axis=-1)


print("Preprocessing loaders defined: load_xray_dicom / load_ct_dicom / load_plain_image / to_three_channel")
''')
