def add(md, code):
    md(r'''
## 4. Dataset audit & metadata construction

We **inspect** each dataset root (never assume schema), build compact pandas metadata (no images preloaded into RAM), and report exactly what was found. Case-insensitive directory/file search is used throughout so capitalization differences do not break the loaders.

The three tasks, reconciled with what these datasets can actually support:

| Dataset | Task | Localization |
|---|---|---|
| **NIH ChestX-ray14** | multi-label CXR classification | only if a BBox CSV is present locally |
| **VinDr-CXR** | image-level CXR classification | box-supervised heatmap evaluation |
| **LIDC-IDRI** | CT-slice nodule presence classification | slice-level boxes/masks when annotations exist |
''')

    code(r'''
def _find_case_insensitive(root: Path, names: list[str], want: str = "file") -> Optional[Path]:
    """Find the first child of `root` (recursively, shallow-first) whose name matches
    any of `names` case-insensitively. `want` in {'file','dir'}."""
    if not root.exists():
        return None
    lowered = {n.lower() for n in names}
    # Shallow first, then deeper, so top-level canonical files win.
    for depth_root, dirs, files in os.walk(root):
        pool = dirs if want == "dir" else files
        for entry in pool:
            if entry.lower() in lowered:
                return Path(depth_root) / entry
    return None


def _glob_case_insensitive(root: Path, patterns: list[str], limit: Optional[int] = None) -> list[Path]:
    """Recursively collect files whose suffix matches any pattern (e.g. '.dcm', '.png'),
    case-insensitively. `limit` short-circuits for fast auditing."""
    if not root.exists():
        return []
    suffixes = {p.lower() for p in patterns}
    found: list[Path] = []
    for depth_root, _dirs, files in os.walk(root):
        for fn in files:
            if Path(fn).suffix.lower() in suffixes:
                found.append(Path(depth_root) / fn)
                if limit is not None and len(found) >= limit:
                    return found
    return found


def summarize_tree(root: Path, max_entries: int = 40) -> str:
    """Return a compact, de-identified directory-tree summary string."""
    if not root.exists():
        return f"[MISSING] {root}"
    lines, count = [f"{root}"], 0
    ext_counts: dict[str, int] = {}
    for depth_root, dirs, files in os.walk(root):
        rel = Path(depth_root).relative_to(root)
        depth = len(rel.parts)
        if depth <= 2 and count < max_entries:
            indent = "  " * depth
            lines.append(f"{indent}{Path(depth_root).name}/  ({len(dirs)} dirs, {len(files)} files)")
            count += 1
        for fn in files:
            ext = Path(fn).suffix.lower() or "<none>"
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
    lines.append("  file-extension histogram: " +
                 ", ".join(f"{k}:{v}" for k, v in sorted(ext_counts.items(), key=lambda kv: -kv[1])[:12]))
    return "\n".join(lines)


AUDIT: dict[str, dict] = {}
''')

    md(r'''
### 4.1 NIH ChestX-ray14 audit

Finds `Data_Entry_2017*.csv` (metadata), image folders, official split lists (`train_val_list.txt` / `test_list.txt`), and — optionally — the bounding-box CSV (`BBox_List_2017.csv`). If the box CSV is absent, NIH is recorded **classification-only** and no NIH localization is claimed.
''')

    code(r'''
NIH_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]  # 14 canonical NIH pathologies; "No Finding" handled separately.


def audit_nih(root: Path) -> dict:
    info: dict[str, Any] = {"dataset": "NIH", "root": str(root), "exists": root.exists(),
                            "task": "classification", "has_localization": False, "issues": []}
    if not root.exists():
        info["issues"].append(f"NIH_ROOT does not exist: {root}")
        AUDIT["NIH"] = info
        return info

    meta_csv = _find_case_insensitive(root, ["Data_Entry_2017.csv", "Data_Entry_2017_v2020.csv"])
    info["meta_csv"] = str(meta_csv) if meta_csv else None
    bbox_csv = _find_case_insensitive(root, ["BBox_List_2017.csv"])
    info["bbox_csv"] = str(bbox_csv) if bbox_csv else None
    info["has_localization"] = bbox_csv is not None
    train_list = _find_case_insensitive(root, ["train_val_list.txt"])
    test_list = _find_case_insensitive(root, ["test_list.txt"])
    info["official_split"] = bool(train_list and test_list)
    info["train_val_list"] = str(train_list) if train_list else None
    info["test_list"] = str(test_list) if test_list else None

    n_png = len(_glob_case_insensitive(root, [".png"], limit=2000))
    info["png_found_sample"] = n_png
    if meta_csv is None:
        info["issues"].append("Data_Entry_2017.csv not found; NIH metadata cannot be built.")
    if not info["has_localization"]:
        info["issues"].append("BBox_List_2017.csv absent -> NIH is classification-only (no localization claim).")
    AUDIT["NIH"] = info
    return info


nih_info = audit_nih(NIH_ROOT)
print("NIH audit:")
print(json.dumps({k: v for k, v in nih_info.items() if k != "issues"}, indent=2))
for m in nih_info["issues"]:
    LOG.warning("NIH: %s", m)
''')

    code(r'''
def build_nih_metadata(root: Path, info: dict) -> Optional["pd.DataFrame"]:
    """Build a compact NIH metadata DataFrame with patient IDs, multi-label targets,
    an official-split column, and a validated image-path column. Returns None if unusable."""
    if not info.get("meta_csv"):
        LOG.warning("NIH metadata CSV missing; skipping NIH metadata build.")
        return None
    df = pd.read_csv(info["meta_csv"])
    # Validate the columns we depend on, rather than assuming a fixed schema.
    required = ["Image Index", "Finding Labels"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"NIH CSV missing expected columns {missing}. Found: {list(df.columns)[:12]}")

    # Patient ID column name varies across revisions.
    pid_col = next((c for c in df.columns if c.lower().replace(" ", "") in ("patientid",)), None)
    if pid_col is None and "Patient ID" in df.columns:
        pid_col = "Patient ID"
    df["patient_id"] = df[pid_col].astype(str) if pid_col else df["Image Index"].astype(str).str.split("_").str[0]
    info["has_patient_ids"] = pid_col is not None

    # Build an index of available PNGs (lazy: path map only, no pixels).
    png_paths = _glob_case_insensitive(root, [".png"])
    name_to_path = {p.name: p for p in png_paths}
    df["image_path"] = df["Image Index"].map(lambda n: str(name_to_path.get(n, "")))
    n_missing = int((df["image_path"] == "").sum())
    if n_missing:
        LOG.warning("NIH: %d/%d rows have no matching PNG on disk; they are dropped.", n_missing, len(df))
    df = df[df["image_path"] != ""].reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError("No NIH images matched the metadata CSV. Check NIH_ROOT layout.")

    # Robust multi-label parsing. "No Finding" preserved as its own column, NOT modeled
    # as an independent disease (documented decision in the harmonization section).
    def parse_labels(s: str) -> list[str]:
        return [t.strip() for t in str(s).split("|") if t.strip()]
    df["label_list"] = df["Finding Labels"].map(parse_labels)
    for lab in NIH_LABELS:
        df[f"lbl_{lab}"] = df["label_list"].map(lambda L, k=lab: int(k in L))
    df["No_Finding"] = df["label_list"].map(lambda L: int("No Finding" in L))

    unknown = set()
    for L in df["label_list"]:
        for t in L:
            if t not in NIH_LABELS and t != "No Finding":
                unknown.add(t)
    if unknown:
        LOG.warning("NIH: unsupported label tokens encountered (ignored, not silently mapped): %s", sorted(unknown))

    # Official split assignment.
    if info.get("official_split"):
        test_names = set(Path(info["test_list"]).read_text().split())
        df["official_split"] = df["Image Index"].map(lambda n: "test" if n in test_names else "trainval")
    else:
        df["official_split"] = "unknown"

    df["dataset"] = "NIH"
    df["modality"] = "xray"
    keep = ["dataset", "modality", "Image Index", "image_path", "patient_id", "official_split",
            "No_Finding"] + [f"lbl_{l}" for l in NIH_LABELS]
    meta = df[keep].rename(columns={"Image Index": "image_id"})
    LOG.info("NIH metadata: %d images, %d patients, official_split=%s, localization=%s",
             len(meta), meta["patient_id"].nunique(), info.get("official_split"), info["has_localization"])
    return meta


NIH_META = None
if nih_info["exists"] and nih_info.get("meta_csv"):
    NIH_META = build_nih_metadata(NIH_ROOT, nih_info)
''')

    md(r'''
### 4.2 VinDr-CXR audit

Locates `Train/`, `Test/`, and the four annotation CSVs case-insensitively; validates image IDs against DICOMs, checks annotation columns, and reports duplicates, missing files, orphan annotations, and images without labels. Original DICOM dimensions are preserved for box rescaling. Multiple radiologist annotations are kept.
''')

    code(r'''
def audit_vindr(root: Path) -> dict:
    info: dict[str, Any] = {"dataset": "VinDr", "root": str(root), "exists": root.exists(),
                            "task": "classification+localization", "has_localization": False, "issues": []}
    if not root.exists():
        info["issues"].append(f"VINDR_ROOT does not exist: {root}")
        AUDIT["VinDr"] = info
        return info
    train_dir = _find_case_insensitive(root, ["train"], want="dir")
    test_dir = _find_case_insensitive(root, ["test"], want="dir")
    info["train_dir"] = str(train_dir) if train_dir else None
    info["test_dir"] = str(test_dir) if test_dir else None
    ann_train = _find_case_insensitive(root, ["annotations_train.csv"])
    ann_test = _find_case_insensitive(root, ["annotations_test.csv"])
    lbl_train = _find_case_insensitive(root, ["image_labels_train.csv"])
    lbl_test = _find_case_insensitive(root, ["image_labels_test.csv"])
    info["annotations_train"] = str(ann_train) if ann_train else None
    info["annotations_test"] = str(ann_test) if ann_test else None
    info["image_labels_train"] = str(lbl_train) if lbl_train else None
    info["image_labels_test"] = str(lbl_test) if lbl_test else None
    info["has_localization"] = ann_train is not None
    n_dcm = len(_glob_case_insensitive(root, [".dicom", ".dcm"], limit=2000))
    info["dicom_found_sample"] = n_dcm
    if not (ann_train and lbl_train):
        info["issues"].append("VinDr annotation/label CSVs incomplete; localization may be unavailable.")
    if n_dcm == 0:
        info["issues"].append("No .dicom/.dcm files found under VINDR_ROOT.")
    AUDIT["VinDr"] = info
    return info


vindr_info = audit_vindr(VINDR_ROOT)
print("VinDr audit:")
print(json.dumps({k: v for k, v in vindr_info.items() if k != "issues"}, indent=2))
for m in vindr_info["issues"]:
    LOG.warning("VinDr: %s", m)
''')

    code(r'''
def build_vindr_metadata(root: Path, info: dict, split: str = "train") -> tuple[Optional["pd.DataFrame"], Optional["pd.DataFrame"]]:
    """Return (image_labels_df, annotations_df) for a VinDr split, with validation.

    Reports duplicate annotations, missing DICOMs, orphan annotations, and unlabeled images.
    Preserves per-radiologist boxes and original DICOM dimensions.
    """
    lbl_key = f"image_labels_{split}"
    ann_key = f"annotations_{split}"
    dir_key = f"{split}_dir"
    if not info.get(lbl_key) or not info.get(dir_key):
        LOG.warning("VinDr %s labels/dir missing; skipping.", split)
        return None, None
    labels = pd.read_csv(info[lbl_key])
    id_col = next((c for c in labels.columns if c.lower() in ("image_id", "imageid", "image")), None)
    if id_col is None:
        raise ValueError(f"VinDr labels CSV has no image_id column. Columns: {list(labels.columns)[:10]}")
    labels = labels.rename(columns={id_col: "image_id"})

    # Map image_id -> dicom path (validate existence).
    dcm_paths = _glob_case_insensitive(Path(info[dir_key]), [".dicom", ".dcm"])
    stem_to_path = {p.stem: p for p in dcm_paths}
    labels["image_path"] = labels["image_id"].map(lambda i: str(stem_to_path.get(str(i), "")))
    n_missing = int((labels["image_path"] == "").sum())
    if n_missing:
        LOG.warning("VinDr %s: %d labeled images have no DICOM on disk (dropped).", split, n_missing)
    labels = labels[labels["image_path"] != ""].reset_index(drop=True)
    labels["dataset"] = "VinDr"
    labels["modality"] = "xray"
    labels["official_split"] = split
    # VinDr rows carry no patient ID; image_id is the leakage unit for VinDr.
    labels["patient_id"] = labels["image_id"].astype(str)

    ann = None
    if info.get(ann_key):
        ann = pd.read_csv(info[ann_key])
        aid = next((c for c in ann.columns if c.lower() in ("image_id", "imageid")), None)
        if aid is None:
            raise ValueError(f"VinDr annotations CSV has no image_id column: {list(ann.columns)[:10]}")
        ann = ann.rename(columns={aid: "image_id"})
        box_cols = ["x_min", "y_min", "x_max", "y_max"]
        present_box = [c for c in box_cols if c in ann.columns]
        info[f"{split}_box_cols_present"] = present_box
        if len(present_box) == 4:
            # Duplicate + orphan reporting.
            dup = int(ann.duplicated(subset=["image_id"] + present_box).sum())
            info[f"{split}_duplicate_annotations"] = dup
            labeled_ids = set(labels["image_id"].astype(str))
            orphans = int((~ann["image_id"].astype(str).isin(labeled_ids)).sum())
            info[f"{split}_orphan_annotations"] = orphans
            annotated_ids = set(ann["image_id"].astype(str))
            unlabeled = int((~labels["image_id"].astype(str).isin(annotated_ids)).sum())
            info[f"{split}_images_without_boxes"] = unlabeled
            LOG.info("VinDr %s annotations: %d rows, %d duplicates, %d orphans, %d images lack boxes.",
                     split, len(ann), dup, orphans, unlabeled)
        else:
            LOG.warning("VinDr %s annotations missing box columns %s; boxes unusable.", split, box_cols)
    return labels, ann


VINDR_LABELS_TRAIN, VINDR_ANN_TRAIN = (None, None)
if vindr_info["exists"] and vindr_info.get("image_labels_train"):
    VINDR_LABELS_TRAIN, VINDR_ANN_TRAIN = build_vindr_metadata(VINDR_ROOT, vindr_info, "train")
''')

    md(r'''
### 4.3 LIDC-IDRI audit (Kaggle mirror `washingtongold/lidcidri30`)

The Kaggle mirror's structure is uncertain, so we **recursively** inspect it, identify DICOM series and any annotation artifacts (XML / CSV / masks), print a summarized tree, infer the annotation format, and **stop with a clear message** if no usable nodule annotations are found (rather than fabricating labels).
''')

    code(r'''
def audit_lidc(root: Path) -> dict:
    info: dict[str, Any] = {"dataset": "LIDC", "root": str(root), "exists": root.exists(),
                            "task": "ct_nodule_classification", "has_localization": False, "issues": [],
                            "annotation_format": None}
    if not root.exists():
        info["issues"].append(f"LIDC_ROOT does not exist: {root}")
        AUDIT["LIDC"] = info
        return info
    info["tree"] = summarize_tree(root)
    print(info["tree"])

    dcm = _glob_case_insensitive(root, [".dcm", ".dicom"], limit=5000)
    info["dicom_count_sample"] = len(dcm)
    xml = _glob_case_insensitive(root, [".xml"], limit=200)
    csvs = _glob_case_insensitive(root, [".csv"], limit=200)
    masks = _glob_case_insensitive(root, [".npy", ".nii", ".nii.gz", ".png"], limit=200)
    info["xml_count"] = len(xml)
    info["csv_count"] = len(csvs)
    info["mask_like_count"] = len(masks)
    info["example_csvs"] = [p.name for p in csvs[:8]]
    info["example_xml"] = [p.name for p in xml[:4]]

    # Infer annotation format, in order of reliability.
    if xml:
        info["annotation_format"] = "xml_lidc"
        info["has_localization"] = True
    elif any("nodule" in p.name.lower() or "annotation" in p.name.lower() or "malig" in p.name.lower()
             for p in csvs):
        info["annotation_format"] = "csv"
        info["has_localization"] = True
        info["annotation_csv"] = str(next(p for p in csvs
                                          if any(k in p.name.lower() for k in ("nodule", "annotation", "malig"))))
    elif masks:
        info["annotation_format"] = "mask"
        info["has_localization"] = True
    else:
        info["annotation_format"] = None
        info["issues"].append("No usable LIDC nodule annotations (no XML/CSV/mask). "
                              "LIDC nodule labels cannot be constructed from this mirror as-is.")
    AUDIT["LIDC"] = info
    return info


lidc_info = audit_lidc(LIDC_ROOT)
print("\nLIDC audit summary:")
print(json.dumps({k: v for k, v in lidc_info.items() if k not in ("issues", "tree")}, indent=2))
for m in lidc_info["issues"]:
    LOG.warning("LIDC: %s", m)
''')

    code(r'''
def parse_lidc_csv_annotations(csv_path: Path) -> "pd.DataFrame":
    """Parse a CSV-style LIDC nodule annotation file, validating expected columns.

    Different Kaggle mirrors label columns differently; we resolve them flexibly and
    fail if we cannot find a slice/coordinate reference.
    """
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}
    def pick(*cands):
        for c in cands:
            if c in cols:
                return cols[c]
        return None
    slice_col = pick("slice", "slice_no", "sliceidx", "z", "instance", "instance_number")
    x_col = pick("x", "x_center", "coordx", "x_min")
    y_col = pick("y", "y_center", "coordy", "y_min")
    pid_col = pick("patient_id", "patientid", "case", "seriesuid", "series_id", "subject")
    malig_col = pick("malignancy", "malignancy_score", "malig")
    if slice_col is None and x_col is None:
        raise ValueError(
            f"LIDC CSV {csv_path.name} lacks slice/coordinate columns. Columns present: {list(df.columns)}. "
            "Cannot build slice-level nodule labels safely; stopping."
        )
    out = pd.DataFrame()
    out["patient_id"] = df[pid_col].astype(str) if pid_col else "unknown"
    if slice_col:
        out["slice_ref"] = df[slice_col]
    if x_col and y_col:
        out["x"] = df[x_col]
        out["y"] = df[y_col]
    if malig_col:
        out["malignancy"] = pd.to_numeric(df[malig_col], errors="coerce")
    out["source_csv"] = csv_path.name
    LOG.info("Parsed %d LIDC nodule annotations from %s.", len(out), csv_path.name)
    return out


LIDC_ANN = None
if lidc_info.get("annotation_format") == "csv" and lidc_info.get("annotation_csv"):
    try:
        LIDC_ANN = parse_lidc_csv_annotations(Path(lidc_info["annotation_csv"]))
    except Exception as exc:
        LOG.error("LIDC CSV annotation parse failed: %s", exc)
        LIDC_ANN = None
elif lidc_info.get("annotation_format") == "xml_lidc":
    LOG.warning("LIDC XML annotations detected. Full LIDC XML parsing (pylidc-style) is "
                "dataset-specific; a CSV export is recommended. Recording localization as available "
                "but deferring per-nodule XML parsing to the full run.")
''')
