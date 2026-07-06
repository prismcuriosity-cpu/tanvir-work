def add(md, code):
    md(r'''
## 16. Dataset visualizations

Publication-quality figures, all computed from **actually loaded data** (no invented distributions). Missing datasets are skipped with a note. Underlying figure data is also written as CSV.
''')

    code(r'''
def _panel_letter(ax, letter: str):
    ax.text(-0.08, 1.05, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=11)


def fig_dataset_sizes() -> Optional[dict]:
    """(a) Dataset size comparison  (b) split counts. From real metadata frames."""
    rows = []
    for name, df in SPLIT_FRAMES.items():
        rows.append({"dataset": name, "n_images": len(df),
                     "n_patients": df["patient_id"].nunique()})
    if not rows:
        LOG.warning("No split frames; skipping dataset-size figure.")
        return None
    sdf = pd.DataFrame(rows)
    sdf.to_csv(OUTPUT_SUBDIRS["fig_dataset"] / "dataset_sizes_data.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(sdf["dataset"], sdf["n_images"], color=CB_PALETTE[:len(sdf)])
    axes[0].set_ylabel("images / slices"); axes[0].set_title("Dataset size")
    _panel_letter(axes[0], "a")
    # split counts stacked
    split_rows = []
    for name, df in SPLIT_FRAMES.items():
        vc = df["split"].value_counts().to_dict()
        split_rows.append({"dataset": name, **vc})
    spdf = pd.DataFrame(split_rows).fillna(0).set_index("dataset")
    spdf.to_csv(OUTPUT_SUBDIRS["fig_dataset"] / "split_counts_data.csv")
    bottom = np.zeros(len(spdf))
    for j, col in enumerate([c for c in ("train", "val", "calib", "test") if c in spdf.columns]):
        axes[1].bar(spdf.index, spdf[col], bottom=bottom, label=col, color=CB_PALETTE[j])
        bottom += spdf[col].values
    axes[1].set_ylabel("count"); axes[1].set_title("Split composition"); axes[1].legend()
    _panel_letter(axes[1], "b")
    return save_figure(fig, "fig_dataset", "dataset_sizes_and_splits")


def fig_prevalence_and_imbalance() -> Optional[dict]:
    """(a) positive-label prevalence  (b) imbalance ratios, from IMBALANCE_TABLES."""
    if not IMBALANCE_TABLES:
        return None
    allt = pd.concat(IMBALANCE_TABLES.values(), ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    top = allt.sort_values("prevalence", ascending=False).head(15)
    axes[0].barh(top["label"] + " (" + top["dataset"] + ")", top["prevalence"], color=CB_PALETTE[0])
    axes[0].set_xlabel("prevalence"); axes[0].set_title("Positive-label prevalence"); axes[0].invert_yaxis()
    _panel_letter(axes[0], "a")
    ir = allt.dropna(subset=["imbalance_ratio"]).sort_values("imbalance_ratio", ascending=False).head(15)
    axes[1].barh(ir["label"] + " (" + ir["dataset"] + ")", ir["imbalance_ratio"], color=CB_PALETTE[1])
    axes[1].set_xlabel("neg/pos ratio"); axes[1].set_title("Class-imbalance ratio"); axes[1].invert_yaxis()
    _panel_letter(axes[1], "b")
    return save_figure(fig, "fig_dataset", "prevalence_and_imbalance")


def fig_nih_label_frequency() -> Optional[dict]:
    if NIH_META is None:
        return None
    freqs = {l: int(NIH_META[f"lbl_{l}"].sum()) for l in NIH_LABELS}
    fdf = pd.DataFrame(sorted(freqs.items(), key=lambda kv: -kv[1]), columns=["label", "count"])
    fdf.to_csv(OUTPUT_SUBDIRS["fig_dataset"] / "nih_label_frequency_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(fdf["label"], fdf["count"], color=CB_PALETTE[2])
    ax.set_xticklabels(fdf["label"], rotation=60, ha="right")
    ax.set_ylabel("images"); ax.set_title("NIH ChestX-ray14 label frequency")
    return save_figure(fig, "fig_dataset", "nih_label_frequency")


def fig_label_cooccurrence() -> Optional[dict]:
    if NIH_META is None:
        return None
    cols = [f"lbl_{l}" for l in NIH_LABELS]
    M = NIH_META[cols].astype(int).values
    co = M.T @ M
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(co, cmap="viridis")
    ax.set_xticks(range(len(NIH_LABELS))); ax.set_xticklabels(NIH_LABELS, rotation=90, fontsize=7)
    ax.set_yticks(range(len(NIH_LABELS))); ax.set_yticklabels(NIH_LABELS, fontsize=7)
    ax.set_title("NIH label co-occurrence")
    fig.colorbar(im, ax=ax, fraction=0.046)
    pd.DataFrame(co, index=NIH_LABELS, columns=NIH_LABELS).to_csv(
        OUTPUT_SUBDIRS["fig_dataset"] / "nih_cooccurrence_data.csv")
    return save_figure(fig, "fig_dataset", "nih_label_cooccurrence")


print("Dataset figure functions (sizes, prevalence, NIH freq, co-occurrence) ready.")
''')

    code(r'''
def fig_intensity_and_hu(sample_xray: Optional[Path] = None,
                         sample_ct: Optional[Path] = None) -> Optional[dict]:
    """(a) pixel-intensity histogram by modality  (b) CT HU before/after windowing. Real samples only."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plotted = False
    if sample_xray is not None and sample_xray.exists():
        try:
            img, _ = (load_xray_dicom(sample_xray) if sample_xray.suffix.lower() in (".dcm", ".dicom")
                      else load_plain_image(sample_xray))
            axes[0].hist(img.ravel(), bins=50, color=CB_PALETTE[0], alpha=0.7, label="X-ray")
            plotted = True
        except ImageLoadError as exc:
            LOG.warning("intensity fig xray failed: %s", exc)
    axes[0].set_title("Pixel-intensity distribution"); axes[0].set_xlabel("normalized intensity")
    axes[0].legend(); _panel_letter(axes[0], "a")

    if sample_ct is not None and sample_ct.exists() and HAS_PYDICOM:
        try:
            import pydicom
            ds = pydicom.dcmread(str(sample_ct))
            hu = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1.0)) + \
                float(getattr(ds, "RescaleIntercept", 0.0))
            axes[1].hist(hu.ravel(), bins=60, color=CB_PALETTE[3], alpha=0.6, label="raw HU")
            c, w = CFG.ct_lung_window
            axes[1].axvline(c - w / 2, color="k", ls="--"); axes[1].axvline(c + w / 2, color="k", ls="--")
            axes[1].set_title("CT HU distribution + lung window")
            axes[1].set_xlabel("Hounsfield units"); axes[1].legend()
        except Exception as exc:
            LOG.warning("HU figure failed: %s", exc)
    _panel_letter(axes[1], "b")
    return save_figure(fig, "fig_dataset", "intensity_and_hu")


def fig_example_grid(paths_by_ds: dict) -> Optional[dict]:
    """Example image grid for NIH/VinDr/LIDC using real decoded samples."""
    items = [(k, v) for k, v in paths_by_ds.items() if v]
    if not items:
        return None
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.4))
    if n == 1:
        axes = [axes]
    for ax, (name, path) in zip(axes, items):
        p = Path(path)
        try:
            if name == "LIDC":
                img, _ = load_ct_dicom(p, window=CFG.ct_active_window)
            elif p.suffix.lower() in (".dcm", ".dicom"):
                img, _ = load_xray_dicom(p)
            else:
                img, _ = load_plain_image(p)
            ax.imshow(img, cmap="gray"); ax.set_title(name, fontsize=10)
        except ImageLoadError as exc:
            ax.text(0.5, 0.5, f"{name}\nload error", ha="center")
            LOG.warning("example grid %s failed: %s", name, exc)
        ax.axis("off")
    fig.suptitle("Example images by dataset (de-identified)")
    return save_figure(fig, "fig_dataset", "example_image_grid")


def fig_harmonization_diagram() -> dict:
    """Shared-label harmonization diagram derived from HARMONIZATION_DF."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axis("off")
    inc = HARMONIZATION_DF[HARMONIZATION_DF["included"]]
    exc = HARMONIZATION_DF[~HARMONIZATION_DF["included"]]
    ax.text(0.5, 0.95, f"Shared label: {SHARED_LABEL}", ha="center", fontsize=13, fontweight="bold")
    y = 0.82
    ax.text(0.02, y, "INCLUDED (semantic match):", color=CB_PALETTE[2], fontweight="bold"); y -= 0.06
    for _, r in inc.iterrows():
        ax.text(0.05, y, f"- {r['source_dataset']}: {r['original_label']}", fontsize=9); y -= 0.05
    y -= 0.03
    ax.text(0.02, y, "EXCLUDED (avoid concept drift):", color=CB_PALETTE[3], fontweight="bold"); y -= 0.06
    for _, r in exc.iterrows():
        ax.text(0.05, y, f"- {r['source_dataset']}: {r['original_label']}", fontsize=9); y -= 0.05
    ax.text(0.5, 0.02, "Positives matched by shared disease semantics, NOT patient identity / paired acquisition.",
            ha="center", fontsize=8, style="italic")
    return save_figure(fig, "fig_dataset", "label_harmonization_diagram")


print("Intensity/HU, example-grid, and harmonization-diagram figures ready.")
''')
