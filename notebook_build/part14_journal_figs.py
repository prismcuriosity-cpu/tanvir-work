def add(md, code):
    md(r'''
## 17. Journal-ready result figures & architecture schematic

Reusable plotting functions for the paper. Each saves PNG(300dpi)+PDF+SVG and, where relevant, a CSV of the underlying data. Formatting is colorblind-safe, single/double-column friendly, with `(a)/(b)/...` panel labels. The **pipeline schematic is generated in Python** so it is always reproducible.
''')

    code(r'''
def plot_training_curves(history: list, exp_id: str) -> Optional[dict]:
    if not history:
        return None
    h = pd.DataFrame(history)
    h.to_csv(OUTPUT_SUBDIRS["fig_training"] / f"{exp_id}_curves_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    if "val_loss" in h:
        ax.plot(h["epoch"], h["val_loss"], color=CB_PALETTE[3], marker="o", label="val loss")
    if "train_loss_cls" in h:
        ax.plot(h["epoch"], h["train_loss_cls"], color=CB_PALETTE[0], marker="s", label="train cls loss")
    ax2 = ax.twinx()
    if "macro_auroc" in h:
        ax2.plot(h["epoch"], h["macro_auroc"], color=CB_PALETTE[2], marker="^", label="macro AUROC")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax2.set_ylabel("macro AUROC")
    ax.set_title(f"Training/validation — {exp_id}")
    lines, labels = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines + l2, labels + lab2, loc="best", fontsize=8)
    return save_figure(fig, "fig_training", f"{exp_id}_training_curves")


def plot_roc_pr(probs, targets, label_cols, name: str) -> Optional[dict]:
    from sklearn.metrics import roc_curve, precision_recall_curve
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, c in enumerate(label_cols[:8]):
        yt = targets[:, i]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        fpr, tpr, _ = roc_curve(yt, probs[:, i])
        axes[0].plot(fpr, tpr, color=CB_PALETTE[i % len(CB_PALETTE)], label=c, lw=1.3)
        pr, rc, _ = precision_recall_curve(yt, probs[:, i])
        axes[1].plot(rc, pr, color=CB_PALETTE[i % len(CB_PALETTE)], lw=1.3)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_xlabel("false positive rate"); axes[0].set_ylabel("true positive rate")
    axes[0].set_title("ROC curves"); axes[0].legend(fontsize=7); _panel_letter(axes[0], "a")
    axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision")
    axes[1].set_title("Precision–recall curves"); _panel_letter(axes[1], "b")
    return save_figure(fig, "fig_classification", f"{name}_roc_pr")


def plot_reliability(probs, targets, name: str, n_bins: int = 15) -> dict:
    conf = probs.ravel(); y = targets.ravel()
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys, cnts = [], [], []
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum():
            xs.append(conf[m].mean()); ys.append(y[m].mean()); cnts.append(int(m.sum()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].plot(xs, ys, color=CB_PALETTE[0], marker="o")
    axes[0].set_xlabel("mean predicted prob"); axes[0].set_ylabel("empirical positive rate")
    axes[0].set_title(f"Reliability (ECE={expected_calibration_error(probs, targets):.3f})")
    _panel_letter(axes[0], "a")
    axes[1].hist(conf, bins=n_bins, color=CB_PALETTE[1])
    axes[1].set_xlabel("predicted probability"); axes[1].set_ylabel("count")
    axes[1].set_title("Confidence histogram"); _panel_letter(axes[1], "b")
    pd.DataFrame({"mean_pred": xs, "emp_rate": ys, "count": cnts}).to_csv(
        OUTPUT_SUBDIRS["fig_calibration"] / f"{name}_reliability_data.csv", index=False)
    return save_figure(fig, "fig_calibration", f"{name}_reliability")


def plot_risk_coverage(selective: dict, name: str) -> dict:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(selective["coverage_grid"], selective["risk_grid"], color=CB_PALETTE[3])
    ax.set_xlabel("coverage"); ax.set_ylabel("selective risk (error)")
    ax.set_title(f"Risk–coverage (AURC={selective['aurc']:.3f})")
    pd.DataFrame({"coverage": selective["coverage_grid"], "risk": selective["risk_grid"]}).to_csv(
        OUTPUT_SUBDIRS["fig_calibration"] / f"{name}_risk_coverage_data.csv", index=False)
    return save_figure(fig, "fig_calibration", f"{name}_risk_coverage")


def plot_conformal_coverage(targets_alphas: list, name: str) -> Optional[dict]:
    """Empirical vs target coverage across alpha levels. `targets_alphas` = list of (target, empirical)."""
    if not targets_alphas:
        return None
    tg = [t for t, _ in targets_alphas]; em = [e for _, e in targets_alphas]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.scatter(tg, em, color=CB_PALETTE[2], zorder=3)
    ax.set_xlabel("target coverage (1-alpha)"); ax.set_ylabel("empirical coverage")
    ax.set_title("Conformal coverage")
    return save_figure(fig, "fig_calibration", f"{name}_conformal_coverage")


print("Journal figures pt.1 ready (training, ROC/PR, reliability, risk-coverage, conformal).")
''')

    code(r'''
def plot_localization(loc_metrics: dict, ious: list, name: str) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if ious:
        axes[0].hist(ious, bins=20, color=CB_PALETTE[0])
    axes[0].set_xlabel("IoU"); axes[0].set_ylabel("count"); axes[0].set_title("Localization IoU distribution")
    _panel_letter(axes[0], "a")
    acc = loc_metrics.get("acc_at_iou", {})
    if acc:
        axes[1].bar(list(acc.keys()), list(acc.values()), color=CB_PALETTE[1])
    axes[1].set_xlabel("IoU threshold"); axes[1].set_ylabel("localization accuracy")
    axes[1].set_title(f"Acc@IoU (pointing-game={loc_metrics.get('pointing_game', float('nan')):.3f})")
    _panel_letter(axes[1], "b")
    return save_figure(fig, "fig_localization", f"{name}_localization")


def plot_gradcam_panel(image_hwc, cam, gt_box=None, pred_box=None, title="", name="gradcam") -> dict:
    """Grad-CAM comparison panel: image | heatmap | overlay (+ boxes)."""
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    img = (image_hwc * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1) if image_hwc.max() > 1.01 or image_hwc.min() < 0 else image_hwc
    axes[0].imshow(img); axes[0].set_title("normalized image"); axes[0].axis("off"); _panel_letter(axes[0], "a")
    axes[1].imshow(cam, cmap="jet"); axes[1].set_title("Grad-CAM heatmap"); axes[1].axis("off"); _panel_letter(axes[1], "b")
    axes[2].imshow(img); axes[2].imshow(cam, cmap="jet", alpha=0.45); axes[2].set_title("overlay"); axes[2].axis("off")
    for box, col in ((gt_box, "lime"), (pred_box, "cyan")):
        if box is not None:
            x0, y0, x1, y1 = box
            axes[2].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=col, lw=2))
    _panel_letter(axes[2], "c")
    fig.suptitle(title, fontsize=10)
    return save_figure(fig, "fig_localization", f"{name}_panel")


def plot_embeddings(embeddings, labels, modalities, name: str, method: str = "umap") -> Optional[dict]:
    """2D projection of shared embeddings colored by shared label / modality."""
    if len(embeddings) < 5:
        return None
    proj = None
    if method == "umap" and HAS_UMAP:
        import umap
        proj = umap.UMAP(n_neighbors=min(15, len(embeddings) - 1), random_state=CFG.seed).fit_transform(embeddings)
    else:
        from sklearn.manifold import TSNE
        proj = TSNE(n_components=2, perplexity=min(30, max(5, len(embeddings) // 4)),
                    random_state=CFG.seed).fit_transform(embeddings)
        method = "tsne"
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = np.asarray(labels); modalities = np.asarray(modalities)
    for lab, marker in [(1, "o"), (0, "x")]:
        for mod, col in [(0, CB_PALETTE[0]), (1, CB_PALETTE[3])]:
            m = (labels == lab) & (modalities == mod)
            if m.any():
                ax.scatter(proj[m, 0], proj[m, 1], c=col, marker=marker, s=18, alpha=0.7,
                           label=f"{'pos' if lab else 'neg'}/{'xray' if mod==0 else 'ct'}")
    ax.set_title(f"Cross-modality embedding ({method.upper()})")
    ax.legend(fontsize=7); ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
    pd.DataFrame({"x": proj[:, 0], "y": proj[:, 1], "label": labels, "modality": modalities}).to_csv(
        OUTPUT_SUBDIRS["fig_cross_modality"] / f"{name}_{method}_data.csv", index=False)
    return save_figure(fig, "fig_cross_modality", f"{name}_{method}")


print("Journal figures pt.2 ready (localization, Grad-CAM panel, embeddings).")
''')

    code(r'''
def plot_forest(comparison_rows: list, name: str) -> Optional[dict]:
    """Model-comparison forest plot with 95% CIs. rows: {'label','mean','ci_low','ci_high'}."""
    if not comparison_rows:
        return None
    df = pd.DataFrame(comparison_rows)
    df.to_csv(OUTPUT_SUBDIRS["fig_classification"] / f"{name}_forest_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(df) + 1.5))
    y = np.arange(len(df))
    ax.errorbar(df["mean"], y, xerr=[df["mean"] - df["ci_low"], df["ci_high"] - df["mean"]],
                fmt="o", color=CB_PALETTE[0], capsize=3)
    ax.set_yticks(y); ax.set_yticklabels(df["label"])
    ax.set_xlabel("AUROC (95% patient-bootstrap CI)"); ax.set_title("Model comparison")
    ax.axvline(0.5, color="grey", ls=":")
    return save_figure(fig, "fig_classification", f"{name}_forest")


def plot_ablation(ablation_df: "pd.DataFrame", name: str = "ablation") -> Optional[dict]:
    if ablation_df is None or ablation_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(ablation_df["exp_id"], ablation_df["macro_auroc"], color=CB_PALETTE[:len(ablation_df)])
    ax.set_ylabel("macro AUROC"); ax.set_title("Ablation study")
    ax.set_xticklabels(ablation_df["exp_id"], rotation=45, ha="right")
    return save_figure(fig, "fig_classification", f"{name}_chart")


def plot_transfer_matrix(matrix: np.ndarray, row_labels: list, col_labels: list, name: str) -> dict:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if not math.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                        color="white" if matrix[i, j] < 0.8 else "black", fontsize=8)
    ax.set_title("Train→Test transfer (AUROC)"); fig.colorbar(im, ax=ax, fraction=0.046)
    return save_figure(fig, "fig_cross_modality", f"{name}_transfer_matrix")


def plot_tradeoff(rows: list, name: str = "tradeoff") -> Optional[dict]:
    """Accuracy/calibration/compute trade-off. rows: {'label','auroc','ece','compute'}."""
    if not rows:
        return None
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 5))
    sizes = (df["compute"].rank() * 60 + 30) if "compute" in df else 60
    sc = ax.scatter(df["ece"], df["auroc"], s=sizes, c=range(len(df)), cmap="plasma")
    for _, r in df.iterrows():
        ax.annotate(r["label"], (r["ece"], r["auroc"]), fontsize=7)
    ax.set_xlabel("ECE (lower better)"); ax.set_ylabel("macro AUROC (higher better)")
    ax.set_title("Accuracy / calibration / compute trade-off")
    return save_figure(fig, "fig_classification", f"{name}")


def plot_architecture_schematic(name: str = "architecture") -> dict:
    """Reproducible Python-drawn pipeline schematic (no external image)."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(11, 7)); ax.axis("off")
    ax.set_xlim(0, 11); ax.set_ylim(0, 9)
    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc=color, ec="black", alpha=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, wrap=True)
    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color="grey"))
    box(0.2, 7.6, 1.9, 0.7, "NIH X-ray", CB_PALETTE[5])
    box(0.2, 6.7, 1.9, 0.7, "VinDr X-ray", CB_PALETTE[5])
    box(0.2, 5.6, 1.9, 0.7, "LIDC CT", CB_PALETTE[1])
    box(2.6, 7.1, 1.7, 0.7, "X-ray adapter", CB_PALETTE[0])
    box(2.6, 5.6, 1.7, 0.7, "CT adapter", CB_PALETTE[0])
    box(4.8, 6.3, 2.2, 0.9, "Shared Swin\nencoder", CB_PALETTE[2])
    box(7.6, 7.6, 3.0, 0.7, "Dataset-specific heads", CB_PALETTE[4])
    box(7.6, 6.5, 3.0, 0.7, "Shared lesion head", CB_PALETTE[4])
    box(7.6, 5.4, 3.0, 0.7, "Explanation maps", CB_PALETTE[4])
    box(4.3, 3.6, 3.0, 0.8, "Combined objective\n(cls+align+loc+cal)", CB_PALETTE[3])
    box(4.3, 2.2, 3.0, 0.7, "Calibration & uncertainty", CB_PALETTE[6])
    box(4.3, 1.1, 3.0, 0.7, "Selective prediction / abstention", CB_PALETTE[6])
    for y in (7.9, 7.0):
        arrow(2.1, y, 2.6, 7.45)
    arrow(2.1, 5.95, 2.6, 5.95)
    arrow(4.3, 7.45, 4.8, 6.9); arrow(4.3, 5.95, 4.8, 6.6)
    for y in (7.95, 6.85, 5.75):
        arrow(7.0, 6.75, 7.6, y)
    for y in (7.9, 6.8, 5.7):
        arrow(9.1, y, 6.5, 4.2)
    arrow(5.8, 3.6, 5.8, 2.9); arrow(5.8, 2.2, 5.8, 1.8)
    ax.set_title("SwinTrust pipeline (semantic cross-modality; NOT patient-paired)", fontsize=11)
    return save_figure(fig, "fig_cross_modality", name)


print("Journal figures pt.3 ready (forest, ablation, transfer, trade-off, architecture schematic).")
''')
