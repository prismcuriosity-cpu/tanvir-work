def add(md, code):
    md(r'''
## 15. Classification evaluation, bootstrap CIs & statistical comparison

Full metric suite (per-class/macro/micro AUROC & AUPRC, F1, sensitivity, specificity, precision, balanced accuracy, confusion matrices for binary/shared tasks) with **validation-tuned** thresholds. Patient-level bootstrap gives 95% CIs; model comparisons use paired patient-level resampling of the *difference*. We never fabricate p-values or claim unsupported significance.
''')

    code(r'''
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             confusion_matrix, balanced_accuracy_score)


def full_classification_metrics(probs: np.ndarray, targets: np.ndarray, label_cols: list[str],
                                thresholds: dict) -> "pd.DataFrame":
    """Per-class metrics with validation-tuned thresholds; undefined metrics -> NaN + warning."""
    rows = []
    for i, c in enumerate(label_cols):
        yt = targets[:, i]
        pp = probs[:, i]
        thr = thresholds.get(c, 0.5)
        pred = (pp >= thr).astype(int)
        if yt.sum() == 0 or yt.sum() == len(yt):
            auroc = auprc = float("nan")
            LOG.warning("Class %s has no positive/negative in test; AUROC/AUPRC=NaN.", c)
        else:
            auroc = float(roc_auc_score(yt, pp))
            auprc = float(average_precision_score(yt, pp))
        tn, fp, fn, tp = (confusion_matrix(yt, pred, labels=[0, 1]).ravel()
                          if len(np.unique(yt)) > 0 else (0, 0, 0, 0))
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rows.append({"label": c, "auroc": auroc, "auprc": auprc,
                     "f1": float(f1_score(yt, pred, zero_division=0)),
                     "sensitivity": sens, "specificity": spec, "precision": prec,
                     "balanced_acc": float(balanced_accuracy_score(yt, pred)) if len(np.unique(yt)) > 1 else float("nan"),
                     "threshold": thr, "n_pos": int(yt.sum())})
    df = pd.DataFrame(rows)
    # Macro / micro summaries.
    valid = df.dropna(subset=["auroc"])
    summary = {"label": "MACRO", "auroc": valid["auroc"].mean(), "auprc": valid["auprc"].mean(),
               "f1": df["f1"].mean(), "sensitivity": df["sensitivity"].mean(),
               "specificity": df["specificity"].mean(), "precision": df["precision"].mean(),
               "balanced_acc": df["balanced_acc"].mean(), "threshold": np.nan, "n_pos": int(df["n_pos"].sum())}
    try:
        micro_auroc = roc_auc_score(targets.ravel(), probs.ravel()) if targets.sum() else float("nan")
        micro_auprc = average_precision_score(targets.ravel(), probs.ravel()) if targets.sum() else float("nan")
    except ValueError:
        micro_auroc = micro_auprc = float("nan")
    micro = {"label": "MICRO", "auroc": micro_auroc, "auprc": micro_auprc, "f1": np.nan,
             "sensitivity": np.nan, "specificity": np.nan, "precision": np.nan,
             "balanced_acc": np.nan, "threshold": np.nan, "n_pos": int(targets.sum())}
    return pd.concat([df, pd.DataFrame([summary, micro])], ignore_index=True)


def patient_bootstrap_ci(probs: np.ndarray, targets: np.ndarray, patient_ids: np.ndarray,
                         metric: str = "auroc", n_boot: int = 500, seed: int = 42,
                         label_idx: int = 0) -> dict:
    """Patient-level bootstrap 95% CI for a single-label metric. Resamples *patients*, not rows."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(patient_ids)
    pid_to_rows = {p: np.where(patient_ids == p)[0] for p in uniq}
    scores = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pid_to_rows[p] for p in sampled])
        yt = targets[rows, label_idx]
        pp = probs[rows, label_idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        try:
            s = roc_auc_score(yt, pp) if metric == "auroc" else average_precision_score(yt, pp)
            scores.append(s)
        except ValueError:
            continue
    if not scores:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}
    return {"mean": float(np.mean(scores)), "ci_low": float(np.percentile(scores, 2.5)),
            "ci_high": float(np.percentile(scores, 97.5)), "n_boot": len(scores)}


def paired_bootstrap_diff(probs_a, probs_b, targets, patient_ids, label_idx=0,
                          n_boot=500, seed=42) -> dict:
    """Paired patient-level bootstrap of AUROC difference (model A - model B) on the same cases.

    Returns mean difference + 95% CI. Explicitly EXPLORATORY: no p-value is fabricated.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(patient_ids)
    pid_to_rows = {p: np.where(patient_ids == p)[0] for p in uniq}
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pid_to_rows[p] for p in sampled])
        yt = targets[rows, label_idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        try:
            a = roc_auc_score(yt, probs_a[rows, label_idx])
            b = roc_auc_score(yt, probs_b[rows, label_idx])
            diffs.append(a - b)
        except ValueError:
            continue
    if not diffs:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "note": "insufficient positives; exploratory only"}
    return {"mean_diff": float(np.mean(diffs)), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "n_boot": len(diffs),
            "note": "Exploratory paired bootstrap; CI excluding 0 is suggestive, not a significance test."}


print("Classification evaluation + bootstrap statistics ready.")
''')

    md(r'''
### 15.1 Output tables (CSV + LaTeX-ready)

Consistent decimal precision; the LaTeX version highlights best/second-best per metric column with `\textbf{}` / `\underline{}`.
''')

    code(r'''
def save_table(df: "pd.DataFrame", name: str, float_fmt: str = "%.4f",
               highlight_cols: Optional[list[str]] = None) -> dict:
    """Write a CSV and a LaTeX-ready .tex. In LaTeX, best/second-best per highlight column
    are bolded/underlined. Returns written paths."""
    csv_path = OUTPUT_SUBDIRS["tables"] / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    ltx = df.copy()
    if highlight_cols:
        for col in highlight_cols:
            if col not in ltx.columns:
                continue
            vals = pd.to_numeric(ltx[col], errors="coerce")
            order = vals.sort_values(ascending=False).index.tolist()
            best = order[0] if len(order) > 0 else None
            second = order[1] if len(order) > 1 else None
            def fmt(v, idx):
                if pd.isna(v):
                    return "--"
                s = float_fmt % v
                if idx == best:
                    return "\\textbf{%s}" % s
                if idx == second:
                    return "\\underline{%s}" % s
                return s
            ltx[col] = [fmt(v, idx) for idx, v in vals.items()]
    tex_path = OUTPUT_SUBDIRS["tables"] / f"{name}.tex"
    try:
        tex = ltx.to_latex(index=False, escape=False, float_format=lambda x: float_fmt % x)
        tex_path.write_text(tex, encoding="utf-8")
    except Exception as exc:
        LOG.warning("LaTeX export failed for %s: %s", name, exc)
    LOG.info("Saved table %s (csv + tex).", name)
    return {"csv": str(csv_path), "tex": str(tex_path)}


print("save_table ready (CSV + LaTeX with best/second-best highlighting).")
''')
