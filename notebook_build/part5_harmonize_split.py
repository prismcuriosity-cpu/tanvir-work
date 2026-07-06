def add(md, code):
    md(r'''
## 5. Label harmonization & scientifically-defensible task formulation

The three datasets are **not** patient-paired. We therefore define a **shared semantic label** — `pulmonary_nodule_or_mass` — matched by disease *concept*, not by patient or acquisition. The harmonization table below records every source label, its harmonized target, and the inclusion/exclusion justification.

> **Cross-modality positives are matched by shared disease semantics rather than patient identity or paired acquisition.** No claim of direct CT-to-X-ray correspondence is made anywhere in this pipeline.
''')

    code(r'''
SHARED_LABEL = "pulmonary_nodule_or_mass"

# Explicit, auditable harmonization map. Each row justifies inclusion/exclusion.
HARMONIZATION_ROWS = [
    # source, original_label, harmonized_label, included, justification
    ("NIH",   "Nodule",  SHARED_LABEL, True,  "Focal pulmonary nodule <3cm; core shared lesion concept."),
    ("NIH",   "Mass",    SHARED_LABEL, True,  "Pulmonary mass >=3cm; shared lesion concept with nodule."),
    ("NIH",   "Infiltration", None,    False, "Airspace opacity, not a discrete nodule/mass; excluded to avoid concept drift."),
    ("NIH",   "Effusion",     None,    False, "Pleural fluid, unrelated to nodule/mass semantics."),
    ("NIH",   "Cardiomegaly", None,    False, "Cardiac silhouette; not a pulmonary lesion."),
    ("NIH",   "No Finding",   None,    False, "Absence label; used only as negative, never an independent disease."),
    ("VinDr", "Nodule/Mass",  SHARED_LABEL, True, "VinDr combined nodule/mass finding maps directly to shared label."),
    ("VinDr", "Lung tumor",   SHARED_LABEL, True, "Explicitly mapped: neoplastic pulmonary lesion, semantically a mass."),
    ("VinDr", "Pulmonary fibrosis", None,  False, "Interstitial pattern, not a discrete lesion."),
    ("LIDC",  "nodule (CT slice with annotated nodule)", SHARED_LABEL, True,
              "CT slice containing an annotated pulmonary nodule = positive for shared lesion."),
    ("LIDC",  "non-nodule slice", None, False, "Negative CT slice; used as negative only."),
]
HARMONIZATION_DF = pd.DataFrame(
    HARMONIZATION_ROWS,
    columns=["source_dataset", "original_label", "harmonized_label", "included", "justification"],
)
HARMONIZATION_DF["decision"] = HARMONIZATION_DF["included"].map({True: "INCLUDE", False: "EXCLUDE"})
HARMONIZATION_DF.to_csv(OUTPUT_SUBDIRS["tables"] / "label_harmonization.csv", index=False)
print(HARMONIZATION_DF.to_string(index=False))
LOG.info("Wrote label_harmonization.csv (%d rows).", len(HARMONIZATION_DF))
''')

    code(r'''
def add_shared_label_columns() -> None:
    """Attach the harmonized `shared_pos` column to each available metadata frame."""
    if NIH_META is not None:
        NIH_META["shared_pos"] = ((NIH_META.get("lbl_Nodule", 0) == 1) |
                                  (NIH_META.get("lbl_Mass", 0) == 1)).astype(int)
    if VINDR_LABELS_TRAIN is not None:
        # Find a nodule/mass/lung-tumor column case-insensitively.
        cand = [c for c in VINDR_LABELS_TRAIN.columns
                if any(k in c.lower() for k in ("nodule", "mass", "tumor"))]
        if cand:
            VINDR_LABELS_TRAIN["shared_pos"] = (VINDR_LABELS_TRAIN[cand].fillna(0).astype(float).sum(axis=1) > 0).astype(int)
        else:
            VINDR_LABELS_TRAIN["shared_pos"] = 0
            LOG.warning("VinDr: no nodule/mass/tumor label column found; shared_pos set to 0.")


add_shared_label_columns()
print("shared_pos attached where metadata exists.")
if NIH_META is not None:
    print("NIH shared positives:", int(NIH_META["shared_pos"].sum()), "/", len(NIH_META))
if VINDR_LABELS_TRAIN is not None:
    print("VinDr shared positives:", int(VINDR_LABELS_TRAIN["shared_pos"].sum()), "/", len(VINDR_LABELS_TRAIN))
''')

    md(r'''
## 6. Data-leakage prevention

Mandatory checks: patient-wise splitting whenever patient IDs exist, official splits where provided, no patient in two splits, no CT slices from one scan across splits, and a dedicated **calibration** split disjoint from **test**. The pipeline **stops** on confirmed leakage and writes `reports/data_leakage_report.json`.
''')

    code(r'''
from sklearn.model_selection import train_test_split


def patient_wise_split(df: "pd.DataFrame", patient_col: str = "patient_id",
                       fracs: tuple = (0.6, 0.15, 0.1, 0.15),
                       seed: int = 42,
                       respect_official: bool = True) -> "pd.DataFrame":
    """Assign each row to train/val/calib/test at the *patient* level (no patient in two splits).

    If an `official_split` column marks a test set, those patients are locked to test and the
    remaining patients are split into train/val/calib. Returns df with a new `split` column.
    """
    assert abs(sum(fracs) - 1.0) < 1e-6, "fracs must sum to 1"
    df = df.copy()
    df["split"] = "unassigned"

    locked_test_patients: set = set()
    if respect_official and "official_split" in df.columns:
        locked_test_patients = set(df.loc[df["official_split"] == "test", patient_col].astype(str))

    patients = df.loc[~df[patient_col].astype(str).isin(locked_test_patients), patient_col].astype(str).unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    # Re-normalize train/val/calib fractions over the non-locked pool.
    tr, va, ca, te = fracs
    if locked_test_patients:
        pool = tr + va + ca
        tr_n = int(n * tr / pool)
        va_n = int(n * va / pool)
        train_p = set(patients[:tr_n])
        val_p = set(patients[tr_n:tr_n + va_n])
        calib_p = set(patients[tr_n + va_n:])
        test_p = locked_test_patients
    else:
        tr_n = int(n * tr); va_n = int(n * va); ca_n = int(n * ca)
        train_p = set(patients[:tr_n])
        val_p = set(patients[tr_n:tr_n + va_n])
        calib_p = set(patients[tr_n + va_n:tr_n + va_n + ca_n])
        test_p = set(patients[tr_n + va_n + ca_n:])

    def assign(pid: str) -> str:
        pid = str(pid)
        if pid in test_p: return "test"
        if pid in train_p: return "train"
        if pid in val_p: return "val"
        if pid in calib_p: return "calib"
        return "train"
    df["split"] = df[patient_col].map(assign)
    return df


def check_leakage(df: "pd.DataFrame", patient_col: str = "patient_id", name: str = "") -> dict:
    """Verify no patient appears in more than one split. Returns a report dict."""
    rep: dict[str, Any] = {"dataset": name, "n_rows": int(len(df)),
                           "n_patients": int(df[patient_col].nunique())}
    per_split = df.groupby("split")[patient_col].apply(lambda s: set(s.astype(str)))
    splits = list(per_split.index)
    overlaps = {}
    leaked = False
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            inter = per_split[splits[i]] & per_split[splits[j]]
            if inter:
                overlaps[f"{splits[i]}&{splits[j]}"] = len(inter)
                leaked = True
    rep["split_patient_overlaps"] = overlaps
    rep["calib_test_disjoint"] = ("calib&test" not in overlaps)
    rep["split_counts"] = df["split"].value_counts().to_dict()
    rep["leakage_detected"] = leaked
    return rep


LEAKAGE_REPORTS = {}
SPLIT_FRAMES = {}

if NIH_META is not None:
    NIH_META = patient_wise_split(NIH_META, seed=CFG.seed)
    SPLIT_FRAMES["NIH"] = NIH_META
    LEAKAGE_REPORTS["NIH"] = check_leakage(NIH_META, name="NIH")

if VINDR_LABELS_TRAIN is not None:
    # VinDr train has no held-out test patients here; split by image_id (its leakage unit).
    VINDR_LABELS_TRAIN = patient_wise_split(VINDR_LABELS_TRAIN, patient_col="image_id",
                                            respect_official=False, seed=CFG.seed)
    SPLIT_FRAMES["VinDr"] = VINDR_LABELS_TRAIN
    LEAKAGE_REPORTS["VinDr"] = check_leakage(VINDR_LABELS_TRAIN, patient_col="image_id", name="VinDr")

with open(OUTPUT_SUBDIRS["reports"] / "data_leakage_report.json", "w", encoding="utf-8") as f:
    json.dump(LEAKAGE_REPORTS, f, indent=2, default=str)

print(json.dumps(LEAKAGE_REPORTS, indent=2, default=str))
_any_leak = any(r.get("leakage_detected") for r in LEAKAGE_REPORTS.values())
if _any_leak:
    raise RuntimeError("Patient leakage detected across splits. See data_leakage_report.json. Halting.")
LOG.info("Leakage checks passed for: %s", list(LEAKAGE_REPORTS))
''')

    md(r'''
## 7. Class imbalance reporting

For every task we report positives, negatives, prevalence, imbalance ratio, and missing-label rate. Weighted sampling and extreme positive weighting are **not** combined without an explicit warning.
''')

    code(r'''
def imbalance_report(df: "pd.DataFrame", label_cols: list[str], name: str) -> "pd.DataFrame":
    """Per-label positive/negative counts, prevalence, imbalance ratio, missing rate."""
    rows = []
    n = len(df)
    for c in label_cols:
        if c not in df.columns:
            continue
        vals = pd.to_numeric(df[c], errors="coerce")
        missing = int(vals.isna().sum())
        pos = int((vals == 1).sum())
        neg = int((vals == 0).sum())
        prev = pos / n if n else float("nan")
        ratio = (neg / pos) if pos > 0 else float("inf")
        rows.append({"dataset": name, "label": c, "positives": pos, "negatives": neg,
                     "prevalence": round(prev, 4), "imbalance_ratio": round(ratio, 2) if math.isfinite(ratio) else None,
                     "missing_rate": round(missing / n, 4) if n else None, "valid_n": n - missing})
    out = pd.DataFrame(rows)
    return out


IMBALANCE_TABLES = {}
if NIH_META is not None:
    IMBALANCE_TABLES["NIH"] = imbalance_report(NIH_META, [f"lbl_{l}" for l in NIH_LABELS] + ["shared_pos"], "NIH")
    print(IMBALANCE_TABLES["NIH"].to_string(index=False))
if VINDR_LABELS_TRAIN is not None:
    IMBALANCE_TABLES["VinDr"] = imbalance_report(VINDR_LABELS_TRAIN, ["shared_pos"], "VinDr")

if IMBALANCE_TABLES:
    pd.concat(IMBALANCE_TABLES.values(), ignore_index=True).to_csv(
        OUTPUT_SUBDIRS["tables"] / "class_imbalance.csv", index=False)
    LOG.info("Wrote class_imbalance.csv")
''')
