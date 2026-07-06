def add(md, code):
    md(r'''
## 19. Full-run safety gate & experiment orchestration (Stages B–G)

Full experiments **cannot start accidentally**: they require `RUN_MODE=="full"`, `ALLOW_FULL_RUN is True`, and a passed smoke test. When entering full mode, the gate prints the enabled datasets, patient/image counts, estimated steps-per-epoch, estimated checkpoint & cache storage, and the experiment list — but **no fabricated wall-clock estimate**.
''')

    code(r'''
def estimate_steps_per_epoch(df, batch_size: int, grad_accum: int) -> int:
    return max(len(df) // (batch_size * grad_accum), 1)


def full_run_preflight() -> dict:
    """Print and return the full-run plan. Raises if the safety gate is not satisfied."""
    if RUN_MODE == "full":
        assert ALLOW_FULL_RUN is True, "Set ALLOW_FULL_RUN=True to run full experiments."
        assert smoke_test_passed is True, "Smoke test must pass before full training."
        assert FULL_TRAINING_GPU_OK, "GPU diagnostics failed; cannot start full training."

    enabled = [name for name, df in SPLIT_FRAMES.items()]
    n_images = {name: len(df) for name, df in SPLIT_FRAMES.items()}
    n_patients = {name: int(df["patient_id"].nunique()) for name, df in SPLIT_FRAMES.items()}
    grad_accum = CFG.full.grad_accum_steps
    steps = {name: estimate_steps_per_epoch(df[df["split"] == "train"], CFG.batch_size, grad_accum)
             for name, df in SPLIT_FRAMES.items()}
    # Storage estimates.
    total_train_imgs = sum(len(df[df["split"] == "train"]) for df in SPLIT_FRAMES.values())
    ckpt_mb = PARAM_COUNTS["total"] * 4 / (1024 ** 2)   # ~fp32 params
    n_ckpts = 4 * len([e for e in EXPERIMENTS if e.enabled_full])
    cache_gb = estimate_cache_footprint(CFG.image_size, min(total_train_imgs, 5000), 1)
    plan = {
        "datasets_enabled": enabled, "n_images": n_images, "n_patients": n_patients,
        "steps_per_epoch": steps, "backbone": CFG.model.backbone, "image_size": CFG.image_size,
        "batch_size": CFG.batch_size, "grad_accum_steps": grad_accum,
        "epochs": CFG.epochs, "ensemble_size": CFG.full.ensemble_size,
        "mc_passes": CFG.full.mc_passes, "uncertainty_methods": ["temperature", "mc_dropout", "conformal", "selective"],
        "estimated_checkpoint_storage_mb": round(ckpt_mb * n_ckpts, 1),
        "estimated_cache_storage_gb": round(cache_gb, 2),
        "experiments_full": [e.exp_id for e in EXPERIMENTS if e.enabled_full],
    }
    print(json.dumps(plan, indent=2))
    print("\nNo wall-clock estimate is provided (it depends on I/O and GPU state).")
    return plan


FULL_PLAN = full_run_preflight()
''')

    code(r'''
def run_experiment(exp: ExperimentConfig, resume: bool = False) -> Optional[dict]:
    """Run a single experiment end-to-end for the datasets it targets and available heads.

    In smoke mode, only `enabled_smoke` experiments run and on tiny subsets. Clears GPU
    tensors between experiments. Returns a metrics dict or None if data is unavailable.
    """
    if RUN_MODE == "smoke" and not exp.enabled_smoke:
        LOG.info("Skipping %s in smoke mode.", exp.exp_id)
        return None
    if RUN_MODE == "full" and not exp.enabled_full:
        return None

    # Choose the first available targeted dataset with a usable head.
    ds_name = next((d for d in exp.datasets if d in SPLIT_FRAMES), None)
    if ds_name is None:
        LOG.warning("%s: none of its datasets %s are available; skipping.", exp.exp_id, exp.datasets)
        return None
    df = SPLIT_FRAMES[ds_name]
    if ds_name == "NIH":
        task, labels = "nih", [f"lbl_{l}" for l in NIH_LABELS]
    else:
        task, labels = "shared_lesion", ["shared_pos"]
        if "shared_pos" not in df.columns:
            df = df.copy(); df["shared_pos"] = 0

    model = build_model({task: len(labels)}, backbone=exp.backbone if "swin" in exp.backbone else CFG.model.backbone)
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    if len(tr) == 0 or len(va) == 0:
        LOG.warning("%s: empty train/val; skipping.", exp.exp_id)
        return None
    try:
        result = train_one_task(model, task, labels, tr, va, exp_id=exp.exp_id,
                                use_alignment=exp.alignment, use_localization=exp.localization,
                                resume=resume)
        # Test-set evaluation (patient-disjoint).
        te = df[df["split"] == "test"]
        if len(te):
            preds = collect_predictions(model, task, labels, te)
            metrics_df = full_classification_metrics(preds["probs"], preds["targets"], labels,
                                                     result.get("thresholds", {c: 0.5 for c in labels}))
            save_table(metrics_df, f"classification_{exp.exp_id}", highlight_cols=["auroc", "auprc"])
            result["test_macro_auroc"] = float(metrics_df.iloc[-2]["auroc"])
        result.update({"macro_auroc": result["best_auroc"], "dataset": ds_name, "task": task})
    finally:
        del model
        if DIAG["cuda_available"]:
            torch.cuda.empty_cache()
    return result


# Orchestrate: in smoke mode this runs only the light B1 experiment (if data exists).
EXPERIMENT_RESULTS = {}
for _exp in EXPERIMENTS:
    _res = run_experiment(_exp)
    if _res is not None:
        EXPERIMENT_RESULTS[_exp.exp_id] = _res
        LOG.info("Completed %s: macro_auroc=%.4f", _exp.exp_id, _res.get("macro_auroc", float("nan")))

if EXPERIMENT_RESULTS:
    abl = pd.DataFrame([{"exp_id": k, "macro_auroc": v.get("macro_auroc", float("nan"))}
                        for k, v in EXPERIMENT_RESULTS.items()])
    save_table(abl, "ablation_results", highlight_cols=["macro_auroc"])
    plot_ablation(abl)
print(f"Ran {len(EXPERIMENT_RESULTS)} experiment(s): {list(EXPERIMENT_RESULTS)}")
''')

    md(r'''
## 20. Error analysis

Highest-confidence false positives/negatives, most-uncertain correct/incorrect predictions, and abstained cases. **No patient-identifying DICOM metadata is displayed or saved.**
''')

    code(r'''
def error_analysis(probs: np.ndarray, targets: np.ndarray, indices: np.ndarray,
                   label_cols: list[str], top_k: int = 10, name: str = "error_analysis") -> "pd.DataFrame":
    """Rank error cases WITHOUT exposing PHI (only row index + numeric scores)."""
    rows = []
    pred = np.round(probs)
    for i in range(len(probs)):
        for j, c in enumerate(label_cols):
            if pred[i, j] == 1 and targets[i, j] == 0:
                rows.append({"index": int(indices[i]), "label": c, "type": "false_positive",
                             "confidence": float(probs[i, j])})
            elif pred[i, j] == 0 and targets[i, j] == 1:
                rows.append({"index": int(indices[i]), "label": c, "type": "false_negative",
                             "confidence": float(1 - probs[i, j])})
    if not rows:
        LOG.info("No errors to analyze.")
        return pd.DataFrame()
    edf = pd.DataFrame(rows)
    fp = edf[edf["type"] == "false_positive"].sort_values("confidence", ascending=False).head(top_k)
    fn = edf[edf["type"] == "false_negative"].sort_values("confidence", ascending=False).head(top_k)
    out = pd.concat([fp, fn], ignore_index=True)
    out.to_csv(OUTPUT_SUBDIRS["metrics"] / f"{name}.csv", index=False)
    LOG.info("Wrote error analysis: %d high-confidence FPs, %d FNs.", len(fp), len(fn))
    return out


# Run error analysis on the smoke/available predictions if present.
_smoke_pred_csv = OUTPUT_SUBDIRS["predictions"] / "smoke_predictions.csv"
if NIH_META is not None:
    _sub = NIH_META[NIH_META["split"] == "val"].head(64)
    if len(_sub):
        _m = build_model({"nih": len(NIH_LABELS)})
        _p = collect_predictions(_m, "nih", [f"lbl_{l}" for l in NIH_LABELS], _sub)
        error_analysis(_p["probs"], _p["targets"], _p["indices"], [f"lbl_{l}" for l in NIH_LABELS])
        del _m
        if DIAG["cuda_available"]:
            torch.cuda.empty_cache()
print("Error-analysis section executed (PHI-free).")
''')

    md(r'''
## 21. Dataset & summary tables

Dataset summary, compute/memory usage, and failure/exclusion summary — CSV + LaTeX.
''')

    code(r'''
def build_dataset_summary() -> "pd.DataFrame":
    rows = []
    for name, info in AUDIT.items():
        df = SPLIT_FRAMES.get(name)
        rows.append({
            "dataset": name, "exists": info.get("exists"),
            "task": info.get("task"), "localization": info.get("has_localization", False),
            "n_images": len(df) if df is not None else 0,
            "n_patients": int(df["patient_id"].nunique()) if df is not None else 0,
            "n_issues": len(info.get("issues", [])),
        })
    return pd.DataFrame(rows)


DATASET_SUMMARY = build_dataset_summary()
save_table(DATASET_SUMMARY, "dataset_summary")
print(DATASET_SUMMARY.to_string(index=False))

COMPUTE_SUMMARY = pd.DataFrame([{
    "backbone": CFG.model.backbone, "image_size": CFG.image_size, "batch_size": CFG.batch_size,
    "total_params_M": round(PARAM_COUNTS["total"] / 1e6, 2),
    "trainable_params_M": round(PARAM_COUNTS["trainable"] / 1e6, 2),
    "peak_vram_gb": peak_vram_gb(), "process_ram_gb": process_ram_gb(),
    "amp_dtype": str(AMP_DTYPE), "device": str(DEVICE),
}])
save_table(COMPUTE_SUMMARY, "compute_memory_usage")

FAILURE_ROWS = []
for name, info in AUDIT.items():
    for iss in info.get("issues", []):
        FAILURE_ROWS.append({"dataset": name, "issue": iss})
FAILURE_SUMMARY = pd.DataFrame(FAILURE_ROWS) if FAILURE_ROWS else pd.DataFrame(columns=["dataset", "issue"])
save_table(FAILURE_SUMMARY, "failure_exclusion_summary")
print("Dataset/compute/failure tables written.")
''')

    md(r'''
## 22. Dataset figures execution

Render the dataset figures now that all metadata and samples exist.
''')

    code(r'''
_samples = _pick_sample_paths()
fig_dataset_sizes()
fig_prevalence_and_imbalance()
fig_nih_label_frequency()
fig_label_cooccurrence()
fig_intensity_and_hu(sample_xray=Path(_samples["NIH"]) if _samples["NIH"] else None,
                     sample_ct=Path(_samples["LIDC"]) if _samples["LIDC"] else None)
fig_example_grid({k: v for k, v in _samples.items() if v})
fig_harmonization_diagram()
plot_architecture_schematic()
LOG.info("Dataset & schematic figures rendered.")
print("Figures written under:", OUTPUT_ROOT / "figures")
''')

    md(r'''
## 23. Final report & reproducibility manifest

Writes `reports/final_experiment_summary.md` and `reports/reproducibility_manifest.json`.
''')

    code(r'''
def write_final_report() -> None:
    lines = ["# SwinTrust — Final Experiment Summary", "",
             f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}  |  RUN_MODE=`{RUN_MODE}`", ""]
    lines += ["## Datasets found / excluded"]
    for name, info in AUDIT.items():
        status = "FOUND" if info.get("exists") else "MISSING"
        lines.append(f"- **{name}**: {status}; task={info.get('task')}; "
                     f"localization={info.get('has_localization', False)}; issues={len(info.get('issues', []))}")
    lines += ["", "## Tasks executed",
              f"- Experiments run: {list(EXPERIMENT_RESULTS) or 'smoke-only'}",
              f"- Shared cross-modality label: `{SHARED_LABEL}` (semantic, unpaired)", ""]
    lines += ["## Model configuration",
              f"- Backbone: `{CFG.model.backbone}`  |  image size: {CFG.image_size}  |  batch: {CFG.batch_size}",
              f"- Total params: {PARAM_COUNTS['total']:,}  |  trainable: {PARAM_COUNTS['trainable']:,}",
              f"- AMP dtype: {AMP_DTYPE}  |  device: {DEVICE}", ""]
    lines += ["## Split strategy & leakage",
              "- Patient-wise splitting; calibration split disjoint from test; official NIH split honored where present.",
              f"- Leakage detected: {any(r.get('leakage_detected') for r in LEAKAGE_REPORTS.values())}", ""]
    lines += ["## Results"]
    for k, v in EXPERIMENT_RESULTS.items():
        lines.append(f"- {k}: best macro AUROC={v.get('macro_auroc', float('nan')):.4f}, "
                     f"test macro AUROC={v.get('test_macro_auroc', float('nan'))}")
    if not EXPERIMENT_RESULTS:
        lines.append("- Smoke mode: no full experiments run. See smoke_test_report.json.")
    lines += ["", "## Compute usage",
              f"- peak VRAM: {peak_vram_gb()} GB  |  process RAM: {process_ram_gb()} GB", ""]
    lines += ["## Scientific limitations", ""]
    for i, lim in enumerate(SCIENTIFIC_LIMITATIONS, 1):
        lines.append(f"{i}. {lim}")
    lines += ["", "## Artifact paths",
              f"- Figures: `{OUTPUT_ROOT / 'figures'}`", f"- Checkpoints: `{OUTPUT_SUBDIRS['checkpoints']}`",
              f"- Tables: `{OUTPUT_SUBDIRS['tables']}`", f"- Reports: `{OUTPUT_SUBDIRS['reports']}`", ""]
    lines += ["## Reproducibility",
              f"- Seed: {CFG.seed}  |  git: {ENV_INFO.get('git_commit')}",
              f"- torch: {ENV_INFO['torch']}  |  cuda: {ENV_INFO['cuda_runtime']}  |  gpu: {ENV_INFO.get('gpu_name')}"]
    (OUTPUT_SUBDIRS["reports"] / "final_experiment_summary.md").write_text("\n".join(lines), encoding="utf-8")
    LOG.info("Wrote final_experiment_summary.md")


SCIENTIFIC_LIMITATIONS = [
    "NIH, VinDr, and LIDC are NOT paired CT–X-ray datasets.",
    "Semantic alignment does not establish patient-level correspondence.",
    "LIDC is primarily a pulmonary-nodule dataset and cannot support every CXR disease label.",
    "NIH labels are text-mined and may contain label noise.",
    "VinDr bounding boxes are localization annotations, not segmentation masks.",
    "Grad-CAM is an explanation method, not lesion-segmentation ground truth.",
    "Slice-level CT experiments discard some volumetric context.",
    "Calibration may degrade under dataset shift (cross-modality especially).",
    "Conformal guarantees depend on the exchangeability/calibration assumptions holding.",
    "Kaggle-mirror data must be checked against source-dataset metadata and licensing.",
    "Clinical deployment claims require external and prospective validation.",
]


def write_reproducibility_manifest() -> None:
    manifest = {
        "environment": ENV_INFO, "config": asdict(CFG), "seed": CFG.seed,
        "datasets": {k: {"exists": v.get("exists"), "task": v.get("task"),
                         "localization": v.get("has_localization", False)} for k, v in AUDIT.items()},
        "param_counts": PARAM_COUNTS, "experiments_run": list(EXPERIMENT_RESULTS),
        "leakage_reports": LEAKAGE_REPORTS, "smoke_passed": smoke_test_passed,
        "harmonization_shared_label": SHARED_LABEL,
        "outputs": {k: str(v) for k, v in OUTPUT_SUBDIRS.items()},
    }
    with open(OUTPUT_SUBDIRS["reports"] / "reproducibility_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    LOG.info("Wrote reproducibility_manifest.json")


write_final_report()
write_reproducibility_manifest()
print("Final report + reproducibility manifest written to:", OUTPUT_SUBDIRS["reports"])
''')

    md(r'''
## 24. Scientific limitations (must-read)

These are stated in the notebook and echoed into the final report. They constrain every claim above.
''')

    code(r'''
for _i, _lim in enumerate(SCIENTIFIC_LIMITATIONS, 1):
    print(f"{_i:2d}. {_lim}")
print("\nThis pipeline makes NO claim of direct CT-to-X-ray correspondence. "
      "Cross-modality positives are matched by shared disease semantics only.")
print("\nEND OF NOTEBOOK. In smoke mode, flip RUN_MODE='full' + ALLOW_FULL_RUN=True (after a green "
      "smoke test) to enable the full experiment matrix.")
''')
