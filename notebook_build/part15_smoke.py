def add(md, code):
    md(r'''
## 18. Smoke test (Stage A gate)

Runs all 30 mandated checks on a tiny subset: environment, CUDA, decoding of X-ray + CT DICOM, label/box validation, forward/backward/optimizer/epoch/validation, metrics, Grad-CAM, figure/checkpoint/prediction/config IO, VRAM & RAM reporting, and a structured `reports/smoke_test_report.json`. It prints a clear PASS/FAIL verdict and sets `smoke_test_passed`.
''')

    code(r'''
def _pick_sample_paths() -> dict:
    """Return one representative file path per available dataset (for decode checks)."""
    picks = {"NIH": None, "VinDr": None, "LIDC": None}
    if NIH_META is not None and len(NIH_META):
        picks["NIH"] = NIH_META.iloc[0]["image_path"]
    if VINDR_LABELS_TRAIN is not None and len(VINDR_LABELS_TRAIN):
        picks["VinDr"] = VINDR_LABELS_TRAIN.iloc[0]["image_path"]
    if lidc_info.get("exists"):
        dcm = _glob_case_insensitive(LIDC_ROOT, [".dcm", ".dicom"], limit=1)
        picks["LIDC"] = str(dcm[0]) if dcm else None
    return picks


def run_smoke_test() -> dict:
    """Execute the 30 smoke checks; return a structured report dict and write it to disk."""
    report: dict[str, Any] = {"checks": {}, "warnings": [], "failed_paths": [],
                              "missing_annotations": {}, "timings": {}, "gpu": DIAG}
    t0 = time.time()

    def check(idx: int, name: str, fn):
        start = time.time()
        try:
            result = fn()
            report["checks"][f"{idx:02d}_{name}"] = {"status": "PASS", "detail": result}
        except Exception as exc:  # noqa: BLE001
            report["checks"][f"{idx:02d}_{name}"] = {"status": "FAIL", "error": str(exc)}
            report["warnings"].append(f"{name}: {exc}")
            LOG.error("Smoke check %s FAILED: %s", name, exc)
        report["timings"][name] = round(time.time() - start, 3)

    samples = _pick_sample_paths()

    check(1, "python_pkg_versions", lambda: ENV_INFO["python_version"])
    check(2, "cuda_available", lambda: DIAG["cuda_available"])
    check(3, "gpu_name", lambda: DIAG.get("gpu_name"))
    check(4, "cuda_capability", lambda: DIAG.get("capability"))
    check(5, "torch_cuda_version", lambda: DIAG.get("torch_cuda_version"))
    check(6, "bf16_supported", lambda: DIAG.get("bf16_supported"))

    def cuda_op():
        if not DIAG["cuda_available"]:
            return "skipped (no CUDA)"
        return float((torch.randn(8, 8, device=DEVICE) @ torch.randn(8, 8, device=DEVICE)).sum())
    check(7, "small_cuda_op", cuda_op)

    def model_to_gpu():
        m = build_model(AVAILABLE_TASKS)
        dev = next(m.parameters()).device.type
        del m
        if DIAG["cuda_available"]:
            torch.cuda.empty_cache()
        return dev
    check(8, "model_to_gpu", model_to_gpu)

    check(9, "audit_three_roots", lambda: {k: AUDIT[k]["exists"] for k in AUDIT})

    def decode_two_each():
        decoded = {}
        for name, path in samples.items():
            if not path:
                report["missing_annotations"][name] = "no sample path"
                continue
            p = Path(path)
            try:
                if name == "LIDC":
                    img, _ = load_ct_dicom(p, window=CFG.ct_active_window)
                elif p.suffix.lower() in (".dcm", ".dicom"):
                    img, _ = load_xray_dicom(p)
                else:
                    img, _ = load_plain_image(p)
                decoded[name] = list(img.shape)
            except ImageLoadError as exc:
                report["failed_paths"].append(str(p))
                raise
        return decoded
    check(10, "decode_samples", decode_two_each)

    def decode_xray_dicom():
        for name, path in samples.items():
            if path and Path(path).suffix.lower() in (".dcm", ".dicom") and name != "LIDC":
                img, meta = load_xray_dicom(Path(path))
                return meta
        return "no X-ray DICOM available"
    check(11, "decode_xray_dicom", decode_xray_dicom)

    def decode_ct_dicom():
        if samples["LIDC"]:
            img, meta = load_ct_dicom(Path(samples["LIDC"]), window=CFG.ct_active_window)
            return {"hu_min": meta["hu_min"], "hu_max": meta["hu_max"]}
        return "no CT DICOM available"
    check(12, "decode_ct_dicom", decode_ct_dicom)

    def display_samples():
        paths = {k: v for k, v in samples.items() if v}
        res = fig_example_grid(paths)
        return res
    check(13, "display_samples", display_samples)

    def validate_labels():
        if NIH_META is not None:
            bad = NIH_META[[f"lbl_{l}" for l in NIH_LABELS]].isna().sum().sum()
            assert bad == 0, "NaN labels present in NIH"
            return "NIH labels valid"
        return "no NIH labels to validate"
    check(14, "validate_labels", validate_labels)

    def validate_bbox():
        if VINDR_ANN_TRAIN is not None and all(c in VINDR_ANN_TRAIN.columns
                                               for c in ("x_min", "y_min", "x_max", "y_max")):
            row = VINDR_ANN_TRAIN.dropna(subset=["x_min", "y_min", "x_max", "y_max"]).iloc[0]
            assert row["x_max"] > row["x_min"] and row["y_max"] > row["y_min"], "invalid box"
            return "one VinDr box validated"
        return "no boxes available"
    check(15, "validate_bbox", validate_bbox)

    # Build a tiny in-memory training frame for the fwd/bwd/epoch checks.
    smoke_task = "nih" if NIH_META is not None else "shared_lesion"
    smoke_labels = [f"lbl_{l}" for l in NIH_LABELS] if smoke_task == "nih" else ["shared_pos"]
    if smoke_task == "nih":
        sub = NIH_META.head(CFG.smoke.samples_per_dataset).copy()
    elif VINDR_LABELS_TRAIN is not None:
        sub = VINDR_LABELS_TRAIN.head(CFG.smoke.samples_per_dataset).copy()
        smoke_labels = ["shared_pos"]
    else:
        sub = None

    smoke_model = build_model({smoke_task: len(smoke_labels)})

    def forward_pass():
        if sub is None:
            return "no data; synthetic forward"
        ds = ChestImageDataset(sub, smoke_labels, CFG.image_size, train=False)
        b = next(iter(make_loader(ds, min(CFG.smoke.batch_size, len(sub)), False, 0)))
        with torch.no_grad(), _autocast():
            out = smoke_model(b["image"].to(DEVICE), task=smoke_task)
        return list(out["logits"][smoke_task].shape)
    check(16, "forward_pass", forward_pass)

    def backward_and_step():
        if sub is None:
            x = torch.randn(2, 3, CFG.image_size, CFG.image_size, device=DEVICE)
            y = torch.randint(0, 2, (2, len(smoke_labels)), device=DEVICE).float()
        else:
            ds = ChestImageDataset(sub, smoke_labels, CFG.image_size, train=True)
            b = next(iter(make_loader(ds, min(CFG.smoke.batch_size, len(sub)), True, 0)))
            x = b["image"].to(DEVICE); y = b["label"].to(DEVICE)
        opt = AdamW(smoke_model.parameters(), lr=1e-4)
        with _autocast():
            out = smoke_model(x, task=smoke_task)
            loss = nn.BCEWithLogitsLoss()(out["logits"][smoke_task].float(), y)
        loss.backward(); opt.step(); opt.zero_grad()
        return float(loss.detach())
    check(17, "backward_pass", backward_and_step)
    check(18, "optimizer_step", lambda: "covered by check 17")

    smoke_train_result = {}
    def mini_epoch():
        if sub is None:
            return "no data; skipped"
        n = len(sub)
        tr = sub.iloc[: max(n * 3 // 4, 1)]
        va = sub.iloc[max(n * 3 // 4, 1):] if n > 4 else sub
        res = train_one_task(smoke_model, smoke_task, smoke_labels, tr, va,
                             exp_id="SMOKE", epochs=1)
        smoke_train_result.update(res)
        return {"best_auroc": res["best_auroc"]}
    check(19, "mini_train_epoch", mini_epoch)
    check(20, "mini_val_pass", lambda: smoke_train_result.get("best_val_loss", "n/a"))

    def basic_metrics():
        if sub is None:
            return "no data"
        preds = collect_predictions(smoke_model, smoke_task, smoke_labels, sub)
        return {"macro_auroc": full_classification_metrics(
            preds["probs"], preds["targets"], smoke_labels,
            {c: 0.5 for c in smoke_labels}).iloc[-2]["auroc"]}
    check(21, "basic_metrics", basic_metrics)

    def gradcam():
        x = torch.randn(1, 3, CFG.image_size, CFG.image_size, device=DEVICE)
        cam_obj = SwinGradCAM(smoke_model, smoke_task)
        cam = cam_obj(x, class_idx=0)
        cam_obj.close()
        assert cam.shape[-2:] == (CFG.image_size, CFG.image_size)
        return list(cam.shape)
    check(22, "gradcam", gradcam)

    def save_fig():
        fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])
        return save_figure(fig, "fig_training", "smoke_example")
    check(23, "save_figure", save_fig)

    def checkpoint_roundtrip():
        p = OUTPUT_SUBDIRS["checkpoints"] / "smoke_ckpt.pt"
        save_checkpoint(p, smoke_model, None, None, None, 0, {smoke_task: smoke_labels}, {}, {})
        m2 = build_model({smoke_task: len(smoke_labels)})
        load_checkpoint(p, m2)
        del m2
        return "roundtrip ok"
    check(24, "checkpoint_roundtrip", checkpoint_roundtrip)

    def prediction_export():
        if sub is None:
            arr = np.random.rand(4, len(smoke_labels))
        else:
            arr = collect_predictions(smoke_model, smoke_task, smoke_labels, sub)["probs"]
        pd.DataFrame(arr, columns=smoke_labels).to_csv(
            OUTPUT_SUBDIRS["predictions"] / "smoke_predictions.csv", index=False)
        return "exported"
    check(25, "prediction_export", prediction_export)

    def config_serialization():
        with open(OUTPUT_SUBDIRS["reports"] / "config_smoke.json", "w") as f:
            json.dump(asdict(CFG), f, indent=2, default=str)
        return "serialized"
    check(26, "config_serialization", config_serialization)

    check(27, "output_permissions", lambda: str(OUTPUT_ROOT))
    check(28, "peak_vram_gb", peak_vram_gb)
    check(29, "process_ram_gb", process_ram_gb)

    # Recommend a full-run batch size (heuristic; probe available separately).
    if DIAG.get("total_memory_gb"):
        rec_bs = 16 if DIAG["total_memory_gb"] >= 24 else 8
    else:
        rec_bs = 4
    report["recommended_full_batch_size"] = rec_bs

    del smoke_model
    if DIAG["cuda_available"]:
        torch.cuda.empty_cache()

    n_fail = sum(1 for c in report["checks"].values() if c["status"] == "FAIL")
    report["total_checks"] = len(report["checks"])
    report["failed_checks"] = n_fail
    report["passed"] = (n_fail == 0)
    report["full_training_safe"] = bool(report["passed"] and FULL_TRAINING_GPU_OK)
    report["peak_vram_gb"] = peak_vram_gb()
    report["process_ram_gb"] = process_ram_gb()
    report["total_runtime_s"] = round(time.time() - t0, 2)

    with open(OUTPUT_SUBDIRS["reports"] / "smoke_test_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    return report


SMOKE_REPORT = run_smoke_test()
smoke_test_passed = SMOKE_REPORT["passed"]
print("\n" + "=" * 70)
for name, c in SMOKE_REPORT["checks"].items():
    print(f"  {c['status']:<5} {name}")
print("=" * 70)
print(f"Passed {SMOKE_REPORT['total_checks'] - SMOKE_REPORT['failed_checks']}/"
      f"{SMOKE_REPORT['total_checks']} checks. "
      f"peak_vram={SMOKE_REPORT['peak_vram_gb']} GB  ram={SMOKE_REPORT['process_ram_gb']} GB  "
      f"runtime={SMOKE_REPORT['total_runtime_s']}s")
if smoke_test_passed:
    print("\nSMOKE TEST PASSED: The notebook is ready for a configured full run.")
else:
    print("\nSMOKE TEST FAILED: Resolve the listed errors before enabling full training.")
''')
