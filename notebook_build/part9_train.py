def add(md, code):
    md(r'''
## 11. Training engine

AdamW + cosine schedule with warm-up, gradient clipping, mixed precision (BF16 preferred, FP16 fallback), gradient accumulation, optional EMA, early stopping, and full checkpointing (model/optimizer/scheduler/scaler/epoch/config/class-maps/thresholds/seed/versions). Interrupted runs can resume. Evaluation logits are moved to CPU in batches to keep VRAM bounded, and CUDA OOM is caught with practical recovery advice.
''')

    code(r'''
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm
import copy


def cosine_warmup_scheduler(optimizer, total_steps: int, warmup_frac: float):
    warmup = max(int(total_steps * warmup_frac), 1)
    def fn(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * prog))
    return LambdaLR(optimizer, fn)


class EMA:
    """Exponential moving average of model parameters (optional)."""
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def copy_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=False)


def save_checkpoint(path: Path, model, optimizer, scheduler, scaler, epoch: int,
                    task_heads: dict, thresholds: dict, metrics: dict) -> None:
    """Persist a fully-resumable checkpoint with metadata."""
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer else None,
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "config": asdict(CFG),
        "class_mappings": task_heads,
        "thresholds": thresholds,
        "seed": CFG.seed,
        "library_versions": ENV_INFO["dependency_versions"],
        "backbone": CFG.model.backbone,
        "metrics": metrics,
    }
    torch.save(ckpt, path)


def load_checkpoint(path: Path, model, optimizer=None, scheduler=None, scaler=None) -> dict:
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and ckpt.get("optimizer_state"):
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler and ckpt.get("scheduler_state"):
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if scaler is not None and ckpt.get("scaler_state"):
        scaler.load_state_dict(ckpt["scaler_state"])
    return ckpt


def oom_hint(exc: Exception) -> None:
    LOG.error("CUDA OOM: %s", exc)
    print("Recovery suggestions: reduce BATCH_SIZE, increase GRAD_ACCUM_STEPS, lower IMAGE_SIZE, "
          "enable gradient checkpointing, use a smaller backbone, or close other GPU processes.")
    if DIAG["cuda_available"]:
        torch.cuda.empty_cache()
''')

    code(r'''
@dataclass
class TrainState:
    best_auroc: float = -1.0
    best_auprc: float = -1.0
    best_val_loss: float = float("inf")
    epochs_no_improve: int = 0
    history: list = field(default_factory=list)


def _autocast():
    if USE_AMP:
        return torch.autocast(device_type="cuda", dtype=AMP_DTYPE)
    return torch.autocast(device_type="cpu", enabled=False)


def train_one_task(model, task: str, label_cols: list[str], train_df, val_df, exp_id: str,
                   epochs: Optional[int] = None, use_alignment: bool = False,
                   use_localization: bool = False, resume: bool = False) -> dict:
    """Train `model` on a single task head and return best metrics + checkpoint paths.

    Logs L_cls, L_align, L_loc, L_cal separately. Uses AMP, grad-accum, clipping, cosine warmup,
    early stopping, and saves best-AUROC/best-AUPRC/best-val-loss/last checkpoints.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score

    epochs = epochs or CFG.epochs
    ckpt_dir = OUTPUT_SUBDIRS["checkpoints"] / exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ChestImageDataset(train_df, label_cols, CFG.image_size, train=True)
    val_ds = ChestImageDataset(val_df, label_cols, CFG.image_size, train=False)

    # Modality-balanced sampler only helps the shared task; else plain shuffle.
    sampler = None
    if use_alignment and "shared_pos" in train_df.columns:
        sampler = ModalityBalancedBatchSampler(
            modality_ids=(train_df.get("modality", "xray").map({"xray": 0, "ct": 1}).fillna(0).values
                          if train_df.get("modality") is not None else np.zeros(len(train_df))),
            shared_pos=pd.to_numeric(train_df["shared_pos"], errors="coerce").fillna(0).values.astype(int),
            batch_size=CFG.batch_size, seed=CFG.seed)
        train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=CFG.num_workers,
                                  pin_memory=PIN_MEMORY)
    else:
        train_loader = make_loader(train_ds, CFG.batch_size, True, CFG.num_workers)
    val_loader = make_loader(val_ds, CFG.batch_size, False, CFG.num_workers)

    pos_w = compute_pos_weights(train_df, label_cols) if CFG.loss.use_focal else None
    criterion = FocalBCELoss(CFG.loss.focal_gamma, pos_w).to(DEVICE)

    grad_accum = CFG.full.grad_accum_steps if CFG.run_mode == "full" else 1
    param_groups = layerwise_lr_groups(model, CFG.optim.lr, CFG.model.layerwise_lr_decay,
                                        CFG.optim.weight_decay)
    optimizer = AdamW(param_groups, lr=CFG.optim.lr, weight_decay=CFG.optim.weight_decay)
    total_steps = max(len(train_loader) // grad_accum, 1) * epochs
    scheduler = cosine_warmup_scheduler(optimizer, total_steps, CFG.optim.warmup_frac)
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and AMP_DTYPE == torch.float16))
    ema = EMA(model, CFG.optim.ema_decay) if CFG.optim.use_ema else None

    start_epoch = 0
    if resume and (ckpt_dir / "last.pt").exists():
        ck = load_checkpoint(ckpt_dir / "last.pt", model, optimizer, scheduler, scaler)
        start_epoch = ck["epoch"] + 1
        LOG.info("Resumed %s from epoch %d", exp_id, start_epoch)

    state = TrainState()
    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = {"cls": 0.0, "align": 0.0, "loc": 0.0, "cal": 0.0}
        pbar = tqdm(train_loader, desc=f"{exp_id} ep{epoch+1}/{epochs}", leave=False)
        for step, batch in enumerate(pbar):
            try:
                x = batch["image"].to(DEVICE, non_blocking=True)
                y = batch["label"].to(DEVICE, non_blocking=True)
                mod = batch["modality"].to(DEVICE)
                with _autocast():
                    out = model(x, modality_ids=mod, task=task)
                    logits = out["logits"][task]
                    l_cls = criterion(logits, y)
                    l_align = torch.zeros((), device=DEVICE)
                    if use_alignment and "shared_pos" in train_df.columns:
                        shared = y[:, label_cols.index("shared_pos")] if "shared_pos" in label_cols else y[:, 0]
                        l_align = supervised_contrastive_loss(out["embedding"], shared,
                                                              CFG.loss.supcon_temperature)
                    l_loc = torch.zeros((), device=DEVICE)
                    l_cal = torch.zeros((), device=DEVICE)
                    if model.use_evidential and "evidence" in out:
                        l_cal = evidential_loss(out["evidence"][task], y)
                    loss = (l_cls + CFG.loss.lambda_align * l_align
                            + CFG.loss.lambda_loc * l_loc + CFG.loss.lambda_cal * l_cal) / grad_accum
                scaler.scale(loss).backward()
                if (step + 1) % grad_accum == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.optim.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    if ema:
                        ema.update(model)
                running["cls"] += float(l_cls.detach())
                running["align"] += float(l_align.detach())
                running["cal"] += float(l_cal.detach())
                pbar.set_postfix(cls=f"{running['cls']/(step+1):.3f}", align=f"{running['align']/(step+1):.3f}")
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    oom_hint(exc)
                    raise
                raise

        # ---- validation ----
        val_metrics = evaluate_task(model, task, label_cols, val_loader)
        val_metrics["epoch"] = epoch
        val_metrics["train_loss_cls"] = running["cls"] / max(len(train_loader), 1)
        val_metrics["train_loss_align"] = running["align"] / max(len(train_loader), 1)
        state.history.append(val_metrics)
        LOG.info("%s ep%d val_loss=%.4f macro_auroc=%.4f macro_auprc=%.4f",
                 exp_id, epoch + 1, val_metrics["val_loss"], val_metrics["macro_auroc"],
                 val_metrics["macro_auprc"])

        thresholds = val_metrics.get("thresholds", {})
        save_checkpoint(ckpt_dir / "last.pt", model, optimizer, scheduler, scaler, epoch,
                        {task: label_cols}, thresholds, val_metrics)
        improved = False
        if val_metrics["macro_auroc"] > state.best_auroc:
            state.best_auroc = val_metrics["macro_auroc"]
            save_checkpoint(ckpt_dir / "best_auroc.pt", model, optimizer, scheduler, scaler,
                            epoch, {task: label_cols}, thresholds, val_metrics); improved = True
        if val_metrics["macro_auprc"] > state.best_auprc:
            state.best_auprc = val_metrics["macro_auprc"]
            save_checkpoint(ckpt_dir / "best_auprc.pt", model, optimizer, scheduler, scaler,
                            epoch, {task: label_cols}, thresholds, val_metrics); improved = True
        if val_metrics["val_loss"] < state.best_val_loss:
            state.best_val_loss = val_metrics["val_loss"]
            save_checkpoint(ckpt_dir / "best_val_loss.pt", model, optimizer, scheduler, scaler,
                            epoch, {task: label_cols}, thresholds, val_metrics); improved = True
        state.epochs_no_improve = 0 if improved else state.epochs_no_improve + 1
        patience = CFG.full.early_stopping_patience if CFG.run_mode == "full" else 999
        if state.epochs_no_improve >= patience:
            LOG.info("Early stopping %s at epoch %d.", exp_id, epoch + 1)
            break

    hist_df = pd.DataFrame(state.history)
    hist_df.to_csv(OUTPUT_SUBDIRS["metrics"] / f"{exp_id}_history.csv", index=False)
    return {"exp_id": exp_id, "best_auroc": state.best_auroc, "best_auprc": state.best_auprc,
            "best_val_loss": state.best_val_loss, "history": state.history,
            "checkpoint_dir": str(ckpt_dir)}


print("Training engine ready (train_one_task).")
''')

    code(r'''
def evaluate_task(model, task: str, label_cols: list[str], loader) -> dict:
    """Run inference, move logits to CPU in batches, and compute headline metrics safely.

    Returns dict with val_loss, per-class/macro/micro AUROC & AUPRC, and validation-tuned
    thresholds. Undefined metrics (no positive samples) are reported as NaN with a warning,
    never silently replaced with 0.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    model.eval()
    all_logits, all_targets = [], []
    total_loss, n = 0.0, 0
    crit = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(DEVICE, non_blocking=True)
            y = batch["label"].to(DEVICE, non_blocking=True)
            mod = batch["modality"].to(DEVICE)
            with _autocast():
                out = model(x, modality_ids=mod, task=task)
                logits = out["logits"][task].float()
                total_loss += float(crit(logits, y)) * len(x)
            n += len(x)
            all_logits.append(logits.cpu())        # move off-GPU immediately
            all_targets.append(y.cpu())
    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()
    probs = 1 / (1 + np.exp(-logits))

    per_auroc, per_auprc, thresholds = {}, {}, {}
    for i, c in enumerate(label_cols):
        yt = targets[:, i]
        if yt.sum() == 0 or yt.sum() == len(yt):
            per_auroc[c] = float("nan")
            per_auprc[c] = float("nan")
            LOG.warning("Metric undefined for %s (no positive/negative samples in val); reported NaN.", c)
        else:
            per_auroc[c] = float(roc_auc_score(yt, probs[:, i]))
            per_auprc[c] = float(average_precision_score(yt, probs[:, i]))
        # Validation-tuned threshold (max F1); test set is never used here.
        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(0.05, 0.95, 19):
            f1 = f1_score(yt, (probs[:, i] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thresholds[c] = best_t

    valid_auroc = [v for v in per_auroc.values() if not math.isnan(v)]
    valid_auprc = [v for v in per_auprc.values() if not math.isnan(v)]
    macro_auroc = float(np.mean(valid_auroc)) if valid_auroc else float("nan")
    macro_auprc = float(np.mean(valid_auprc)) if valid_auprc else float("nan")
    # Micro (flatten) where at least one positive exists.
    try:
        micro_auroc = float(roc_auc_score(targets.ravel(), probs.ravel())) if targets.sum() else float("nan")
        micro_auprc = float(average_precision_score(targets.ravel(), probs.ravel())) if targets.sum() else float("nan")
    except ValueError:
        micro_auroc = micro_auprc = float("nan")

    return {"val_loss": total_loss / max(n, 1), "per_auroc": per_auroc, "per_auprc": per_auprc,
            "macro_auroc": macro_auroc, "macro_auprc": macro_auprc, "micro_auroc": micro_auroc,
            "micro_auprc": micro_auprc, "thresholds": thresholds}


def collect_predictions(model, task: str, label_cols: list[str], df) -> dict:
    """Return probs, targets, and per-row identifiers on CPU (for calibration/localization/error analysis)."""
    ds = ChestImageDataset(df, label_cols, CFG.image_size, train=False)
    loader = make_loader(ds, CFG.batch_size, False, CFG.num_workers)
    model.eval()
    probs, targets, idxs = [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(DEVICE, non_blocking=True)
            mod = batch["modality"].to(DEVICE)
            with _autocast():
                out = model(x, modality_ids=mod, task=task)
                p = torch.sigmoid(out["logits"][task].float()).cpu().numpy()
            probs.append(p)
            targets.append(batch["label"].numpy())
            idxs.append(batch["index"].numpy())
    return {"probs": np.concatenate(probs), "targets": np.concatenate(targets),
            "indices": np.concatenate(idxs), "label_cols": label_cols,
            "patient_ids": df["patient_id"].astype(str).values}


print("evaluate_task + collect_predictions ready.")
''')
