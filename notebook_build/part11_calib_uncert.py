def add(md, code):
    md(r'''
## 14. Calibration & hallucination-awareness

**In this project, "hallucination-aware" means detecting confident predictions that are unsupported or incorrect in discriminative medical-image classification** — i.e. flagging over-confident wrong outputs and enabling abstention. It is *not* free-text report factuality checking.

Modular methods:
* **Core** — uncalibrated sigmoid, per-class temperature scaling, MC-dropout, split-conformal (multi-label formulation documented below), selective prediction with abstention.
* **Extended** — evidential deep learning (single-pass), deep ensembles (reuse of independently-trained checkpoints; disabled in smoke).

Metrics: NLL, Brier, ECE, classwise-ECE, reliability diagrams, confidence histograms, coverage, prediction-set size, selective risk, risk–coverage curve, AURC, accuracy@coverage.
''')

    code(r'''
def temperature_scale_fit(logits: np.ndarray, targets: np.ndarray, per_class: bool = True,
                          max_iter: int = 200) -> np.ndarray:
    """Fit temperature(s) T on a calibration split by minimizing BCE NLL. Returns T per class (or scalar)."""
    L = torch.tensor(logits, dtype=torch.float32)
    Y = torch.tensor(targets, dtype=torch.float32)
    n_class = logits.shape[1]
    T = torch.ones(n_class if per_class else 1, requires_grad=True)
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=max_iter)
    bce = nn.BCEWithLogitsLoss()
    def closure():
        opt.zero_grad()
        loss = bce(L / T.clamp(min=1e-2), Y)
        loss.backward()
        return loss
    opt.step(closure)
    return T.detach().clamp(min=1e-2).numpy()


def apply_temperature(logits: np.ndarray, T: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(logits / T)))


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """ECE over flattened multi-label predictions (confidence = |p-0.5|*2 mapped to correctness)."""
    conf = probs.ravel()
    correct = (np.round(probs).ravel() == targets.ravel()).astype(float)
    # Reframe to standard reliability: bin by predicted prob, compare to empirical positive rate.
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    N = len(conf)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        acc = targets.ravel()[m].mean()
        avg_conf = conf[m].mean()
        ece += (m.sum() / N) * abs(acc - avg_conf)
    return float(ece)


def classwise_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> dict:
    out = {}
    for c in range(probs.shape[1]):
        out[c] = expected_calibration_error(probs[:, [c]], targets[:, [c]], n_bins)
    return out


def brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean((probs - targets) ** 2))


def negative_log_likelihood(probs: np.ndarray, targets: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(targets * np.log(p) + (1 - targets) * np.log(1 - p)))


def calibration_metrics(probs: np.ndarray, targets: np.ndarray) -> dict:
    return {"nll": negative_log_likelihood(probs, targets),
            "brier": brier_score(probs, targets),
            "ece": expected_calibration_error(probs, targets),
            "classwise_ece": {str(k): v for k, v in classwise_ece(probs, targets).items()}}


print("Calibration metrics ready.")
''')

    code(r'''
def mc_dropout_predict(model, task: str, label_cols: list[str], df, passes: int) -> dict:
    """MC-dropout: keep dropout active at inference; return mean probs + epistemic std."""
    ds = ChestImageDataset(df, label_cols, CFG.image_size, train=False)
    loader = make_loader(ds, CFG.batch_size, False, CFG.num_workers)
    model.eval()
    # Enable only dropout layers.
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    acc = None
    sq = None
    with torch.no_grad():
        for t in range(passes):
            batch_probs = []
            for batch in loader:
                x = batch["image"].to(DEVICE, non_blocking=True)
                mod = batch["modality"].to(DEVICE)
                with _autocast():
                    out = model(x, modality_ids=mod, task=task, mc_dropout=True)
                    p = torch.sigmoid(out["logits"][task].float()).cpu().numpy()
                batch_probs.append(p)
            P = np.concatenate(batch_probs)
            acc = P if acc is None else acc + P
            sq = P ** 2 if sq is None else sq + P ** 2
    mean = acc / passes
    var = np.clip(sq / passes - mean ** 2, 0, None)
    return {"mean_probs": mean, "epistemic_std": np.sqrt(var), "passes": passes}


def deep_ensemble_predict(models: list, task: str, label_cols: list[str], df) -> dict:
    """Average probabilities across independently-trained checkpoints (reuse encouraged)."""
    assert len(models) >= 1
    preds = [collect_predictions(m, task, label_cols, df)["probs"] for m in models]
    mean = np.mean(preds, axis=0)
    std = np.std(preds, axis=0)
    return {"mean_probs": mean, "ensemble_std": std, "members": len(models)}


def evidential_uncertainty(evidence: np.ndarray) -> np.ndarray:
    """Vacuity-style uncertainty from Beta evidence: u = 2 / (evidence + 2)."""
    return 2.0 / (evidence + 2.0)


print("Uncertainty predictors ready: MC-dropout, deep ensemble, evidential.")
''')

    code(r'''
def split_conformal_multilabel(cal_probs: np.ndarray, cal_targets: np.ndarray,
                               test_probs: np.ndarray, alpha: float = 0.1) -> dict:
    """Per-label split-conformal for multi-label classification.

    We treat each label independently (Mondrian/per-class conformal): for label k, the
    nonconformity of a positive is (1 - p_k). The threshold q_k is the (1-alpha) empirical
    quantile of nonconformity scores among *positive* calibration examples of label k, giving
    per-label prediction *inclusion* with marginal coverage >= 1-alpha for positives.
    Documented explicitly to avoid misapplying a multiclass-only method.
    """
    n_class = cal_probs.shape[1]
    qhat = np.full(n_class, np.nan)
    included = np.zeros_like(test_probs, dtype=int)
    coverage = {}
    for k in range(n_class):
        pos = cal_targets[:, k] == 1
        if pos.sum() < 5:
            LOG.warning("Conformal label %d has <5 positive calibration examples; skipping.", k)
            continue
        scores = 1 - cal_probs[pos, k]              # nonconformity
        n = pos.sum()
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        qk = float(np.quantile(scores, level, method="higher"))
        qhat[k] = qk
        included[:, k] = ((1 - test_probs[:, k]) <= qk).astype(int)
        coverage[k] = float(qk)
    set_sizes = included.sum(axis=1)
    return {"qhat": qhat.tolist(), "included": included, "avg_set_size": float(set_sizes.mean()),
            "alpha": alpha, "per_label_threshold": coverage}


def selective_prediction(probs: np.ndarray, targets: np.ndarray, uncertainty: np.ndarray,
                         coverages=(0.7, 0.8, 0.9)) -> dict:
    """Abstain on the most-uncertain fraction; report risk (error) at each target coverage,
    the full risk-coverage curve, and AURC."""
    conf = -uncertainty.mean(axis=1) if uncertainty.ndim > 1 else -uncertainty
    order = np.argsort(-conf)                      # most confident first
    err = (np.round(probs) != targets).mean(axis=1)  # per-sample error rate
    err_sorted = err[order]
    n = len(err)
    cov_grid = np.arange(1, n + 1) / n
    risk_grid = np.cumsum(err_sorted) / np.arange(1, n + 1)
    aurc = trapz_compat(risk_grid, cov_grid)
    at = {}
    for c in coverages:
        k = max(int(c * n), 1)
        at[str(c)] = float(err_sorted[:k].mean())
    return {"coverage_grid": cov_grid.tolist(), "risk_grid": risk_grid.tolist(),
            "aurc": aurc, "risk_at_coverage": at}


def coverage_report(included: np.ndarray, targets: np.ndarray) -> dict:
    """Empirical coverage of conformal sets for positive labels."""
    pos = targets == 1
    if pos.sum() == 0:
        return {"empirical_coverage": float("nan")}
    covered = (included[pos] == 1).mean()
    return {"empirical_coverage": float(covered), "n_positive": int(pos.sum())}


print("Conformal + selective prediction ready.")
''')
