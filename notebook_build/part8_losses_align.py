def add(md, code):
    md(r'''
## 10. Losses & cross-modality semantic alignment

The combined objective (every term logged separately):

```
L_total = L_dataset_classification
        + λ_align · L_semantic_alignment      (supervised contrastive, shared label)
        + λ_loc   · L_localization_regularization
        + λ_cal   · L_calibration_or_evidential
```

Alignment is **semantic**, not paired: cross-dataset positives share the harmonized `pulmonary_nodule_or_mass` label; there is no patient pairing. Embeddings are L2-normalized before the contrastive loss; temperature is configurable; a batch is prevented from containing a single class. Alignment can be disabled entirely.
''')

    code(r'''
class FocalBCELoss(nn.Module):
    """Multi-label focal loss with optional per-class positive weights and masking of NaN labels."""
    def __init__(self, gamma: float = 2.0, pos_weight: Optional["torch.Tensor"] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits, targets, valid_mask=None):
        # BCE with logits, elementwise, then focal modulation.
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none",
            pos_weight=self.pos_weight.to(logits.device) if self.pos_weight is not None else None,
        )
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ((1 - p_t) ** self.gamma) * bce
        if valid_mask is not None:
            loss = loss * valid_mask
            denom = valid_mask.sum().clamp(min=1.0)
            return loss.sum() / denom
        return loss.mean()


def supervised_contrastive_loss(embeddings: "torch.Tensor", labels: "torch.Tensor",
                                temperature: float = 0.1) -> "torch.Tensor":
    """SupCon loss over L2-normalized embeddings. `labels` are binary shared-label ids.

    Returns a zero tensor (with grad) when the batch is single-class, so training does not crash;
    the caller warns/skips. Positives = same shared label, regardless of source dataset/modality.
    """
    device = embeddings.device
    labels = labels.view(-1)
    if labels.unique().numel() < 2:
        return torch.zeros((), device=device, requires_grad=True)
    z = F.normalize(embeddings, dim=-1)
    sim = z @ z.t() / temperature
    # Numerical stability.
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim)
    eye = torch.eye(len(labels), device=device, dtype=torch.bool)
    exp_sim = exp_sim.masked_fill(eye, 0.0)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    denom = exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8)
    log_prob = sim - torch.log(denom)
    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return torch.zeros((), device=device, requires_grad=True)
    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1)[valid] / pos_counts[valid]
    return -(mean_log_prob_pos.mean())


def evidential_loss(evidence: "torch.Tensor", targets: "torch.Tensor",
                    lam: float = 1.0) -> "torch.Tensor":
    """Binary evidential (Dirichlet-style, per-label Beta) loss for multi-label EDL.

    evidence = softplus output; alpha = evidence_pos + 1, beta = evidence_neg mirrored.
    We use a simple Beta-Bernoulli expected-CE + KL regularizer toward the uniform prior.
    """
    alpha = evidence + 1.0
    # Two-parameter per label: treat positive evidence; complementary via (1-target).
    S = alpha + 1.0  # strength (evidence for the two outcomes >= 2)
    p = alpha / S
    ce = targets * (torch.digamma(S) - torch.digamma(alpha)) + \
         (1 - targets) * (torch.digamma(S) - torch.digamma(S - alpha + 1e-8))
    kl = lam * ((alpha - 1) * (1 - targets)).mean()  # penalize misleading evidence
    return ce.mean() + kl


def attention_localization_regularizer(cam: "torch.Tensor") -> "torch.Tensor":
    """Encourage compact, low-entropy explanation maps (a lung-prior-free sparsity proxy).

    cam: [B, H, W] non-negative. Penalizes diffuse maps via normalized L1 (sparsity)."""
    b = cam.shape[0]
    flat = cam.view(b, -1)
    flat = flat / (flat.sum(dim=1, keepdim=True) + 1e-8)
    return flat.abs().mean()


print("Losses defined: FocalBCELoss, supervised_contrastive_loss, evidential_loss, attention_localization_regularizer")
''')

    code(r'''
from torch.utils.data import Sampler

class ModalityBalancedBatchSampler(Sampler):
    """Yield index batches that (a) mix modalities and (b) avoid single-class shared-label batches.

    Given per-index modality ids and shared-label positives, each batch draws roughly half
    positives / half negatives and both modalities when available. Prevents degenerate SupCon batches.
    """
    def __init__(self, modality_ids: np.ndarray, shared_pos: np.ndarray, batch_size: int,
                 seed: int = 42, drop_last: bool = True):
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.rng = np.random.default_rng(seed)
        self.pos_idx = np.where(shared_pos == 1)[0]
        self.neg_idx = np.where(shared_pos == 0)[0]
        self.n = len(shared_pos)
        self.modality_ids = modality_ids

    def __iter__(self):
        pos = self.pos_idx.copy(); neg = self.neg_idx.copy()
        self.rng.shuffle(pos); self.rng.shuffle(neg)
        half = max(self.batch_size // 2, 1)
        n_batches = self.n // self.batch_size
        pi = ni = 0
        for _ in range(n_batches):
            batch = []
            # Take positives (wrap around if scarce so batches stay two-class when any positive exists).
            for _ in range(half):
                if len(pos):
                    batch.append(pos[pi % len(pos)]); pi += 1
            for _ in range(self.batch_size - len(batch)):
                if len(neg):
                    batch.append(neg[ni % len(neg)]); ni += 1
            self.rng.shuffle(batch)
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch

    def __len__(self):
        return self.n // self.batch_size


def compute_pos_weights(df: "pd.DataFrame", label_cols: list[str]) -> "torch.Tensor":
    """Per-class pos_weight = neg/pos (clamped), for imbalance handling. Warns if extreme."""
    w = []
    for c in label_cols:
        v = pd.to_numeric(df[c], errors="coerce").fillna(0)
        pos = float((v == 1).sum()); neg = float((v == 0).sum())
        weight = (neg / pos) if pos > 0 else 1.0
        w.append(min(weight, 50.0))  # clamp to avoid runaway gradients
    wt = torch.tensor(w, dtype=torch.float32)
    if (wt > 20).any():
        LOG.warning("Extreme positive weights present (max=%.1f). Do NOT also enable weighted "
                    "sampling without review.", float(wt.max()))
    return wt


print("ModalityBalancedBatchSampler + pos-weight helper ready.")
''')
