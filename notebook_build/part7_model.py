def add(md, code):
    md(r'''
## 9. Model architecture

A modular multi-task network:

1. **Shared Swin encoder** (`timm`, features-only) — default Swin-Tiny.
2. **Lightweight modality adapters** (per-modality 1×1 input stems) to absorb HU-windowed CT vs. CXR intensity differences.
3. **Dataset-specific classification heads** (NIH multi-label, VinDr, LIDC).
4. **Shared pulmonary-lesion projection head** (normalized embedding for semantic alignment).
5. **Optional evidential head** (Dirichlet, opt-in) for single-pass uncertainty.

The encoder supports full fine-tuning, partial freezing, layer-wise LR decay, and gradient checkpointing. Parameter counts are reported for the whole model, trainable/frozen, and each head.
''')

    code(r'''
import torch.nn as nn
import torch.nn.functional as F
import timm


class ModalityAdapter(nn.Module):
    """Per-modality input stem: a small 3->3 conv that recolors modality-specific intensities
    before the shared patch embedding. Cheap, and disable-able."""
    def __init__(self, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv.weight)  # start as identity (+ residual)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        if not self.enabled:
            return x
        return x + self.conv(x)


class ClassifierHead(nn.Module):
    """LayerNorm + Dropout + Linear multi-label head."""
    def __init__(self, in_dim: int, n_out: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(in_dim, n_out)

    def forward(self, x):
        return self.fc(self.drop(self.norm(x)))


class EvidentialHead(nn.Module):
    """Dirichlet evidential head: outputs non-negative evidence -> alpha = evidence + 1."""
    def __init__(self, in_dim: int, n_out: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_out)

    def forward(self, x):
        return F.softplus(self.fc(x))  # evidence >= 0


class SwinTrustModel(nn.Module):
    """Shared Swin encoder + modality adapters + dataset heads + shared projection (+ optional EDL).

    Heads is a dict {task_name: n_classes}. Forward returns a dict with per-head logits,
    the pooled feature, and the L2-normalized shared projection embedding.
    """
    def __init__(self, backbone: str, heads: dict[str, int], proj_dim: int = 128,
                 pretrained: bool = True, drop_rate: float = 0.0, drop_path_rate: float = 0.1,
                 mc_dropout_rate: float = 0.2, use_adapters: bool = True,
                 use_evidential: bool = False, use_grad_checkpointing: bool = True):
        super().__init__()
        self.backbone_name = backbone
        self.encoder = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, global_pool="avg",
            drop_rate=drop_rate, drop_path_rate=drop_path_rate,
        )
        self.feat_dim = self.encoder.num_features
        if use_grad_checkpointing and hasattr(self.encoder, "set_grad_checkpointing"):
            try:
                self.encoder.set_grad_checkpointing(True)
            except Exception as exc:  # not all timm versions support it identically
                LOG.warning("grad checkpointing not enabled: %s", exc)
        self.adapters = nn.ModuleDict({
            "xray": ModalityAdapter(use_adapters),
            "ct": ModalityAdapter(use_adapters),
        })
        self.mc_dropout = nn.Dropout(mc_dropout_rate)
        self.heads = nn.ModuleDict({name: ClassifierHead(self.feat_dim, n) for name, n in heads.items()})
        self.head_dims = dict(heads)
        self.projection = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim), nn.ReLU(inplace=True),
            nn.Linear(self.feat_dim, proj_dim),
        )
        self.use_evidential = use_evidential
        if use_evidential:
            self.evidential = nn.ModuleDict({name: EvidentialHead(self.feat_dim, n)
                                             for name, n in heads.items()})

    def encode(self, x: "torch.Tensor", modality_ids: Optional["torch.Tensor"] = None) -> "torch.Tensor":
        """Apply per-modality adapter then the shared encoder -> pooled feature [B, feat_dim]."""
        if modality_ids is not None:
            # Split by modality to route through the right adapter, then recombine.
            out = torch.empty_like(x)
            xray_mask = (modality_ids == 0)
            ct_mask = (modality_ids == 1)
            if xray_mask.any():
                out[xray_mask] = self.adapters["xray"](x[xray_mask])
            if ct_mask.any():
                out[ct_mask] = self.adapters["ct"](x[ct_mask])
            x = out
        else:
            x = self.adapters["xray"](x)
        feat = self.encoder(x)
        return feat

    def forward(self, x, modality_ids=None, task: Optional[str] = None, mc_dropout: bool = False):
        feat = self.encode(x, modality_ids)
        f = self.mc_dropout(feat) if mc_dropout else feat
        logits = {name: head(f) for name, head in self.heads.items()} if task is None \
            else {task: self.heads[task](f)}
        emb = F.normalize(self.projection(feat), dim=-1)
        out = {"logits": logits, "feature": feat, "embedding": emb}
        if self.use_evidential:
            out["evidence"] = {name: self.evidential[name](f)
                               for name in (self.head_dims if task is None else [task])}
        return out
''')

    code(r'''
def count_parameters(model: nn.Module) -> dict:
    """Return total/trainable/frozen counts plus per-named-submodule breakdown."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    per_head = {}
    if hasattr(model, "heads"):
        for name, head in model.heads.items():
            per_head[f"head:{name}"] = sum(p.numel() for p in head.parameters())
    if hasattr(model, "projection"):
        per_head["projection"] = sum(p.numel() for p in model.projection.parameters())
    if hasattr(model, "encoder"):
        per_head["encoder"] = sum(p.numel() for p in model.encoder.parameters())
    return {"total": int(total), "trainable": int(trainable), "frozen": int(frozen),
            "breakdown": {k: int(v) for k, v in per_head.items()}}


def freeze_encoder(model: SwinTrustModel, freeze: bool) -> None:
    for p in model.encoder.parameters():
        p.requires_grad = not freeze


def layerwise_lr_groups(model: SwinTrustModel, base_lr: float, decay: float, weight_decay: float):
    """Build AdamW param groups with layer-wise LR decay (encoder deeper->smaller LR)."""
    groups = []
    # Heads/projection/adapters/evidential at full LR.
    head_params = []
    for mod_name in ("heads", "projection", "adapters"):
        mod = getattr(model, mod_name, None)
        if mod is not None:
            head_params += list(mod.parameters())
    if getattr(model, "use_evidential", False):
        head_params += list(model.evidential.parameters())
    groups.append({"params": [p for p in head_params if p.requires_grad], "lr": base_lr,
                   "weight_decay": weight_decay})
    # Encoder: try to stagger by top-level children.
    enc_children = list(model.encoder.named_children())
    n = max(len(enc_children), 1)
    for i, (_name, child) in enumerate(enc_children):
        scale = decay ** (n - 1 - i)
        params = [p for p in child.parameters() if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": base_lr * scale, "weight_decay": weight_decay})
    return groups


def build_model(heads: dict[str, int], use_adapters: bool = True, use_evidential: Optional[bool] = None,
                backbone: Optional[str] = None) -> SwinTrustModel:
    """Factory that respects CFG and moves the model to DEVICE, with OOM-aware messaging."""
    m = SwinTrustModel(
        backbone=backbone or CFG.model.backbone, heads=heads, proj_dim=CFG.model.proj_dim,
        pretrained=CFG.model.pretrained, drop_rate=CFG.model.drop_rate,
        drop_path_rate=CFG.model.drop_path_rate, mc_dropout_rate=CFG.model.mc_dropout_rate,
        use_adapters=use_adapters,
        use_evidential=CFG.loss.use_evidential if use_evidential is None else use_evidential,
        use_grad_checkpointing=CFG.model.use_gradient_checkpointing,
    )
    if CFG.model.freeze_encoder:
        freeze_encoder(m, True)
    try:
        m = m.to(DEVICE)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            raise RuntimeError("CUDA OOM moving model to GPU. Try a smaller backbone or image size.") from exc
        raise
    return m


# Build a smoke model over the tasks we actually have data for.
AVAILABLE_TASKS: dict[str, int] = {}
if NIH_META is not None:
    AVAILABLE_TASKS["nih"] = len(NIH_LABELS)
if VINDR_LABELS_TRAIN is not None:
    AVAILABLE_TASKS["vindr_shared"] = 1
AVAILABLE_TASKS["shared_lesion"] = 1     # always present for the harmonized task
if not AVAILABLE_TASKS:
    AVAILABLE_TASKS = {"shared_lesion": 1}

_demo_model = build_model(AVAILABLE_TASKS)
PARAM_COUNTS = count_parameters(_demo_model)
print(json.dumps(PARAM_COUNTS, indent=2))
with open(OUTPUT_SUBDIRS["reports"] / "model_param_counts.json", "w", encoding="utf-8") as f:
    json.dump({"backbone": CFG.model.backbone, "tasks": AVAILABLE_TASKS, **PARAM_COUNTS}, f, indent=2)
del _demo_model
if DIAG["cuda_available"]:
    torch.cuda.empty_cache()
''')

    md(r'''
### 9.1 Baselines & experiment matrix

The experiment configurations (A–G stages, baselines 1–7) are declared as dataclasses so runs are reproducible and self-documenting. Smoke mode enables only the cheapest experiments.
''')

    code(r'''
@dataclass
class ExperimentConfig:
    exp_id: str
    backbone: str
    datasets: tuple
    alignment: bool
    localization: bool
    calibration: str          # "none" | "temperature" | "conformal" | "edl" | "ensemble"
    uncertainty: str          # "none" | "mc_dropout" | "ensemble" | "edl"
    compute: str              # "low" | "medium" | "high"
    enabled_smoke: bool
    enabled_full: bool


EXPERIMENTS = [
    ExperimentConfig("B1_nih_swin_baseline", "swin_tiny_patch4_window7_224", ("NIH",),
                     False, False, "none", "none", "low", True, True),
    ExperimentConfig("B2_vindr_swin_baseline", "swin_tiny_patch4_window7_224", ("VinDr",),
                     False, False, "none", "none", "low", False, True),
    ExperimentConfig("B3_lidc_ct_swin_baseline", "swin_tiny_patch4_window7_224", ("LIDC",),
                     False, False, "none", "none", "low", False, True),
    ExperimentConfig("B4_densenet_baseline", "densenet121", ("NIH",),
                     False, False, "none", "none", "low", False, True),
    ExperimentConfig("C1_shared_no_align", "swin_tiny_patch4_window7_224", ("NIH", "VinDr", "LIDC"),
                     False, False, "none", "none", "medium", False, True),
    ExperimentConfig("D1_semantic_align", "swin_tiny_patch4_window7_224", ("NIH", "VinDr", "LIDC"),
                     True, False, "none", "none", "medium", False, True),
    ExperimentConfig("E1_loc_regularized", "swin_tiny_patch4_window7_224", ("NIH", "VinDr"),
                     True, True, "none", "none", "medium", False, True),
    ExperimentConfig("F1_calibrated", "swin_tiny_patch4_window7_224", ("NIH", "VinDr", "LIDC"),
                     True, True, "temperature", "mc_dropout", "medium", False, True),
    ExperimentConfig("G1_full_swintrust", "swin_small_patch4_window7_224", ("NIH", "VinDr", "LIDC"),
                     True, True, "conformal", "ensemble", "high", False, True),
]

EXPERIMENT_MATRIX = pd.DataFrame([asdict(e) for e in EXPERIMENTS])
EXPERIMENT_MATRIX.to_csv(OUTPUT_SUBDIRS["tables"] / "experiment_matrix.csv", index=False)
print(EXPERIMENT_MATRIX.to_string(index=False))
''')
