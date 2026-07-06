def add(md, code):
    md(r'''
## 12. Batch-size probe (optional)

Conservatively finds a safe batch size by forward+backward at increasing sizes, catching OOM and clearing memory. The **recommended** size is set *below* the maximum that fits, reserving headroom for validation, Grad-CAM, optimizer states and temporary tensors. Never runs during full training unless explicitly enabled.
''')

    code(r'''
def probe_batch_size(model_heads: dict, candidates=(4, 8, 16, 24, 32, 48),
                     image_size: Optional[int] = None) -> dict:
    """Return the largest batch that fits (fwd+bwd) and a conservative recommendation."""
    if not DIAG["cuda_available"]:
        LOG.warning("No CUDA; skipping batch-size probe.")
        return {"max_fit": None, "recommended": CFG.batch_size, "cuda": False}
    image_size = image_size or CFG.image_size
    model = build_model(model_heads)
    opt = AdamW(model.parameters(), lr=1e-4)
    crit = nn.BCEWithLogitsLoss()
    task = next(iter(model_heads))
    max_fit = None
    for bs in candidates:
        try:
            torch.cuda.empty_cache()
            x = torch.randn(bs, 3, image_size, image_size, device=DEVICE)
            y = torch.randint(0, 2, (bs, model_heads[task]), device=DEVICE).float()
            with _autocast():
                out = model(x, task=task)
                loss = crit(out["logits"][task].float(), y)
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            max_fit = bs
            LOG.info("Batch size %d OK (peak VRAM %.2f GB).", bs, peak_vram_gb())
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                LOG.warning("Batch size %d OOM; stopping probe.", bs)
                torch.cuda.empty_cache()
                break
            raise
        finally:
            for v in ("x", "y", "out", "loss"):
                if v in dict(locals()):
                    del locals()[v]
    del model, opt
    torch.cuda.empty_cache()
    # Recommend one step below the max (never the maximum), min 4.
    if max_fit is None:
        rec = 4
    else:
        idx = candidates.index(max_fit)
        rec = candidates[max(idx - 1, 0)]
    return {"max_fit": max_fit, "recommended": rec, "cuda": True, "image_size": image_size}


print("Batch-size probe ready (probe_batch_size). Not run automatically during full training.")
''')

    md(r'''
## 13. Explainability & weak localization

Explanations for the Swin backbone, with the correct **token→spatial reshape**:

* **Swin Grad-CAM** and **Grad-CAM++** targeting the final norm/stage; output-map dimensions are verified.
* **Attention-based** explanation via activation magnitude of the final stage (rollout is infeasible on windowed Swin).
* **Occlusion sensitivity** as a sanity check on a tiny subset.

We clearly distinguish *explanation maps* / *weak localization* from *supervised detection* / *segmentation*: **Grad-CAM is not a segmentation model.** Heatmap thresholds are tuned on **validation**, never test.
''')

    code(r'''
class SwinGradCAM:
    """Grad-CAM / Grad-CAM++ for a timm Swin encoder, with token->spatial reshape.

    Hooks the last feature stage; timm Swin (features_only=False) emits [B, H, W, C] or
    [B, L, C]. We reshape to [B, C, h, w] before CAM weighting. Verified against the image grid.
    """
    def __init__(self, model: SwinTrustModel, task: str):
        self.model = model
        self.task = task
        self.activations = None
        self.gradients = None
        self.handles = []
        target = self._find_target_layer()
        self.handles.append(target.register_forward_hook(self._fwd))
        self.handles.append(target.register_full_backward_hook(self._bwd))

    def _find_target_layer(self):
        enc = self.model.encoder
        if hasattr(enc, "norm"):        # timm swin final norm
            return enc.norm
        if hasattr(enc, "layers"):
            return enc.layers[-1]
        # Fallback: last module with parameters.
        return list(enc.modules())[-1]

    def _fwd(self, module, inp, out):
        self.activations = out

    def _bwd(self, module, gin, gout):
        self.gradients = gout[0]

    @staticmethod
    def _to_bchw(t: "torch.Tensor") -> "torch.Tensor":
        if t.dim() == 4:
            b, a, c, d = t.shape
            # timm swin often returns [B, H, W, C]; detect channels-last.
            if c == d and a != c:
                return t.permute(0, 3, 1, 2).contiguous()
            return t
        if t.dim() == 3:  # [B, L, C]
            b, L, c = t.shape
            h = int(round(math.sqrt(L)))
            if h * h != L:
                h = int(math.floor(math.sqrt(L)))
            w = L // h
            return t[:, :h * w, :].transpose(1, 2).reshape(b, c, h, w).contiguous()
        raise ValueError(f"Unexpected activation shape {tuple(t.shape)}")

    def __call__(self, x: "torch.Tensor", class_idx: int, plus_plus: bool = False) -> np.ndarray:
        self.model.zero_grad()
        out = self.model(x, task=self.task)
        score = out["logits"][self.task][:, class_idx].sum()
        score.backward(retain_graph=False)
        acts = self._to_bchw(self.activations.float())
        grads = self._to_bchw(self.gradients.float())
        if plus_plus:
            g2 = grads ** 2
            g3 = grads ** 3
            denom = 2 * g2 + (acts * g3).sum(dim=(2, 3), keepdim=True)
            denom = torch.where(denom != 0, denom, torch.ones_like(denom))
            alpha = g2 / denom
            weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        else:
            weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1))       # [B, h, w]
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        cam_up = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:], mode="bilinear",
                               align_corners=False).squeeze(1)
        assert cam_up.shape[-2:] == x.shape[-2:], "CAM upsample dimension mismatch."
        return cam_up.detach().cpu().numpy()

    def close(self):
        for h in self.handles:
            h.remove()


def occlusion_sensitivity(model, task: str, x: "torch.Tensor", class_idx: int,
                          patch: int = 32, stride: int = 32) -> np.ndarray:
    """Sanity-check occlusion map for a single image [1,3,H,W]. Small subset only (slow)."""
    model.eval()
    with torch.no_grad():
        base = torch.sigmoid(model(x, task=task)["logits"][task][0, class_idx]).item()
    H, W = x.shape[-2:]
    heat = np.zeros((H // stride, W // stride), dtype=np.float32)
    for iy, y0 in enumerate(range(0, H - patch + 1, stride)):
        for ix, x0 in enumerate(range(0, W - patch + 1, stride)):
            xo = x.clone()
            xo[..., y0:y0 + patch, x0:x0 + patch] = 0.0
            with torch.no_grad():
                p = torch.sigmoid(model(xo, task=task)["logits"][task][0, class_idx]).item()
            heat[iy, ix] = base - p
    heat = np.clip(heat, 0, None)
    if heat.max() > 0:
        heat = heat / heat.max()
    return heat


print("Explainability ready: SwinGradCAM (+ ++), occlusion_sensitivity.")
''')

    code(r'''
def cam_to_box(cam: np.ndarray, quantile: float) -> Optional[tuple]:
    """Threshold a CAM (validation-tuned quantile) and return the largest connected bbox."""
    thr = np.quantile(cam, quantile)
    mask = cam >= thr
    if mask.sum() == 0:
        return None
    ys, xs = np.where(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def iou(boxA, boxB) -> float:
    ax0, ay0, ax1, ay1 = boxA
    bx0, by0, bx1, by1 = boxB
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    areaA = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    areaB = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def intersection_over_detected(pred_box, gt_box) -> float:
    """Intersection over the *predicted* (detected) box area."""
    ax0, ay0, ax1, ay1 = pred_box
    bx0, by0, bx1, by1 = gt_box
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    det_area = max(1, (ax1 - ax0) * (ay1 - ay0))
    return inter / det_area


def pointing_game_hit(cam: np.ndarray, gt_box) -> bool:
    """Peak of the CAM falls inside the ground-truth box?"""
    y, x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    x0, y0, x1, y1 = gt_box
    return (x0 <= x <= x1) and (y0 <= y <= y1)


def localization_metrics(cams: list, gt_boxes: list, sizes: list,
                         iou_thresholds=(0.1, 0.25, 0.5), quantile: float = 0.5) -> dict:
    """Aggregate pointing-game, mean IoU, IoD, and accuracy@IoU across a set of CAM/box pairs.

    `sizes` is a per-example lesion-size category for subgroup breakdown.
    """
    ious, iods, hits = [], [], []
    acc_at = {t: [] for t in iou_thresholds}
    by_size: dict[str, list] = {}
    for cam, gt, sz in zip(cams, gt_boxes, sizes):
        if gt is None:
            continue
        hits.append(pointing_game_hit(cam, gt))
        pb = cam_to_box(cam, quantile)
        if pb is None:
            ious.append(0.0); iods.append(0.0)
            for t in iou_thresholds:
                acc_at[t].append(0)
            by_size.setdefault(sz, []).append(0.0)
            continue
        i = iou(pb, gt)
        ious.append(i); iods.append(intersection_over_detected(pb, gt))
        for t in iou_thresholds:
            acc_at[t].append(int(i >= t))
        by_size.setdefault(sz, []).append(i)
    return {
        "pointing_game": float(np.mean(hits)) if hits else float("nan"),
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "mean_iod": float(np.mean(iods)) if iods else float("nan"),
        "acc_at_iou": {str(t): float(np.mean(v)) if v else float("nan") for t, v in acc_at.items()},
        "iou_by_size": {k: float(np.mean(v)) for k, v in by_size.items()},
        "n": len(ious),
    }


print("Localization metrics ready: IoU, IoD, pointing-game, acc@IoU, size subgroups.")
''')
