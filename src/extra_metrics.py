"""Extra test metrics beyond MSE (MAE, SSIM, optional CSI) for trained checkpoints.

Used by the bench scripts' --eval_ckpt mode: rebuild the exact test split + model, load the
saved best checkpoint, evaluate once in fp32 -- no retraining.
"""
import json, os
import torch, torch.nn.functional as F


def gaussian_window(size=11, sigma=1.5, device="cpu"):
    g = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_per_image(x, y, win, data_range):
    """x, y: (N,1,H,W). Returns (N,) mean SSIM per image ('valid' convolution)."""
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_x, mu_y = F.conv2d(x, win), F.conv2d(y, win)
    sxx = F.conv2d(x * x, win) - mu_x ** 2
    syy = F.conv2d(y * y, win) - mu_y ** 2
    sxy = F.conv2d(x * y, win) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return s.flatten(1).mean(1)


@torch.no_grad()
def evaluate_extra(model, loader, dev, data_range, thresholds=(), to_raw=None):
    """MSE / MAE / SSIM (+ CSI at `thresholds`, pooled TP/FP/FN) on the model's output scale.

    SSIM treats every trailing (H, W) map (each frame x channel) as one image, values
    clipped to [0, data_range]. `to_raw` (optional) maps outputs back to raw units for an
    additional MAE (e.g. expm1 for log1p counts, x max for max-normalized flows).
    """
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    win = gaussian_window(device=dev)
    se = ae = ae_raw = n = 0.0
    hits = {t: [0, 0, 0] for t in thresholds}
    ssim_sum, ssim_n = 0.0, 0
    for X, y in loader:
        X, y = X.to(dev).float(), y.to(dev).float()
        p = model(X)
        assert p.shape == y.shape, (p.shape, y.shape)
        se += ((p - y) ** 2).sum().item(); ae += (p - y).abs().sum().item(); n += y.numel()
        if to_raw is not None:
            ae_raw += (to_raw(p) - to_raw(y)).abs().sum().item()
        for t in thresholds:
            pb, yb = p >= t, y >= t
            hits[t][0] += (pb & yb).sum().item()
            hits[t][1] += (pb & ~yb).sum().item()
            hits[t][2] += (~pb & yb).sum().item()
        H, W = y.shape[-2:]
        s = ssim_per_image(p.clamp(0, data_range).reshape(-1, 1, H, W),
                           y.clamp(0, data_range).reshape(-1, 1, H, W), win, data_range)
        ssim_sum += s.sum().item(); ssim_n += s.numel()
    res = {"mse": se / n, "mae": ae / n, "ssim": ssim_sum / ssim_n, "ssim_data_range": data_range}
    if to_raw is not None:
        res["mae_raw"] = ae_raw / n
    if thresholds:
        res["csi"] = {str(t): tp / max(1, tp + fp + fn) for t, (tp, fp, fn) in hits.items()}
    return res


def run_eval_ckpt(model, ckpt, loader, dev, out, logging, **kw):
    """Load `ckpt` into `model`, evaluate, and write `out` (JSON)."""
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    res = {"checkpoint": ckpt, **evaluate_extra(model, loader, dev, **kw)}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    logging.info(f"EVAL {ckpt}: " + " ".join(f"{k}={v}" for k, v in res.items() if k != "checkpoint"))
    return res
