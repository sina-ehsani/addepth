"""Extra test metrics (MAE, CSI, SSIM) for trained precipitation checkpoints -- no retraining.

Rebuilds the exact bench_predrnn_precip.py test split (same crop / window / splits), loads
each checkpoint, and evaluates in fp32. Precipitation is in raw mm/h (no normalization), so
MAE and the CSI thresholds are in mm/h. SSIM is per output frame (8 half-hour frames per
sample), Gaussian window 11 / sigma 1.5, on values clipped to [0, --ssim_clip] mm/h with
data_range = --ssim_clip (raw intensities are heavy-tailed, so an unclipped data_range
would push every SSIM toward 1).

  python eval_precip_metrics.py --gpu 2 --labels deep_7015:6 initrec_7015:6 posrerun_7015:6 \
      uni2_7015:2 uni3_7015:3 --seeds 0 1 2
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F, h5py
from src.models.PredRNN import VarDepthPredRNN, PredRNNRouted
from src.dataset_processing import create_dataloaders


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
def evaluate(models, loader, dev, thresholds, ssim_clip):
    """One pass over the test set for ALL models (data loading dominates the cost)."""
    win = gaussian_window(device=dev)
    acc = {k: {"se": 0.0, "ae": 0.0, "n": 0, "ss": 0.0, "sn": 0,
               "hits": {t: [0, 0, 0] for t in thresholds}} for k in models}
    for m in models.values():
        m.eval()
    t0 = time.time()
    for b, (X, y) in enumerate(loader):
        if b % 100 == 0:
            print(f"  batch {b}/{len(loader)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        X, y = X.to(dev).float(), y.to(dev).float()
        H, W = y.shape[-2:]
        yc = y.clamp(0, ssim_clip).reshape(-1, 1, H, W)
        for k, m in models.items():
            a = acc[k]
            p = m(X)
            assert p.shape == y.shape, (p.shape, y.shape)
            a["se"] += ((p - y) ** 2).sum().item(); a["ae"] += (p - y).abs().sum().item()
            a["n"] += y.numel()
            for t in thresholds:
                pb, yb = p >= t, y >= t
                a["hits"][t][0] += (pb & yb).sum().item()       # TP, FP, FN (pooled)
                a["hits"][t][1] += (pb & ~yb).sum().item()
                a["hits"][t][2] += (~pb & yb).sum().item()
            s = ssim_per_image(p.clamp(0, ssim_clip).reshape(-1, 1, H, W), yc, win, ssim_clip)
            a["ss"] += s.sum().item(); a["sn"] += s.numel()
    return {k: {"mse": a["se"] / a["n"], "mae": a["ae"] / a["n"], "ssim": a["ss"] / a["sn"],
                "csi": {str(t): tp / max(1, tp + fp + fn) for t, (tp, fp, fn) in a["hits"].items()}}
            for k, a in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", nargs="+", required=True, help="label:layers, e.g. deep_7015:6")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--h5", default="../train_test_2015_2020.h5")
    p.add_argument("--key", default="Precipitation")
    p.add_argument("--crop", type=int, nargs=2, default=[128, 128])
    p.add_argument("--frame_number", type=int, default=8)
    p.add_argument("--window", type=int, default=6)
    p.add_argument("--align_window", type=int, default=None,
                   help="evaluate on the target-aligned split of this longest window (see create_dataloaders)")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--ksize", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 2.0, 5.0, 10.0])
    p.add_argument("--ssim_clip", type=float, default=10.0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default="results/precip_extra_metrics.json")
    a = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(f"cuda:{a.gpu}")

    with h5py.File(a.h5, "r") as f:
        d = f[a.key]; H, W = d.shape[-2:]; ch, cw = a.crop
        r0, c0 = (H - ch) // 2, (W - cw) // 2
        data = np.array(d[:, r0:r0 + ch, c0:c0 + cw], dtype=np.float32)
    _, _, te = create_dataloaders(data, frame_number=a.frame_number, window_size=a.window,
                                  batch_size=a.batch_size, train_split=0.70, val_split=0.15,
                                  stride=1, num_workers=8, pin_memory=True,
                                  align_window=a.align_window)
    ys = torch.cat([y.flatten() for _, y in te])
    q = {str(t): (ys >= t).float().mean().item() for t in a.thresholds}
    print(f"test samples {len(te.dataset)} | target mean {ys.mean():.4f} max {ys.max():.1f} "
          f"| frac >= thr {q}", flush=True)

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    res["_meta"] = {"thresholds_mm_h": a.thresholds, "ssim_clip_mm_h": a.ssim_clip,
                    "window": a.window, "align_window": a.align_window,
                    "test_samples": len(te.dataset), "target_frac_ge_thr": q}
    models, refs = {}, {}
    for spec in a.labels:
        label, L = spec.split(":"); L = int(L)
        for s in a.seeds:
            ckpt = f"checkpoints/precip_{label}_L{L}_s{s}.pt"
            if not os.path.exists(ckpt):
                print(f"skip {ckpt} (missing)", flush=True); continue
            sd = torch.load(ckpt, map_location=dev)
            if any(k.startswith("router.") for k in sd):
                ic = "router.pos_bias" in sd                 # input-conditioned ablation
                model = PredRNNRouted(a.frame_number, a.hidden, L, 1, window=a.window, min_depth=1,
                                      ksize=a.ksize, tensor_shape=tuple(a.crop), hard_routing=True,
                                      positional=not ic, collapse_out=True, pos_bias=ic)
            else:
                model = VarDepthPredRNN(a.frame_number, a.hidden, L, 1, ksize=a.ksize,
                                        tensor_shape=tuple(a.crop), collapse_out=True)
            model.load_state_dict(sd); model.to(dev)
            models[f"{label}_s{s}"] = model
            refs[f"{label}_s{s}"] = json.load(open(f"results/bench_precip_{label}_L{L}_s{s}.json"))["test_mse"]
    print(f"evaluating {len(models)} checkpoints in one pass", flush=True)
    for k, r in evaluate(models, te, dev, a.thresholds, a.ssim_clip).items():
        r["test_mse_reported"] = refs[k]; res[k] = r
        print(f"{k}: mse {r['mse']:.5f} (reported {refs[k]:.5f}) mae {r['mae']:.4f} "
              f"ssim {r['ssim']:.4f} csi {({t: round(v, 4) for t, v in r['csi'].items()})}", flush=True)
    json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
