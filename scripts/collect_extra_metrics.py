"""Mean +- sample std (n-1) over seeds of the extra test metrics (MAE / SSIM / CSI).

Reads results/extra/*.json (bench scripts' --eval_ckpt) and results/precip_extra_metrics.json
(eval_precip_metrics.py). Prints one markdown table per dataset.
"""
import glob, json, os, re
import numpy as np

ROWS = {  # dataset -> [(row name, file stem without _s{seed}.json)]
    "Moving MNIST 20M": [("full depth", "bench_predrnn_deepcyc_h128_L4"),
                         ("router", "bench_predrnn_initreccyc_h128_L4"),
                         ("ramp (hand-set)", "bench_predrnn_rampcyc_h128_L4"),
                         ("uniform-3", "bench_predrnn_uni3cyc_h128_L3")],
    "Moving MNIST 5.1M": [("full depth (long)", "bench_predrnn_deep_long_L4"),
                          ("router", "bench_predrnn_routed_initrec_lam0_L4"),
                          ("ramp (hand-set)", "bench_predrnn_ramp_L4"),
                          ("uniform-3", "bench_predrnn_uni3_L3")],
    "TaxiBJ": [("full depth", "bench_taxibj_deep_L4"), ("router", "bench_taxibj_initramp_L4"),
               ("uniform-3", "bench_taxibj_uni3cyc_L3")],
    "NYC Taxi (pooled)": [("full depth", "bench_taxi_deep_pooled_L6"),
                          ("router", "bench_taxi_initshallow_pooled_L6"),
                          ("uniform-2", "bench_taxi_uni2_pooled_L2"),
                          ("uniform-3", "bench_taxi_uni3_pooled_L3")],
}
PRECIP = [("full depth", "deep_7015"), ("router (July)", "initrec_7015"),
          ("router (rerun)", "posrerun_7015"), ("uniform-2", "uni2_7015"),
          ("uniform-3", "uni3_7015"), ("input-conditioned", "inputcond_7015")]


def ms(vals, fmt):
    v = np.array(vals, dtype=float)
    if len(v) == 1:
        return f"{v[0]:{fmt}} (1 seed)"
    return f"{v.mean():{fmt}} ± {v.std(ddof=1):{fmt}}" + ("" if len(v) == 3 else f" ({len(v)} seeds)")


def table(name, rows, metrics):
    print(f"\n### {name}\n")
    print("| model | " + " | ".join(m[0] for m in metrics) + " |")
    print("|---" * (len(metrics) + 1) + "|")
    for row, recs in rows:
        if not recs:
            continue
        cells = [ms([get(r) for r in recs], fmt) for _, get, fmt in metrics]
        print(f"| {row} | " + " | ".join(cells) + " |")


def main():
    for ds, rows in ROWS.items():
        loaded = []
        for row, stem in rows:
            recs = [json.load(open(f)) for f in sorted(glob.glob(f"results/extra/{stem}_s[0-9].json"))]
            loaded.append((row, recs))
        metrics = [("MSE", lambda r: r["mse"], ".5f" if "MNIST" in ds or "NYC" in ds else ".6f"),
                   ("MAE", lambda r: r["mae"], ".4f" if "BJ" not in ds else ".5f")]
        if "Taxi" in ds:
            metrics.append(("MAE (raw units)", lambda r: r["mae_raw"], ".3f" if "NYC" in ds else ".2f"))
        metrics.append(("SSIM", lambda r: r["ssim"], ".3f" if "Taxi" not in ds else ".4f"))
        table(ds, loaded, metrics)

    P = {}   # eval_precip_metrics.py may be split across GPUs (precip_extra_{a,b,...}.json)
    for pf in sorted(glob.glob("results/precip_extra_*.json")):
        P.update(json.load(open(pf)))
    if P:
        rows = [(row, [v for k, v in P.items() if re.fullmatch(f"{lab}_s\\d", k)]) for row, lab in PRECIP]
        thr = P["_meta"]["thresholds_mm_h"]
        metrics = [("MSE", lambda r: r["mse"], ".4f"), ("MAE (mm/h)", lambda r: r["mae"], ".4f")]
        metrics += [(f"CSI@{t:g}", (lambda t: lambda r: r["csi"][str(t)])(t), ".3f") for t in thr]
        metrics.append(("SSIM", lambda r: r["ssim"], ".4f"))
        table("Precipitation", rows, metrics)


if __name__ == "__main__":
    main()
