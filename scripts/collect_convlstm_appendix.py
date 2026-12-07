"""Rebuild the ConvLSTM table of paper Appendix B from results/pilot_*.json."""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"


def load(name, key):
    return json.load(open(R / f"{name}.json"))[key]


def fmt(vals):
    if len(vals) == 1:
        return f"{vals[0]:.4f} (1 seed)"
    return f"{st.mean(vals):.4f} +- {st.stdev(vals):.4f}"


def enc_compute(profiles, L=6):
    return 100 * st.mean(sum(p) / (L * len(p)) for p in profiles)


deep = [load("pilot_w_full_deep", "deep")["test_mse"]] + \
       [load(f"pilot_w_seed_deep_s{s}", "deep")["test_mse"] for s in (1, 2)]
shallow = [load("pilot_w_full_controls", "shallow")["test_mse"]]
pos = [load(f"pilot_w_pos_lam0_s{s}", "positional") for s in (0, 1, 2)]
print("Precipitation")
print("  full depth        ", fmt(deep))
print("  uniform depth 1   ", fmt(shallow))
print("  positional        ", fmt([p["test_mse"] for p in pos]),
      f"(encoder compute {enc_compute([p['depth_profile'] for p in pos]):.0f}%)")
for p in pos:
    print("    schedule", [round(d) for d in p["depth_profile"]])
for w in (12, 18):
    p = load(f"pilot_w_pos_w{w}_s0", "positional")
    print(f"  window {w} ({4 * w} h) schedule", [round(d) for d in p["depth_profile"]])

mm = [json.load(open(R / f"pilot_mm_s{s}.json")) for s in (0, 1, 2)]
print("Moving MNIST")
for label, key in [("full depth", "deep"), ("uniform depth 1", "shallow"), ("positional", "positional")]:
    print(f"  {label:18s}", fmt([m[key]["test_mse"] for m in mm]), [round(m[key]["test_mse"], 4) for m in mm])
