#!/usr/bin/env python3
"""Analyze a contention experiment directory produced by run_experiment.py:
align the probe's bandwidth trace with the victim's layer ground-truth timestamps
(both are epoch microseconds), plot the trace, and compute signal-quality metrics.

Outputs written into the run directory:
  trace_overview.png   full bandwidth trace with warmup/timed run regions shaded
  run0_layers.png      first timed run zoomed, layer boundaries marked by module type
  per_layer_bw.csv     per-layer sample counts / mean / median / std bandwidth; the
                       mean_norm_bw column divides each sample by its own idle
                       baseline (idle-before -> idle-after linear interp) first,
                       removing residual intra-experiment drift
  trace_resampled.csv  trace resampled onto a uniform time grid (attack-model input)
  analysis_summary.json  incl. signature_stability: mean pairwise Pearson corr of
                       the conv-layer mean-bw vector across timed runs (raw + norm)

Usage:
    conda run -n dnnmc3 python analyze_trace.py output/vgg16_b1_<ts> [--grid-ms 5]
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODULE_COLORS = {
    "Conv2d": "tab:red",
    "BatchNorm2d": "tab:orange",
    "ReLU": "tab:green",
    "MaxPool2d": "tab:blue",
    "AvgPool2d": "tab:cyan",
    "AdaptiveAvgPool2d": "tab:cyan",
    "Linear": "tab:purple",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("--grid-ms", type=float, default=5.0,
                    help="resampling grid for trace_resampled.csv")
    ap.add_argument("--margin-s", type=float, default=0.2,
                    help="guard margin around runs when classifying idle samples")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    tr = pd.read_csv(run_dir / "probe_trace.csv")
    ly = pd.read_csv(run_dir / "layers.csv")
    with open(run_dir / "config.json") as f:
        config = json.load(f)

    # Align both streams to a common origin (they share the epoch-us clock).
    t0 = min(tr.start_us.min(), ly.start_us.min())
    tr = tr.assign(t_s=(tr.start_us - t0) / 1e6,
                   mid_us=(tr.start_us + tr.end_us) / 2,
                   dur_ms=(tr.end_us - tr.start_us) / 1e3)
    ly = ly.assign(start_s=(ly.start_us - t0) / 1e6, end_s=(ly.end_us - t0) / 1e6)

    runs = ly[ly.module == "__run__"]
    warm = runs[runs.type == "warmup"]
    timed = runs[runs.type == "timed"]
    layers = ly[(ly.module != "__run__") & (ly.type == "timed")]

    # --- idle vs active classification ---
    busy_lo = warm.start_us.min() - args.margin_s * 1e6
    busy_hi = timed.end_us.max() + args.margin_s * 1e6
    idle_mask = (tr.start_us < busy_lo) | (tr.start_us > busy_hi)
    idle_bw = tr.bandwidth_gbps[idle_mask]
    active_mask = pd.Series(False, index=tr.index)
    for _, r in timed.iterrows():
        active_mask |= (tr.start_us >= r.start_us) & (tr.end_us <= r.end_us)
    active_bw = tr.bandwidth_gbps[active_mask]

    idle_mean = float(idle_bw.mean())
    active_mean = float(active_bw.mean())
    drop_pct = 100 * (1 - active_mean / idle_mean) if idle_mean else float("nan")

    # --- per-run normalization: divide each sample by its own baseline, i.e. the
    # idle level linearly interpolated between the pre/post idle windows (removes
    # residual slow drift within one experiment). ---
    idle_before = float(tr.bandwidth_gbps[tr.start_us < busy_lo].mean())
    idle_after = float(tr.bandwidth_gbps[tr.start_us > busy_hi].mean())
    frac = ((tr.mid_us - busy_lo) / (busy_hi - busy_lo)).clip(0, 1)
    baseline = idle_before + (idle_after - idle_before) * frac
    tr = tr.assign(bw_norm=tr.bandwidth_gbps / baseline)

    # --- per-layer stats (samples assigned by midpoint) ---
    rows = []
    for _, layer in layers.iterrows():
        sel = (tr.mid_us >= layer.start_us) & (tr.mid_us < layer.end_us)
        bw = tr.bandwidth_gbps[sel]
        rows.append({
            "run_idx": layer.run_idx,
            "layer_idx": layer.layer_idx,
            "module": layer.module,
            "name": layer["name"],
            "start_s": round(layer.start_s, 6),
            "end_s": round(layer.end_s, 6),
            "dur_ms": round((layer.end_us - layer.start_us) / 1e3, 3),
            "n_samples": int(sel.sum()),
            "mean_bw": round(float(bw.mean()), 3) if len(bw) else "",
            "median_bw": round(float(bw.median()), 3) if len(bw) else "",
            "std_bw": round(float(bw.std()), 3) if len(bw) else "",
            "mean_norm_bw": round(float(tr.bw_norm[sel].mean()), 4) if len(bw) else "",
        })
    per_layer = pd.DataFrame(rows)
    per_layer.to_csv(run_dir / "per_layer_bw.csv", index=False)

    # --- signature stability: pairwise Pearson corr of the conv-layer mean-bw
    # vector across timed runs (raw and drift-normalized). ---
    def run_corr(col):
        sig = per_layer[per_layer.module == "Conv2d"].pivot(
            index="run_idx", columns="layer_idx", values=col)
        sig = sig.apply(pd.to_numeric, errors="coerce")  # "" (0 samples) -> NaN
        sig = sig.dropna(axis=1, how="any")
        if len(sig) < 2 or sig.shape[1] < 2:
            return None, 0
        corr = sig.T.corr().values
        n = len(corr)
        vals = [corr[i, j] for i in range(n) for j in range(i + 1, n)]
        return round(sum(vals) / len(vals), 3), sig.shape[1]

    raw_corr, raw_layers = run_corr("mean_bw")
    norm_corr, norm_layers = run_corr("mean_norm_bw")

    conv = per_layer[(per_layer.module == "Conv2d") & (per_layer.n_samples > 0)]
    nonconv = per_layer[(per_layer.module != "Conv2d") & (per_layer.n_samples > 0)]

    # --- resample onto a uniform grid ---
    grid = np.arange(0, tr.t_s.max(), args.grid_ms / 1e3)
    resampled = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        sel = (tr.t_s >= g) & (tr.t_s < g + args.grid_ms / 1e3)
        if sel.any():
            resampled[i] = tr.bandwidth_gbps[sel].mean()
    pd.DataFrame({"time_s": grid.round(6), "bw_gbps": resampled.round(3)}).to_csv(
        run_dir / "trace_resampled.csv", index=False)

    # --- plot 1: overview ---
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(tr.t_s, tr.bandwidth_gbps, lw=0.6, color="steelblue")
    for _, r in warm.iterrows():
        ax.axvspan(r.start_s, r.end_s, color="orange", alpha=0.15)
    for _, r in timed.iterrows():
        ax.axvspan(r.start_s, r.end_s, color="tab:blue", alpha=0.15)
    ax.axhline(idle_mean, color="gray", ls="--", lw=0.8, label=f"idle mean {idle_mean:.1f} GB/s")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("probe bandwidth (GB/s)")
    ax.set_title(f"{config['model']} b{config['batch_size']} - probe trace "
                 f"(idle {idle_mean:.1f} vs active {active_mean:.1f} GB/s, drop {drop_pct:.0f}%)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(run_dir / "trace_overview.png", dpi=130)
    plt.close(fig)

    # --- plot 2: first timed run with layer boundaries ---
    r0 = timed.iloc[0]
    zoom = tr[(tr.start_us >= r0.start_us) & (tr.end_us <= r0.end_us)]
    lr0 = layers[layers.run_idx == r0.run_idx]
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(zoom.t_s, zoom.bandwidth_gbps, lw=0.9, color="steelblue", label="probe bandwidth")
    for _, layer in lr0.iterrows():
        color = MODULE_COLORS.get(layer.module, "gray")
        ax.axvline(layer.start_s, color=color, lw=0.7, alpha=0.7)
    step_t, step_v = [], []
    for _, layer in lr0.iterrows():
        sel = (tr.mid_us >= layer.start_us) & (tr.mid_us < layer.end_us)
        if sel.any():
            step_t += [layer.start_s, layer.end_s]
            step_v += [tr.bandwidth_gbps[sel].mean()] * 2
    ax.plot(step_t, step_v, color="crimson", lw=1.6, alpha=0.8, label="per-layer mean")
    handles = [plt.Line2D([], [], color=c, lw=1.2, label=m)
               for m, c in MODULE_COLORS.items() if m in set(lr0.module)]
    ax.legend(handles=handles + [ax.lines[-1]], loc="upper right", fontsize=8, ncol=4)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("probe bandwidth (GB/s)")
    ax.set_title(f"{config['model']} b{config['batch_size']} - first timed run, "
                 f"{len(lr0)} leaf layers")
    ax.set_xlim(r0.start_s, min(r0.end_s, r0.start_s + 30))
    fig.tight_layout()
    fig.savefig(run_dir / "run0_layers.png", dpi=130)
    plt.close(fig)

    # --- summary ---
    summary = {
        "model": config["model"],
        "batch_size": config["batch_size"],
        "probe_buffer_bytes": config.get("probe_buffer_bytes"),
        "clocks_locked": config.get("system", {}).get("clocks_locked"),
        "victim_threads": config.get("victim_threads"),
        "n_probe_samples": len(tr),
        "sample_period_ms": {
            "mean": round(float(tr.dur_ms.mean()), 3),
            "p50": round(float(tr.dur_ms.median()), 3),
            "loaded_p50": round(float(tr.dur_ms[active_mask].median()), 3) if active_mask.any() else None,
        },
        "idle_before_gbps": round(idle_before, 2),
        "idle_after_gbps": round(idle_after, 2),
        "idle_drift_pct": round(100 * (idle_after - idle_before) / idle_before, 2) if idle_before else None,
        "idle_mean_gbps": round(idle_mean, 2),
        "active_mean_gbps": round(active_mean, 2),
        "drop_pct": round(drop_pct, 1),
        "run_durations_ms": [round((r.end_us - r.start_us) / 1e3, 1) for _, r in timed.iterrows()],
        "conv_layers_with_samples": f"{len(conv)}/{len(per_layer[per_layer.module == 'Conv2d'])}",
        "conv_layers_ge5_samples": int((per_layer[per_layer.module == "Conv2d"].n_samples >= 5).sum()),
        "conv_min_samples": int(per_layer[per_layer.module == "Conv2d"].n_samples.min()),
        "signature_stability": {
            "raw_pearson_mean": raw_corr,
            "norm_pearson_mean": norm_corr,
            "n_layers_used_raw": raw_layers,
            "n_layers_used_norm": norm_layers,
        },
        "conv_mean_bw_gbps": round(float(conv.mean_bw.mean()), 2) if len(conv) else None,
        "conv_bw_std": round(float(conv.mean_bw.std()), 2) if len(conv) else None,
        "nonconv_mean_bw_gbps": round(float(nonconv.mean_bw.mean()), 2) if len(nonconv) else None,
    }
    with open(run_dir / "analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"plots + tables written to {run_dir}")


if __name__ == "__main__":
    main()
