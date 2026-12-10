#!/usr/bin/env python3
"""Cross-model separability: can the bandwidth signature tell DNN models apart?

Each run's signature = its conv-layer bandwidth profile, resampled to a fixed
length so models with different layer counts are comparable. Two evaluations:

  1. nearest-centroid leave-one-run-out classification (11 classes = models),
     with full confusion matrix
  2. hierarchical clustering (average linkage) of the per-model centroids

Usage:
    conda run -n dnnmc3 python eval_separability.py output/formal_* [--length 64]
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import average, cophenet, dendrogram, linkage
from scipy.spatial.distance import pdist, squareform


def run_signature(per_layer_csv, value_col, length):
    """Fixed-length conv-layer signature per run (dict run_idx -> vector)."""
    df = pd.read_csv(per_layer_csv)
    conv = df[df.module == "Conv2d"].copy()
    conv[value_col] = pd.to_numeric(conv[value_col], errors="coerce")
    sigs = {}
    for run_idx, g in conv.groupby("run_idx"):
        g = g.dropna(subset=[value_col]).sort_values("layer_idx")
        if len(g) < 2:
            continue
        x = np.linspace(0, 1, len(g))
        sigs[run_idx] = np.interp(np.linspace(0, 1, length), x, g[value_col].values)
    return sigs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--length", type=int, default=64,
                    help="fixed signature length after resampling")
    ap.add_argument("--value-col", default="mean_norm_bw",
                    choices=["mean_norm_bw", "mean_bw"])
    ap.add_argument("--shape-only", action="store_true",
                    help="z-score each signature (drop level, keep shape)")
    args = ap.parse_args()
    tag = "_shape_only" if args.shape_only else ""

    models, sigs = [], {}  # sigs[(model, run_idx)] = vector
    for pat in args.run_dirs:
        for d in sorted(glob.glob(pat)):
            name = Path(d).name
            rs = run_signature(Path(d) / "per_layer_bw.csv", args.value_col, args.length)
            if not rs:
                print(f"!! {name}: no usable runs, skipped")
                continue
            models.append(name)
            for run_idx, v in rs.items():
                sigs[(name, run_idx)] = v
    models = sorted(set(models))
    keys = sorted(sigs.keys())
    X = np.stack([sigs[k] for k in keys])
    y = np.array([k[0] for k in keys])
    if args.shape_only:
        X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)

    # --- 1. nearest-centroid leave-one-run-out ---
    correct, confusion = 0, {m: {} for m in models}
    conf_mat = pd.DataFrame(0, index=models, columns=models)
    for i, k in enumerate(keys):
        xi, mi = X[i], y[i]
        dists = []
        for m in models:
            same = [X[j] for j in range(len(keys)) if y[j] == m and j != i]
            if same:  # centroid of m, excluding run i itself when m == mi
                centroid = np.mean(same, axis=0)
                dists.append((np.linalg.norm(xi - centroid), m))
        pred = min(dists)[1]
        conf_mat.loc[mi, pred] += 1
        if pred == mi:
            correct += 1
        else:
            confusion[mi][pred] = confusion[mi].get(pred, 0) + 1
    acc = correct / len(keys)
    conf_mat.to_csv(f"separability_confusion{tag}.csv",
                    index_label="true\\pred")

    # --- 2. 1-NN leave-one-run-out (run-to-run, no centroids) ---
    D = squareform(pdist(X))
    np.fill_diagonal(D, np.inf)
    knn_correct = sum(1 for i in range(len(keys)) if y[D[i].argmin()] == y[i])

    # --- 3. hierarchical clustering of per-model centroids ---
    C = np.stack([X[y == m].mean(axis=0) for m in models])
    Z = linkage(C, method="average")
    coph = cophenet(Z, pdist(C))[0]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    dendrogram(Z, labels=[m.replace("formal_", "") for m in models],
               ax=ax, leaf_rotation=60)
    ax.set_title(f"model centroids, average linkage (cophenetic {coph:.3f})")
    ax.set_ylabel("euclidean distance")
    fig.tight_layout()
    fig.savefig(f"separability_dendrogram{tag}.png", dpi=130)
    plt.close(fig)

    conf_pairs = sorted(((v, k0, k) for k0 in confusion for k, v in confusion[k0].items()),
                        reverse=True)[:5]
    print(f"runs: {len(keys)} across {len(models)} models "
          f"({args.value_col}, L={args.length}, shape_only={args.shape_only})")
    print(f"nearest-centroid LOO accuracy : {correct}/{len(keys)} = {acc:.1%}")
    print(f"1-NN LOO accuracy             : {knn_correct}/{len(keys)} = {knn_correct/len(keys):.1%}")
    print(f"cophenetic correlation        : {coph:.3f}")
    if conf_pairs:
        print("top confusions (count, true -> predicted):")
        for v, t, p in conf_pairs:
            print(f"  {v}x {t} -> {p}")
    else:
        print("no confusions")
    with open(f"separability_summary{tag}.json", "w") as f:
        json.dump({
            "value_col": args.value_col, "length": args.length,
            "shape_only": args.shape_only,
            "n_runs": len(keys), "models": models,
            "centroid_loo_accuracy": round(acc, 4),
            "knn_loo_accuracy": round(knn_correct / len(keys), 4),
            "cophenetic_corr": round(float(coph), 3),
            "confusions": [{"count": v, "true": t, "pred": p} for v, t, p in conf_pairs],
        }, f, indent=2)
    print(f"wrote separability_summary{tag}.json + separability_dendrogram{tag}.png"
          f" + separability_confusion{tag}.csv")


if __name__ == "__main__":
    main()
