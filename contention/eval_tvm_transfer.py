#!/usr/bin/env python3
"""Transfer evaluation: classify TVM runs against the PyTorch formal centroids.
Usage:
    conda run -n dnnmc3 python contention/eval_tvm_transfer.py \
        contention/output/tvm_fast_* contention/output/tvm_quiet_* \
        [--formal 'contention/output/formal/formal_*'] [--k 2.0]
"""

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from eval_separability import run_signature

HERE = Path(__file__).resolve().parent


def formal_model_label(dirname):
    """formal_vgg16_b1 -> vgg16 (also handles a bare vgg16_b1)."""
    name = dirname.replace("formal_", "")
    return name.rsplit("_b", 1)[0]


def tvm_run_info(d):
    """(model, recipe_label) for a TVM run dir; prefers config.json, falls
    back to the dir name (legacy: tvm_<model>_b<batch>_<suffix>)."""
    d = Path(d)
    cfg = {}
    cfg_p = d / "config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text())
    model, recipe = cfg.get("model"), cfg.get("tvm_recipe")
    if not model or not recipe:
        parts = d.name.split("_")
        if parts and parts[0] == "tvm":
            parts = parts[1:]
        for i, p in enumerate(parts):
            if p.startswith("b") and p[1:].isdigit():
                model = model or "_".join(parts[:i])
                recipe = recipe or ("_".join(parts[i + 1:]) or None)
                break
    return model or d.name, recipe or "nolabel"


def load_speed_stability(d):
    """(median timed-run duration ms, norm signature pearson) or Nones."""
    p = Path(d) / "analysis_summary.json"
    if not p.exists():
        return None, None
    s = json.loads(p.read_text())
    dur = s.get("run_durations_ms")
    med = float(np.median(dur)) if dur else None
    stab = (s.get("signature_stability") or {}).get("norm_pearson_mean")
    return med, stab


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+",
                    help="TVM run dirs (globs allowed)")
    ap.add_argument("--formal", default=str(HERE / "output" / "formal" / "formal_*"),
                    help="glob of PyTorch formal run dirs (the reference classes)")
    ap.add_argument("--length", type=int, default=64)
    ap.add_argument("--value-col", default="mean_norm_bw",
                    choices=["mean_norm_bw", "mean_bw"])
    ap.add_argument("--k", type=float, default=2.0,
                    help="unidentifiable threshold: distance > k x the "
                         "nearest class's mean within-class distance")
    ap.add_argument("--out-prefix", default=str(HERE / "output" / "tvm_transfer"))
    args = ap.parse_args()

    # --- PyTorch reference classes ---
    classes = {}  # model -> {run_idx: vector}
    formal_speed = {}
    for d in sorted(glob.glob(args.formal)):
        sigs = run_signature(Path(d) / "per_layer_bw.csv", args.value_col, args.length)
        if not sigs:
            print(f"!! formal dir {d}: no usable runs, skipped")
            continue
        model = formal_model_label(Path(d).name)
        classes[model] = sigs
        formal_speed[model], _ = load_speed_stability(d)
    if not classes:
        ap.error(f"no formal reference runs matched {args.formal}")
    centroids = {m: np.mean(list(s.values()), axis=0) for m, s in classes.items()}
    spread = {m: float(np.mean([np.linalg.norm(v - centroids[m]) for v in s.values()]))
              for m, s in classes.items()}

    # --- TVM runs ---
    rows = []
    for pat in args.run_dirs:
        for d in sorted(glob.glob(pat)):
            sigs = run_signature(Path(d) / "per_layer_bw.csv",
                                 args.value_col, args.length)
            model, recipe = tvm_run_info(d)
            if not sigs:
                print(f"!! {Path(d).name}: no usable runs, skipped")
                continue
            speed, stab = load_speed_stability(d)
            for run_idx, v in sorted(sigs.items()):
                dists = {m: float(np.linalg.norm(v - c)) for m, c in centroids.items()}
                nearest = min(dists, key=dists.get)
                if dists[nearest] > args.k * spread[nearest]:
                    label, pred = "unidentifiable", "-"
                elif nearest == model:
                    label, pred = "preserved", model
                else:
                    label, pred = f"confused->{nearest}", nearest
                rows.append(dict(dir=Path(d).name, recipe=recipe, model=model,
                                 run_idx=run_idx, label=label, pred=pred,
                                 speed_ms=speed, stability=stab,
                                 nearest_dist=dists[nearest],
                                 nearest_spread=spread[nearest]))
    if not rows:
        ap.error("no usable TVM runs matched the given patterns")
    df = pd.DataFrame(rows)

    # --- per-(recipe, model) group summary with gates ---
    groups = []
    for (recipe, model), g in df.groupby(["recipe", "model"]):
        n = len(g)
        frac_pres = (g.label == "preserved").mean()
        med = g.speed_ms.iloc[0] if g.speed_ms.notna().any() else None
        ref = formal_speed.get(model)
        ratio = round(med / ref, 2) if med and ref else None
        stability = g.stability.iloc[0] if g.stability.notna().any() else None
        confusions = g[g.label.str.startswith("confused")].label.value_counts()
        gates = {}
        if recipe == "fast":
            gates["speed_goal_1.5x"] = (ratio is not None and ratio <= 1.5)
        if recipe == "quiet":
            gates["speed_cap_5x"] = (ratio is not None and ratio <= 5)
            gates["majority_non_preserved"] = frac_pres < 0.5
        groups.append(dict(recipe=recipe, model=model, n_runs=n,
                           preserved=int((g.label == "preserved").sum()),
                           unidentifiable=int((g.label == "unidentifiable").sum()),
                           confusions={k: int(v) for k, v in confusions.items()},
                           speed_ratio_vs_pytorch=ratio,
                           signature_stability=stability,
                           gates=gates))
    gdf = pd.DataFrame(groups)

    df.to_csv(f"{args.out_prefix}_runs.csv", index=False)
    gdf.to_csv(f"{args.out_prefix}_summary.csv", index=False)
    with open(f"{args.out_prefix}_summary.json", "w") as f:
        json.dump({"args": vars(args), "reference_classes": sorted(classes),
                   "k": args.k, "groups": groups,
                   "runs": df.to_dict("records")}, f, indent=2,
                  # pandas/numpy scalars (float64, bool_) are not JSON-native
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    pd.set_option("display.width", 160)
    print(f"reference: {len(classes)} PyTorch classes "
          f"({args.value_col}, L={args.length}, k={args.k})")
    print("\nper-run labels (last runs shown per dir):")
    print(df.groupby(["recipe", "model", "dir"]).label.apply(
        lambda s: ", ".join(s)).to_string())
    print("\ngroup summary:")
    print(gdf.to_string(index=False))
    print(f"\nwrote {args.out_prefix}_runs.csv / _summary.csv / _summary.json")


if __name__ == "__main__":
    main()
