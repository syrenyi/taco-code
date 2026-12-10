
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_trace_csv(path: Path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def resample_trace(trace, out_len):
    x = np.linspace(0.0, 1.0, num=trace.shape[0], endpoint=True)
    xp = np.linspace(0.0, 1.0, num=out_len, endpoint=True)
    out = np.stack([np.interp(xp, x, trace[:, i]) for i in range(trace.shape[1])], axis=1)
    return out


def zscore(trace):
    mu = trace.mean(axis=0, keepdims=True)
    sigma = trace.std(axis=0, keepdims=True)
    sigma[sigma < 1e-6] = 1.0
    return (trace - mu) / sigma


def flatten_feature(trace):
    return trace.reshape(-1)


def leave_one_out_1nn(features, labels):
    n = len(features)
    correct = 0
    preds = []
    for i in range(n):
        best_j = None
        best_d = None
        for j in range(n):
            if i == j:
                continue
            d = np.linalg.norm(features[i] - features[j])
            if best_d is None or d < best_d:
                best_d = d
                best_j = j
        pred = labels[best_j]
        preds.append(pred)
        correct += int(pred == labels[i])
    acc = correct / n
    aer = 1.0 - acc
    return acc, aer, preds


def load_dataset(root: Path, fixed_len: int):
    traces = []
    labels = []
    for label_dir in sorted(root.iterdir()):
        if not label_dir.is_dir():
            continue
        for csv_path in sorted(label_dir.glob("*.csv")):
            trace = load_trace_csv(csv_path)
            if trace.shape[1] < 3:
                raise RuntimeError(f"{csv_path} must contain at least time, read_bw, write_bw")
            trace = trace[:, 1:3]
            trace = zscore(resample_trace(trace, fixed_len))
            traces.append(flatten_feature(trace))
            labels.append(label_dir.name)
    return np.stack(traces), np.array(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", required=True)
    parser.add_argument("--fixed-len", type=int, default=256)
    parser.add_argument("--out", default="metric_result.json")
    args = parser.parse_args()

    root = Path(args.trace_root)
    features, labels = load_dataset(root, args.fixed_len)
    acc, aer, preds = leave_one_out_1nn(features, labels)

    conf = {}
    for gt, pred in zip(labels.tolist(), preds):
        conf.setdefault(gt, {})
        conf[gt][pred] = conf[gt].get(pred, 0) + 1

    out = {
        "num_samples": int(len(labels)),
        "accuracy": float(acc),
        "aer": float(aer),
        "confusion": conf,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
