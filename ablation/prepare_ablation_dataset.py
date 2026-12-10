#!/usr/bin/env python3
"""消融数据集构建：把 7 配置 × 50 轮的原始探针流转成 SCA 测试集。

对齐与转换逻辑镜像 contention 正式管线（两者输出同构，可直接喂给同一套
eval/CTC 工具）：
  - 对齐：探针样本窗口中点二分落入 runner 记录的每轮 [start,end] 时间窗
    （同 contention/collect_pytorch_trace.py::merge_raw_dir；warmup 轮不在
    windows_us 中，其样本天然排除）
  - 转换：run 内按时间排序 -> bandwidth_gbps -> float32 -> reshape(1, T)
    （同 contention/prepare_sca_data.py::convert_group_to_array）
  - 切分：全部轨迹只用于测试 -> 全部写入 test/（无 train/val）

输入：data/probe/{cfg}_{model}/probe_trace.csv （start_us,end_us,bandwidth_gbps）
      data/timing/{cfg}_{model}.json  （windows_us，collect_ablation_dataset.sh 产出）
标签：contention/output/labels/{Network}_layer.txt（ResNet34 已存在，39 tokens）
产出：data/ablation_dataset/{cfg}/test/{npy,txt}/{model}_run_{i}.{npy,txt}
"""

import argparse
import bisect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402

HERE = configs.HERE
DEFAULT_CONFIGS = ["tvmfull", "tvmnofusion", "tvmnotiling", "tvmnocache",
                   "tvmnoinline", "tvmnopvu", "tvmnokernelsel"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="resnet34")
    ap.add_argument("--configs", default=",".join(DEFAULT_CONFIGS),
                    help="comma-separated config labels (default: 7 TVM ablation configs)")
    ap.add_argument("--runs", type=int, default=50,
                    help="expected timed runs per config (default: %(default)s)")
    ap.add_argument("--probe-root", type=Path, default=HERE / "data" / "probe")
    ap.add_argument("--timing-root", type=Path, default=HERE / "data" / "timing")
    ap.add_argument("--dataset-dir", type=Path,
                    default=HERE / "data" / "ablation_dataset")
    ap.add_argument("--label-file", type=Path,
                    default=HERE.parent / "contention" / "output" / "labels"
                    / "ResNet34_layer.txt")
    ap.add_argument("--overwrite", action="store_true",
                    help="recreate npy/txt even if they already exist")
    return ap.parse_args()


def assign_samples_to_runs(df: pd.DataFrame, windows_us):
    """把探针样本按窗口中点二分归入各 run（镜像 merge_raw_dir）。

    返回 {run_idx: (timestamps, bandwidths)}，样本按时间升序。
    """
    starts = [w[0] for w in windows_us]
    ends = [w[1] for w in windows_us]
    per_run = {i: ([], []) for i in range(len(windows_us))}

    mids = ((df["start_us"] + df["end_us"]) // 2).to_numpy()
    ts = df["start_us"].to_numpy()
    bw = df["bandwidth_gbps"].to_numpy()
    for mid, t, b in zip(mids, ts, bw):
        i = bisect.bisect_right(starts, mid) - 1
        if i >= 0 and mid <= ends[i]:
            per_run[i][0].append(t)
            per_run[i][1].append(b)
    return per_run


def build_config(cfg: str, model: str, label_text: str, args) -> dict:
    probe_csv = args.probe_root / f"{cfg}_{model}" / "probe_trace.csv"
    timing_json = args.timing_root / f"{cfg}_{model}.json"
    if not probe_csv.exists():
        sys.exit(f"missing {probe_csv}; run collect_ablation_dataset.sh first")
    if not timing_json.exists():
        sys.exit(f"missing {timing_json}; run collect_ablation_dataset.sh first")

    timing = json.loads(timing_json.read_text())
    windows = timing.get("windows_us", [])
    if len(windows) != args.runs:
        sys.exit(f"{timing_json}: expected {args.runs} windows, got {len(windows)}")

    df = pd.read_csv(probe_csv)
    required = {"start_us", "end_us", "bandwidth_gbps"}
    if not required.issubset(df.columns):
        sys.exit(f"{probe_csv}: missing columns {required - set(df.columns)}")

    per_run = assign_samples_to_runs(df, windows)

    npy_dir = args.dataset_dir / cfg / "test" / "npy"
    txt_dir = args.dataset_dir / cfg / "test" / "txt"
    npy_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    lengths = []
    for i in range(args.runs):
        stamps, values = per_run[i]
        if not stamps:
            sys.exit(f"{cfg} run {i}: no probe samples fell inside the window")
        order = np.argsort(stamps, kind="stable")
        arr = np.asarray(values, dtype=np.float32)[order].reshape(1, -1)

        npy_path = npy_dir / f"{model}_run_{i}.npy"
        txt_path = txt_dir / f"{model}_run_{i}.txt"
        if npy_path.exists() and not args.overwrite:
            print(f"  skip {npy_path.relative_to(args.dataset_dir)} (exists)")
        else:
            np.save(npy_path, arr)
        if not txt_path.exists() or args.overwrite:
            txt_path.write_text(label_text.strip() + "\n", encoding="utf-8")
        lengths.append(arr.shape[1])

    return {
        "config": cfg,
        "runs": len(lengths),
        "t_min": min(lengths),
        "t_mean": sum(lengths) / len(lengths),
        "t_max": max(lengths),
        "mean_ms": timing.get("mean_ms"),
    }


def main():
    args = parse_args()
    cfgs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in cfgs if c not in configs.CONFIG_LABELS]
    if unknown:
        sys.exit(f"unknown configs {unknown}; valid: {configs.CONFIG_LABELS}")
    if not args.label_file.exists():
        sys.exit(f"label file missing: {args.label_file}")

    label_text = args.label_file.read_text(encoding="utf-8").strip()
    n_tokens = len(label_text.split())
    print(f"label: {args.label_file.name} ({n_tokens} tokens)")

    stats = []
    for cfg in cfgs:
        print(f"[{cfg}] aligning {args.runs} runs ...")
        stats.append(build_config(cfg, args.model, label_text, args))

    print(f"\ndataset root: {args.dataset_dir}")
    print(f"{'config':16s} {'runs':>4s} {'T_min':>6s} {'T_mean':>7s} {'T_max':>6s} "
          f"{'T/token':>8s} {'ms/run':>8s}")
    for s in stats:
        print(f"{s['config']:16s} {s['runs']:4d} {s['t_min']:6d} "
              f"{s['t_mean']:7.0f} {s['t_max']:6d} "
              f"{s['t_mean'] / n_tokens:8.1f} {s['mean_ms']:8.0f}")
    print(f"\nall runs are test-only splits under "
          f"{args.dataset_dir}/<config>/test/")


if __name__ == "__main__":
    main()
