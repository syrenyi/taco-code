#!/usr/bin/env python3
"""Formal PyTorch probe-trace collection for the attack-model training set.

For each of the 11 torchvision models: run the standard contention experiment
(run_experiment.py: probe alone on core 0, victim pinned to cores 1-3, formal
protocol) with 200 timed rounds, then merge the raw probe trace with the
victim's per-round ground truth into one CSV per model:

    timestamp_us,bandwidth_gbps,run_name
    1789046754611350,20.8127,resnet18_run_0

Round segmentation happens offline (no IPC): layers.csv "__run__" rows give
each timed round's [start_us, end_us] and a probe sample belongs to the round
whose window contains its midpoint - the same assignment rule as
analyze_trace.py. Warmup rounds are discarded. run_name uses the canonical
label-network names (mobilenet/shufflenet/squeezenet, no torchvision
suffixes) so the CSV aligns with output/labels/{Network}_layer.txt keys.

Usage:
    conda run -n dnnmc3 python collect_pytorch_trace.py                  # all 11
    conda run -n dnnmc3 python collect_pytorch_trace.py --models vgg16 --runs 5
"""

import argparse
import bisect
import csv
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from run_experiment import PROBE_BIN, system_state
from tvm_recipes import DEFAULT_VICTIM_CORES, DEFAULT_VICTIM_THREADS, MODEL_BATCHES

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE / "output" / "pytorch_trace"
CSV_HEADER = ["timestamp_us", "bandwidth_gbps", "run_name"]

# Canonical network names for run_name / output CSVs, matching the
# {Network}_layer.txt label keys (mobilenet, not mobilenet_v2).
LABEL_NETWORK = {
    "vgg11": "vgg11", "vgg16": "vgg16", "vgg19": "vgg19",
    "resnet18": "resnet18", "resnet34": "resnet34", "resnet50": "resnet50",
    "alexnet": "alexnet", "googlenet": "googlenet",
    "mobilenet_v2": "mobilenet",
    "shufflenet_v2_x1_0": "shufflenet",
    "squeezenet1_0": "squeezenet",
}


def load_probe_samples(raw_dir: Path) -> List[Tuple[int, int, float]]:
    """probe_trace.csv -> [(start_us, end_us, bandwidth_gbps), ...]."""
    samples = []
    with open(raw_dir / "probe_trace.csv") as f:
        reader = csv.reader(f)
        next(reader)  # header: start_us,end_us,bandwidth_gbps
        for row in reader:
            if not row:
                continue
            samples.append((int(row[0]), int(row[1]), float(row[2])))
    return samples


def load_timed_runs(raw_dir: Path) -> List[Tuple[int, int, int]]:
    """layers.csv whole-inference rows -> [(run_idx, start_us, end_us), ...], timed only."""
    runs = []
    with open(raw_dir / "layers.csv") as f:
        for row in csv.DictReader(f):
            if row["type"] == "timed" and row["module"] == "__run__":
                runs.append((int(row["run_idx"]), int(row["start_us"]),
                             int(row["end_us"])))
    runs.sort()
    return runs


def merge_raw_dir(raw_dir: Path, out_csv: Path, network: str,
                  expected_runs: int) -> List[int]:
    """Merge one raw experiment dir into the per-model CSV.

    Returns the per-round sample counts, in run order.
    """
    samples = load_probe_samples(raw_dir)
    runs = load_timed_runs(raw_dir)
    if len(runs) != expected_runs:
        raise RuntimeError(
            f"{raw_dir}: expected {expected_runs} timed rounds, "
            f"found {len(runs)} (victim did not complete?)")

    starts = [start for _, start, _ in runs]
    per_round: Dict[int, List[Tuple[int, float]]] = {idx: [] for idx, _, _ in runs}
    for s, e, bw in samples:
        mid = (s + e) // 2
        i = bisect.bisect_right(starts, mid) - 1
        if i >= 0 and mid <= runs[i][2]:
            per_round[runs[i][0]].append((s, bw))

    counts = []
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for idx, _start, _end in runs:
            for ts, bw in per_round[idx]:
                writer.writerow([ts, bw, f"{network}_run_{idx}"])
            counts.append(len(per_round[idx]))
    return counts


def collection_complete(out_csv: Path, network: str, expected_runs: int) -> bool:
    """Resume check: the CSV exists and every expected round is present."""
    if not out_csv.exists():
        return False
    seen = set()
    with open(out_csv) as f:
        for row in csv.DictReader(f):
            seen.add(row.get("run_name"))
    return all(f"{network}_run_{i}" in seen for i in range(expected_runs))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(LABEL_NETWORK),
                    help="comma-separated torchvision model names (default: all 11)")
    ap.add_argument("--runs", type=int, default=200,
                    help="formal timed rounds per model (default: %(default)s)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--victim-cores", default=DEFAULT_VICTIM_CORES)
    ap.add_argument("--victim-threads", type=int, default=DEFAULT_VICTIM_THREADS)
    ap.add_argument("--overwrite", action="store_true",
                    help="re-collect models whose CSV already looks complete")
    ap.add_argument("--allow-unlocked", action="store_true",
                    help="proceed even if CPU clocks are not locked")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in LABEL_NETWORK]
    if unknown:
        sys.exit(f"unknown models {unknown}; valid: {sorted(LABEL_NETWORK)}")

    if not PROBE_BIN.exists():
        sys.exit(f"probe binary not found at {PROBE_BIN}; build it with "
                 f"`cmake -S probe -B probe/build && cmake --build probe/build`")

    state = system_state()
    if state.get("clocks_locked") is False and not args.allow_unlocked:
        sys.exit("CPU 时钟未锁定（DVFS 漂移会污染训练集）；请先执行: "
                 "sudo contention/setup_system.sh（或 --allow-unlocked 强制继续）")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    raw_root = OUT_ROOT / "raw"
    print(f"collecting {args.runs} timed rounds x {len(models)} model(s) "
          f"-> {OUT_ROOT}", flush=True)

    summary = []
    for m in models:
        network = LABEL_NETWORK[m]
        out_csv = OUT_ROOT / f"{network}_probe_trace.csv"
        if (out_csv.exists() and not args.overwrite
                and collection_complete(out_csv, network, args.runs)):
            print(f"[{m}] {out_csv.name} already complete, skipping", flush=True)
            summary.append((m, "skipped", None))
            continue

        raw_dir = raw_root / f"{m}_b{MODEL_BATCHES[m]}_{time.strftime('%Y%m%d_%H%M%S')}"
        cmd = [
            sys.executable, str(HERE / "run_experiment.py"),
            "--model", m,
            "--batch-size", str(MODEL_BATCHES[m]),
            "--warmup", str(args.warmup),
            "--runs", str(args.runs),
            "--victim-cores", args.victim_cores,
            "--victim-threads", str(args.victim_threads),
            "--outdir", str(raw_dir),
        ]
        t0 = time.time()
        print(f"[{m}] collecting -> {raw_dir}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"[{m}] run_experiment failed with rc={rc}, no CSV written",
                  flush=True)
            summary.append((m, "FAILED", None))
            continue

        try:
            counts = merge_raw_dir(raw_dir, out_csv, network, args.runs)
        except RuntimeError as exc:
            print(f"[{m}] merge failed: {exc}", flush=True)
            summary.append((m, "FAILED", None))
            continue

        empty = sum(1 for c in counts if c == 0)
        print(f"[{m}] {out_csv.name}: {len(counts)} rounds, "
              f"samples/round min={min(counts)} median={statistics.median(counts):.0f} "
              f"max={max(counts)} empty={empty} ({time.time() - t0:.0f}s)",
              flush=True)
        summary.append((m, "ok" if empty == 0 else "EMPTY_ROUNDS", counts))

    print("\n=== collection summary ===")
    for m, status, counts in summary:
        if counts is None:
            print(f"{m:22s} {status}")
        else:
            print(f"{m:22s} {status:12s} rounds={len(counts)} "
                  f"samples/round min={min(counts)} median={statistics.median(counts):.0f}")
    if any(s != "ok" and s != "skipped" for _, s, _ in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
