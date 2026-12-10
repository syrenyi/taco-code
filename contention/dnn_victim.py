#!/usr/bin/env python3
"""DNN victim: run torchvision model inference on CPU while a bandwidth probe watches
the shared DRAM from another core. Records per-layer wall-clock timestamps (epoch
microseconds, same clock domain as the probe) as ground truth for the future attack
model. Core affinity is set by the driver via taskset.

Usage (normally launched by run_experiment.py):
    python dnn_victim.py --model vgg16 --batch-size 1 --warmup 3 --runs 5 \
        --torch-threads 3 --layers-csv out/layers.csv
"""

import argparse
import csv
import time

import torch

MODELS = [
    "vgg11", "vgg16", "vgg19",
    "resnet18", "resnet34", "resnet50",
    "alexnet", "googlenet", "mobilenet_v2",
    "shufflenet_v2_x1_0", "squeezenet1_0",
]

def now_us():
    return time.time_ns() // 1000


def build_model(name):
    import torchvision.models as tvm
    model = getattr(tvm, name)(weights=None)
    return model.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--torch-threads", type=int, default=3)
    ap.add_argument("--layers-csv", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)

    model = build_model(args.model)
    x = torch.randn(args.batch_size, 3, args.input_size, args.input_size)

    # Hooks on leaf modules only - parents (Sequential, BasicBlock, ...) would
    # double-count their children.
    leaves = [m for m in model.modules() if len(list(m.children())) == 0]
    starts = {}
    rows = []

    def make_pre_hook(idx):
        def hook(module, inputs):
            starts[idx] = now_us()
        return hook

    def make_post_hook(idx):
        def hook(module, inputs, output):
            rows.append((idx, starts.get(idx, 0), now_us()))
        return hook

    for idx, m in enumerate(leaves):
        m.register_forward_pre_hook(make_pre_hook(idx))
        m.register_forward_hook(make_post_hook(idx))

    csv_file = open(args.layers_csv, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["type", "run_idx", "layer_idx", "module", "name",
                     "start_us", "end_us", "dur_us"])

    def run_once(run_type, run_idx):
        t0 = now_us()
        with torch.inference_mode():
            model(x)
        t1 = now_us()
        # Whole-run boundary row first, then the layer rows collected by hooks.
        writer.writerow([run_type, run_idx, "", "__run__", f"{args.model}",
                         t0, t1, t1 - t0])
        for idx, s, e in rows:
            writer.writerow([run_type, run_idx, idx,
                             type(leaves[idx]).__name__, repr(leaves[idx]),
                             s, e, e - s])
        rows.clear()
        csv_file.flush()
        return t1 - t0

    for i in range(args.warmup):
        dur = run_once("warmup", i)
        print(f"warmup {i}: {dur/1e6:.3f} s", flush=True)
    for i in range(args.runs):
        dur = run_once("timed", i)
        print(f"timed {i}: {dur/1e6:.3f} s", flush=True)

    csv_file.close()
    print(f"layer ground truth written to {args.layers_csv} "
          f"({len(leaves)} leaf modules/run)", flush=True)


if __name__ == "__main__":
    main()
