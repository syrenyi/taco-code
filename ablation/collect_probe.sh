#!/bin/bash
# Probe-channel collection (探针通道采集，无需 root)：探针占核 0，victim 在核 1-3
# 跑 runner（无 nsys）。与 contention/run_experiment.py:139 同款探针调用。
#
# Outputs: data/probe/{cfg}_{model}/probe_trace.csv + timing json（含 run 窗口）
# Usage: bash collect_probe.sh [--model resnet34] [--runs 5] [--configs a,b,..]

set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-$(command -v python)}"  # 实验环境: conda activate dnnmc3
PROBE_BIN=../contention/probe/build/probe
PROBE_CORE=0
PROBE_BUFFER_MB=8

# mobilenet,resnet18,resnet34,resnet50,squeezenet,vgg11,vgg16,vgg19,alexnet,googlenet,shufflenet
MODEL=resnet34
RUNS=5
WARMUP=3
CONFIGS="pytorch,tvmfull,tvmnofusion,tvmnotiling,tvmnocache,tvmnoinline,tvmnopvu,tvmnokernelsel"

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2;;
    --runs) RUNS="$2"; shift 2;;
    --warmup) WARMUP="$2"; shift 2;;
    --configs) CONFIGS="$2"; shift 2;;
    *) echo "unknown arg $1"; exit 1;;
  esac
done

[ -x "$PROBE_BIN" ] || { echo "probe binary missing: $PROBE_BIN"; exit 1; }

IFS=',' read -ra CFG_LIST <<< "$CONFIGS"
for CFG in "${CFG_LIST[@]}"; do
  OUT_DIR="data/probe/${CFG}_${MODEL}"
  mkdir -p "$OUT_DIR"
  rm -f "$OUT_DIR"/probe_trace.csv "$OUT_DIR"/probe_stderr.log
  echo "=== [$(date +%H:%M:%S)] probe-channel ${CFG}/${MODEL} (${RUNS} runs) ==="
  taskset -c "$PROBE_CORE" "$PROBE_BIN" copy 1 $((PROBE_BUFFER_MB << 20)) \
      1000000 8 0 > "$OUT_DIR/probe_trace.csv" 2> "$OUT_DIR/probe_stderr.log" &
  PROBE_PID=$!
  sleep 1.0     # 采一段空闲基线
  "$PYTHON" runner.py --model "$MODEL" --config "$CFG" \
      --runs "$RUNS" --warmup "$WARMUP"
  sleep 1.0     # 尾部空闲基线
  kill -TERM "$PROBE_PID" 2>/dev/null || true
  wait "$PROBE_PID" 2>/dev/null || true
  wc -l "$OUT_DIR/probe_trace.csv"
done
echo "ALL PROBE COLLECTION DONE"
