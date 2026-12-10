#!/bin/bash
# nsys collection for the CPU ablation experiment. RUN AS ROOT:
#     sudo bash collect.sh [--model resnet34] [--runs 5] [--configs a,b,..]
#
# Recipe == 参考代码/run_profiling.py:222 (validated on this box, 100 kHz):
#   nsys profile --trace=nvtx --soc-metrics=true \
#     --soc-metrics-set=file:../dram.config --soc-metrics-frequency=100000
# (cuda trace omitted: CPU-only victims; NVTX is all we need for windows)
#
# Outputs: data/nsys_rep/reports_{cfg}/{cfg}_{model}_nsys.nsys-rep
# (file/dir naming keeps the reference pipeline's framework/operator
#  parsing working: framework = reports_ dir label, operator = model_nsys)

set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-$(command -v python)}"  # 实验环境: conda activate dnnmc3
NSYS=/usr/local/bin/nsys
DRAM_CONFIG="$PWD/dram_cpu.config"

# mobilenet_v2,resnet18,resnet34,resnet50,squeezenet,vgg11,vgg16,vgg19,alexnet,googlenet,shufflenet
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

[ "$(id -u)" -eq 0 ] || { echo "run as root: sudo bash $0"; exit 1; }
[ -f "$DRAM_CONFIG" ] || { echo "missing $DRAM_CONFIG"; exit 1; }

# clocks survive reboots poorly - re-lock (idempotent)
jetson_clocks >/dev/null 2>&1 || true
sleep 1

IFS=',' read -ra CFG_LIST <<< "$CONFIGS"
for CFG in "${CFG_LIST[@]}"; do
  OUT_DIR="data/nsys_rep/reports_${CFG}"
  OUT="${OUT_DIR}/${CFG}_${MODEL}_nsys"
  mkdir -p "$OUT_DIR"
  rm -f "${OUT}.nsys-rep" "${OUT}.sqlite" "${OUT}.qdstrm"
  echo "=== [$(date +%H:%M:%S)] collecting ${CFG}/${MODEL} (${RUNS} runs) ==="
  "$NSYS" profile \
    --trace=nvtx \
    --soc-metrics=true \
    --soc-metrics-set="file:${DRAM_CONFIG}" \
    --soc-metrics-frequency=100000 \
    -f true \
    -o "$OUT" \
    "$PYTHON" runner.py --model "$MODEL" --config "$CFG" \
        --runs "$RUNS" --warmup "$WARMUP"
  # runner's timing json is written as root - hand it back
  chown -R "$(stat -c '%u:%g' "$PWD")" "data/timing" "$OUT_DIR" 2>/dev/null || true
done
echo "ALL COLLECTION DONE"
