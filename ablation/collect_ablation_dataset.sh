#!/bin/bash
# 消融数据集采集编排：7 个 TVM 配置 × 50 轮探针轨迹。
# 复用 collect_probe.sh 的采集协议（探针核0 copy 8MB ~1kHz，victim 核1-3
# 加载预编译 .so），本脚本只负责：锁频检查 + 旧验证数据备份 + 参数固定。
#
# Usage  : bash collect_ablation_dataset.sh
#          ALLOW_UNLOCKED=1 bash collect_ablation_dataset.sh   # 跳过锁频检查

set -euo pipefail
cd "$(dirname "$0")"

# mobilenet_v2,resnet18,resnet34,resnet50,squeezenet,vgg11,vgg16,vgg19,alexnet,googlenet,shufflenet
MODEL=resnet34
RUNS=50
WARMUP=3
CONFIGS="tvmfull,tvmnofusion,tvmnotiling,tvmnocache,tvmnoinline,tvmnopvu,tvmnokernelsel"

# --- 锁频检查（未锁频时 DVFS 漂移会污染轨迹基线，同 contention 正式采集协议）---
MIN_F=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)
MAX_F=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)
if [ "$MIN_F" != "$MAX_F" ] && [ "${ALLOW_UNLOCKED:-0}" != "1" ]; then
  echo "ERROR: CPU 时钟未锁定 (cpu0 min=$MIN_F max=$MAX_F)，基线漂移会污染数据集。"
  echo "请先执行: sudo nvpmodel -m 3 && sudo ../contention/setup_system.sh"
  echo "或强制继续: ALLOW_UNLOCKED=1 bash $0"
  exit 1
fi

# --- 备份 5 轮验证期数据（幂等：目标已存在则跳过，重跑不会吞掉新采集）---
if [ -d data/probe ] && [ ! -d data/probe_validation5 ]; then
  echo "备份 data/probe -> data/probe_validation5"
  mv data/probe data/probe_validation5
fi
if [ ! -d data/timing_validation5 ]; then
  mkdir -p data/timing_validation5
  IFS=',' read -ra CFG_ARR <<< "$CONFIGS"
  for CFG in "${CFG_ARR[@]}"; do
    TJ="data/timing/${CFG}_${MODEL}.json"
    if [ -f "$TJ" ]; then
      cp "$TJ" data/timing_validation5/
    fi
  done
fi

echo "=== [$(date +%H:%M:%S)] ablation dataset collection: ${CONFIGS} x ${RUNS} runs ==="
bash collect_probe.sh --model "$MODEL" --runs "$RUNS" --warmup "$WARMUP" \
    --configs "$CONFIGS"
echo "=== [$(date +%H:%M:%S)] collection DONE ==="
