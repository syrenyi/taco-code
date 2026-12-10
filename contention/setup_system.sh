#!/bin/bash
# 实验前系统状态检查 + 时钟锁定（只锁频，不改功耗模式）
#
#
# 功耗模式由使用者自行设置并长期保持（预期固定为 mode 3 = 20W：6核在线，
# CPU 上限 1.4976GHz，命令 sudo nvpmodel -m 3），本脚本不代为修改。
# 本机 nvpmodel 模式（/etc/nvpmodel.conf，默认 mode 2）：
#   0  MAXN   6核在线, CPU上限不设限(1.984GHz)
#   1  10W    4核在线, CPU上限 1.1904GHz
#   2  15W    4核在线, CPU上限 1.4208GHz   <-- 默认
#   3  20W    6核在线, CPU上限 1.4976GHz   <-- 实验预期状态
#
# 用法：
#   bash setup_system.sh          仅查看当前状态（无需 root）
#   sudo bash setup_system.sh     锁定 CPU/EMC/GPU 时钟（jetson_clocks）
#
# 说明：
#   - 锁频用 jetson_clocks：把时钟固定在当前功耗模式的上限，消除 DVFS
#     漂移（锁的是"稳定"，不追求绝对最高频率）；锁定在重启后失效，
#     需重新执行本脚本。
#   - 20W 模式下核 4-5 在线，run_experiment.py 会自动把 victim 分配到
#     除探针核外的全部在线核（1-5），无需改参数。
set -e

show_state() {
    echo "== 当前系统状态 =="
    nvpmodel -q | head -1
    echo "online CPUs : $(cat /sys/devices/system/cpu/online)  (present: $(cat /sys/devices/system/cpu/present))"
    local base=/sys/devices/system/cpu/cpu0/cpufreq
    local gov fmin fmax
    gov=$(cat "$base/scaling_governor")
    fmin=$(cat "$base/scaling_min_freq")
    fmax=$(cat "$base/scaling_max_freq")
    echo "cpu0        : governor=$gov  min=$((fmin/1000))MHz  max=$((fmax/1000))MHz"
    if [ "$fmin" = "$fmax" ]; then
        echo "时钟状态    : 已锁定 (min==max)"
    else
        echo "时钟状态    : 未锁定 (DVFS 活跃，会产生漂移)"
    fi
    if command -v jetson_clocks >/dev/null; then
        jetson_clocks --show 2>/dev/null | grep -E "CPU|EMC" | head -4 || true
    fi
}

if [ "$(id -u)" -ne 0 ]; then
    show_state
    echo
    echo "当前非 root，仅查看。要锁定时钟请执行:"
    echo "  sudo jetson_clocks    # 锁定 CPU/EMC/GPU 时钟（消除 DVFS 漂移）"
    echo "或直接: sudo bash $0"
    exit 0
fi

echo "== 锁定时钟 (jetson_clocks) =="
jetson_clocks
sleep 2
echo
show_state
