#!/usr/bin/env python3
"""跨档位 DRAM 读写轨迹图（画图风格逐段取自 参考代码/process_step4_show.py）。

- preprocess_throughput_data：step4/step5 同款（底噪阈 3.0 置零、有效区裁剪、
  10us 网格线性重采样、Savitzky-Golay(11,2)、负值截零）。
- 竖版多面板：step4 compare_operator_physical_across_frameworks_vertical 的
  绘图参数原样照抄（read #4C78A8/#1F4E79、write #F58518/#B05F0A、fill alpha
  0.35、线宽 1.8、Throughput (%)、虚线网格、面板标签在轴下方、dpi300）。
- 面板标签换成消融档位（step4 中预留的 "(a) Baseline/..." 消融标签样式）。

输出：analysis_output/figures/{model}/ablation_vertical.{svg,png} 与
analysis_output/figures/{model}/{cfg}_single.{svg,png}
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import interp1d  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402

# --- step4 同款预处理参数 ---
CONFIG = {
    'NOISE_THRESHOLD': 3.0,
    'TARGET_SAMPLING_INTERVAL': 10000,
    'MIN_POINTS': 50,
    'SG_WINDOW': 11,
    'SG_POLY': 2,
    'MAX_POINTS': 5000,   # CPU 侧 run 可达秒级（10us 网格百万点），DTW 需封顶
}
PLOT_COLORS = {
    "read_fill": "#4C78A8", "read_line": "#1F4E79",
    "write_fill": "#F58518", "write_line": "#B05F0A",
}

MERGED_BASE_DIR = configs.HERE / 'data' / 'merged_output'
FIG_DIR = configs.HERE / 'analysis_output' / 'figures'


def _pick_columns(columns, channel):
    """按通道选 read/write 两列（4 指标集含总量与 CPU 来源两组）。"""
    prefix = {'total': 'DRAM', 'cpu': 'CPU'}[channel]
    rc = [c for c in columns if c.startswith(prefix) and 'Read' in c]
    wc = [c for c in columns if c.startswith(prefix) and 'Write' in c]
    if rc and wc:
        return rc[0], wc[0]
    rc = [c for c in columns if 'Read' in c]
    wc = [c for c in columns if 'Write' in c]
    return (rc[0], wc[0]) if rc and wc else (None, None)


def preprocess_throughput_data(df, channel='total'):
    """step4/5 同款预处理；入参改为 DataFrame（便于按 run 切分复用）。"""
    if df.empty:
        return None, None, None
    df_pivot = df.pivot_table(
        index='timestamp', columns='metricName', values='value',
        aggfunc='first').fillna(0)
    read_col, write_col = _pick_columns(df_pivot.columns, channel)
    if read_col is None:
        return None, None, None
    timestamps = df_pivot.index.to_numpy()
    values = df_pivot[[read_col, write_col]].to_numpy()

    values[values < CONFIG['NOISE_THRESHOLD']] = 0
    activity = values.sum(axis=1)
    valid_idx = np.nonzero(activity)[0]
    if len(valid_idx) < 2:
        return None, None, None
    timestamps = timestamps[valid_idx[0]:valid_idx[-1] + 1]
    values = values[valid_idx[0]:valid_idx[-1] + 1]

    duration_ns = timestamps[-1] - timestamps[0]
    target_points = int(duration_ns / CONFIG['TARGET_SAMPLING_INTERVAL'])
    num_points = min(max(target_points, CONFIG['MIN_POINTS']),
                     CONFIG['MAX_POINTS'])
    new_time_axis = np.linspace(timestamps[0], timestamps[-1], num_points)
    physical = interp1d(timestamps, values, axis=0, kind='linear')(new_time_axis)

    window = min(len(physical), CONFIG['SG_WINDOW'])
    if window % 2 == 0:
        window -= 1
    if window >= 3:
        physical = savgol_filter(physical, window, CONFIG['SG_POLY'], axis=0)
        physical[physical < 0] = 0

    means = np.mean(physical, axis=0)
    stds = np.std(physical, axis=0)
    normalized = np.zeros_like(physical)
    for i in range(2):
        if stds[i] > 1e-6:
            normalized[:, i] = (physical[:, i] - means[i]) / stds[i]

    duration_ns = float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    if duration_ns <= 0:
        duration_ns = float(CONFIG['TARGET_SAMPLING_INTERVAL']
                            * max(len(physical) - 1, 1))
    interval = (duration_ns / (len(physical) - 1)
                if len(physical) > 1 else float(CONFIG['TARGET_SAMPLING_INTERVAL']))
    return physical, normalized, {'duration_ns': duration_ns,
                                  'sample_interval_ns': interval}


def load_series(model, cfg, channel='total'):
    """一个 (cfg, model) 的 merged csv -> 预处理后的 physical 序列。"""
    path = (MERGED_BASE_DIR / f"reports_{cfg}" /
            f"{cfg}_{model}_nsys_merged_final.csv")
    if not path.exists():
        return None
    physical, _, meta = preprocess_throughput_data(pd.read_csv(path),
                                                   channel=channel)
    return None if physical is None else (physical, meta)


def _build_nice_yticks(peak_value):
    """step4 同款 y 轴刻度启发式。"""
    if peak_value <= 0:
        return np.array([0, 1])
    magnitude = 10 ** np.floor(np.log10(peak_value))
    base_steps = np.array([1.0, 2.0, 2.5, 5.0, 10.0])
    candidates = sorted({b * s for s in (magnitude / 10, magnitude, magnitude * 10)
                         if s > 0 for b in base_steps})
    best_ticks, best_score = None, None
    for step in candidates:
        intervals = int(np.ceil(peak_value / step))
        if intervals < 2 or intervals > 5:
            continue
        top_tick = step * intervals
        ticks = np.arange(0, top_tick + step * 0.5, step)
        headroom = (top_tick - peak_value) / peak_value
        score = headroom + abs(intervals - 4) * 0.08
        if best_score is None or score < best_score:
            best_score, best_ticks = score, ticks
    if best_ticks is None:
        step = candidates[0]
        top_tick = step * max(2, int(np.ceil(peak_value / step)))
        best_ticks = np.arange(0, top_tick + step * 0.5, step)
    return best_ticks


def _panel(ax, phys, panel_label, ylabel_on=True):
    """step4 竖版单个面板的绘图体（参数原样照抄）。"""
    time_axis = np.arange(len(phys)) * CONFIG['TARGET_SAMPLING_INTERVAL'] / 1e6
    read_fill = ax.fill_between(time_axis, phys[:, 0],
                                color=PLOT_COLORS['read_fill'],
                                alpha=0.35, label='Read Area')
    read_line, = ax.plot(time_axis, phys[:, 0],
                         color=PLOT_COLORS['read_line'], linewidth=1.8,
                         label='Read Peak')
    write_fill = ax.fill_between(time_axis, phys[:, 1],
                                 color=PLOT_COLORS['write_fill'],
                                 alpha=0.35, label='Write Area')
    write_line, = ax.plot(time_axis, phys[:, 1],
                          color=PLOT_COLORS['write_line'], linewidth=1.8,
                          label='Write Peak')
    local_peak = min(float(np.max(phys)), 100)
    y_ticks = _build_nice_yticks(local_peak)
    y_ticks = y_ticks[y_ticks <= 100]
    if len(y_ticks) == 0:
        y_ticks = np.array([0, 100])
    ax.set_yticks(y_ticks)
    ax.set_ylim(0, min(100, y_ticks[-1]))
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.tick_params(axis='y', labelsize=11)
    ax.set_xlabel("")
    ax.set_xticks([])
    ax.tick_params(axis='x', which='both', bottom=False, top=False,
                   labelbottom=False)
    ax.text(0.5, -0.18, panel_label, transform=ax.transAxes, ha='center',
            va='top', fontsize=13, clip_on=False)
    return [read_fill, read_line, write_fill, write_line], \
        ['Read Area', 'Read Peak', 'Write Area', 'Write Peak']


def plot_model_vertical(model, series, channel='total'):
    """一模型一图：全部档位竖向堆叠（step4 竖版布局）。"""
    avail = [(cfg, series[cfg]) for cfg in configs.CONFIG_LABELS
             if series.get(cfg)]
    if not avail:
        print(f"[{model}] 无可用数据")
        return
    rows = len(avail)
    fig_width = 8.0
    fig_height = max(4.2, 1.45 * rows + 0.9)
    fig, axes = plt.subplots(rows, 1, figsize=(fig_width, fig_height),
                             sharex=False, sharey=False)
    if rows == 1:
        axes = [axes]
    legend_handles = legend_labels = None
    for idx, (cfg, (phys, _)) in enumerate(avail):
        handles, labels = _panel(axes[idx], phys,
                                 configs.PANEL_LABELS.get(cfg, cfg))
        if legend_handles is None:
            legend_handles, legend_labels = handles, labels
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc='upper center', ncol=4,
                   frameon=False, bbox_to_anchor=(0.545, 0.995), fontsize=12)
    fig.supylabel("Throughput (%)", fontsize=15, x=0.012)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.08, top=0.88,
                        hspace=0.68)
    out = FIG_DIR / model
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(out / f"ablation_vertical_{channel}.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"[{model}] -> {out}/ablation_vertical_{channel}.{{svg,png}} "
          f"({rows} 档)")


def plot_singles(model, series, channel='total'):
    for cfg, item in series.items():
        if not item:
            continue
        fig, ax = plt.subplots(figsize=(8.0, 2.8))
        _panel(ax, item[0], configs.PANEL_LABELS.get(cfg, cfg))
        ax.legend(loc='upper right', fontsize=10)
        out = FIG_DIR / model
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("svg", "png"):
            fig.savefig(out / f"{cfg}_single_{channel}.{ext}", dpi=300,
                        bbox_inches="tight")
        plt.close(fig)
        print(f"[{model}] -> {out}/{cfg}_single_{channel}.{{svg,png}}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--channel', default='total', choices=['total', 'cpu'])
    ap.add_argument('models', nargs='*')
    args = ap.parse_args()
    models = args.models or configs.ACTIVE_MODELS
    for model in models:
        series = {cfg: load_series(model, cfg, channel=args.channel)
                  for cfg in configs.CONFIG_LABELS}
        missing = [c for c, v in series.items() if not v]
        if missing:
            print(f"[{model}] 缺少档位数据: {missing}")
        plot_model_vertical(model, series, channel=args.channel)
        plot_singles(model, series, channel=args.channel)


if __name__ == '__main__':
    main()
