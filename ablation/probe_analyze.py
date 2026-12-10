#!/usr/bin/env python3
"""探针通道分析（画图风格取自 参考代码/process_step4_show.py，CVS 核心取自
process_step5_post.py）。

输入：data/probe/{cfg}_{model}/probe_trace.csv（start_us,end_us,bandwidth_gbps）
      data/timing/{cfg}_{model}.json（windows_us 等对齐信息）
产出：
  analysis_output/figures/{model}/probe_vertical.{svg,png}   八档竖排（每档取
    中位时延 run 的带宽轨迹；灰色虚线=该档空闲基线）
  analysis_output/figures/{model}/{cfg}_probe_runs.{svg,png} 单档多 run 叠加
    （run 间稳定性目视）
  analysis_output/probe_summary.csv   每档：基线 GB/s、平均压降%、run 间
    相关性（信号质量证据）、时延
  analysis_output/framework_cvs_scores_probe.csv  run 级 CVS（step5 公式）
"""

import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import interp1d  # noqa: E402
from scipy.signal import find_peaks, peak_prominences, peak_widths, \
    savgol_filter  # noqa: E402
from dtaidistance import dtw_ndim  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402
from cvs_ablation import (dependent_dtw_distance, normalize_series,  # noqa: E402
                          mahalanobis_distance, extract_feature_vector)
from show_ablation import _build_nice_yticks  # noqa: E402

PROBE_DIR = configs.HERE / 'data' / 'probe'
FIG_DIR = configs.HERE / 'analysis_output' / 'figures'
OUT_DIR = configs.HERE / 'analysis_output'

RESAMPLE_N = 2000
SG_WINDOW, SG_POLY = 11, 2


def load_probe(cfg, model):
    """-> (samples DataFrame(mid_us, gbps), timing dict) 或 None。"""
    d = PROBE_DIR / f"{cfg}_{model}"
    csv = d / "probe_trace.csv"
    tj = configs.timing_json(cfg, model)
    if not csv.exists() or not tj.exists():
        return None
    df = pd.read_csv(csv)
    if df.empty or len(df) < 10:
        return None
    df["mid_us"] = (df["start_us"] + df["end_us"]) // 2
    return df, json.loads(tj.read_text())


def run_series(samples, timing):
    """-> list of (run_idx, ts_norm, bw_resampled, baseline_gbps)。"""
    out = []
    pre, post = timing.get("pre_idle_us"), timing.get("post_idle_us")
    def idle_bw(win):
        if not win:
            return None
        m = (samples.mid_us >= win[0]) & (samples.mid_us <= win[1])
        return float(samples.bandwidth_gbps[m].mean()) if m.sum() >= 3 else None
    baselines = [b for b in (idle_bw(pre), idle_bw(post)) if b]
    baseline = float(np.mean(baselines)) if baselines else None
    for i, win in enumerate(timing.get("windows_us", [])):
        m = (samples.mid_us >= win[0]) & (samples.mid_us <= win[1])
        g = samples[m].sort_values("mid_us")
        if len(g) < 20:
            continue
        t = g.mid_us.to_numpy(dtype=float)
        v = g.bandwidth_gbps.to_numpy(dtype=float)
        x = np.linspace(t[0], t[-1], RESAMPLE_N)
        y = interp1d(t, v, kind='linear')(x)
        w = min(RESAMPLE_N, SG_WINDOW)
        if w % 2 == 0:
            w -= 1
        if w >= 3:
            y = savgol_filter(y, w, SG_POLY)
            y[y < 0] = 0
        out.append((i, (x - x[0]) / 1e6, y, baseline))
    return out


def zscore(y):
    s = y.std()
    return (y - y.mean()) / s if s > 1e-9 else np.zeros_like(y)


def corr_runs(series):
    """相邻 run 等长重采样相关性（信号质量证据）。"""
    cors = []
    for i in range(len(series) - 1):
        a, b = series[i][2], series[i + 1][2]
        cors.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(cors)) if cors else float('nan')


def main():
    models = sys.argv[1:] or configs.ACTIVE_MODELS
    for model in models:
        data = {}
        for cfg in configs.CONFIG_LABELS:
            loaded = load_probe(cfg, model)
            if not loaded:
                continue
            series = run_series(*loaded)
            if series:
                data[cfg] = series
        if not data:
            print(f"[{model}] 无探针数据")
            continue

        # --- 竖排八档图（每档取中位时延 run） ---
        avail = [(cfg, data[cfg]) for cfg in configs.CONFIG_LABELS if cfg in data]
        rows = len(avail)
        fig, axes = plt.subplots(rows, 1,
                                 figsize=(8.0, max(4.2, 1.45 * rows + 0.9)))
        if rows == 1:
            axes = [axes]
        for ax, (cfg, series) in zip(axes, avail):
            pick = min(series, key=lambda s: abs(
                np.mean(s[2]) - np.median([np.mean(x[2]) for x in series])))
            idx, t, y, base = pick
            ax.fill_between(t, y, color="#4C78A8", alpha=0.35)
            ax.plot(t, y, color="#1F4E79", linewidth=1.6)
            if base:
                ax.axhline(base, color="#6C757D", linestyle='--',
                           linewidth=1.2)
            peak = min(float(y.max()), 100)
            ticks = _build_nice_yticks(peak)
            ticks = ticks[ticks <= peak * 1.05]
            ax.set_yticks(ticks)
            ax.set_ylim(bottom=0)
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.tick_params(axis='y', labelsize=11)
            ax.set_xticks([])
            ax.tick_params(axis='x', which='both', bottom=False,
                           labelbottom=False)
            ax.text(0.5, -0.18, configs.PANEL_LABELS.get(cfg, cfg),
                    transform=ax.transAxes, ha='center', va='top',
                    fontsize=13, clip_on=False)
        fig.supylabel("Probe BW (GB/s)", fontsize=15, x=0.012)
        fig.subplots_adjust(left=0.10, right=0.99, bottom=0.08, top=0.94,
                            hspace=0.68)
        out = FIG_DIR / model
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("svg", "png"):
            fig.savefig(out / f"probe_vertical.{ext}", dpi=300,
                        bbox_inches="tight")
        plt.close(fig)
        print(f"[{model}] -> {out}/probe_vertical.{{svg,png}} ({rows} 档)")

        # --- 单档多 run 叠加 ---
        for cfg, series in avail:
            fig, ax = plt.subplots(figsize=(8.0, 2.6))
            for idx, t, y, base in series:
                ax.plot(t, y, linewidth=1.0, alpha=0.75, label=f"run{idx}")
            if series[0][3]:
                ax.axhline(series[0][3], color="#6C757D", linestyle='--',
                           linewidth=1.2)
            ax.set_ylabel("Probe BW (GB/s)", fontsize=13)
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.legend(fontsize=8, ncol=len(series), loc='upper center')
            for ext in ("svg", "png"):
                fig.savefig(out / f"{cfg}_probe_runs.{ext}", dpi=300,
                            bbox_inches="tight")
            plt.close(fig)

        # --- 汇总 + run 级 CVS（step5 公式，1 维序列） ---
        rows_sum = []
        samples_by_cfg = {}
        for cfg, series in avail:
            baseline = float(np.mean([s[3] for s in series if s[3]])) \
                if any(s[3] for s in series) else np.nan
            mean_bw = float(np.mean([np.mean(s[2]) for s in series]))
            drop = (baseline - mean_bw) / baseline * 100 \
                if baseline and baseline > 0 else np.nan
            tj = json.loads(configs.timing_json(cfg, model).read_text())
            rows_sum.append({
                "config": cfg, "model": model,
                "idle_baseline_gbps": round(baseline, 2),
                "mean_bw_gbps": round(mean_bw, 2),
                "drop_pct": round(drop, 1) if drop == drop else None,
                "run_corr": round(corr_runs(series), 3),
                "mean_ms": tj["mean_ms"], "runs": len(series),
            })
            samples_by_cfg[cfg] = [
                {"norm": zscore(s[2]).reshape(-1, 1),
                 "feat": extract_feature_vector(
                     zscore(s[2]).reshape(-1, 1),
                     {'duration_ns': s[1][-1] * 1e6, 'sample_interval_ns':
                      (s[1][-1] / max(len(s[2]) - 1, 1)) * 1e6},
                     n_channels=1)}
                for s in series]
        pd.DataFrame(rows_sum).to_csv(
            OUT_DIR / f"probe_summary_{model}.csv", index=False)
        print(pd.DataFrame(rows_sum).to_string(index=False))

        # CVS：档内 run 对（1 维 DTW + 3 维特征 Mahalanobis）
        all_feats = np.vstack([s["feat"] for cfg in samples_by_cfg
                               for s in samples_by_cfg[cfg]])
        cov = np.cov(all_feats, rowvar=False) + np.eye(all_feats.shape[1]) * 1e-9
        cov_inv = np.linalg.pinv(cov)
        cvs_rows = []
        for cfg, items in samples_by_cfg.items():
            if len(items) < 2:
                continue
            pairs = []
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    m = dependent_dtw_distance(items[i]["norm"],
                                               items[j]["norm"])
                    if m is None:
                        continue
                    pairs.append((m, mahalanobis_distance(
                        items[i]["feat"], items[j]["feat"], cov_inv)))
            if not pairs:
                continue
            mn = normalize_series([p[0] for p in pairs])
            fn = normalize_series([p[1] for p in pairs])
            comp = [0.6 * a + 0.4 * b for a, b in zip(mn, fn)]
            cvs_rows.append({
                "Framework": cfg, "SampleUnit": "run",
                "Channel": "probe", "PairCount": len(comp),
                "MeanCompositeDistance": float(np.mean(comp)),
                "VarianceCompositeDistance": float(np.var(comp)),
                "CVS": float(np.var(comp) + 0.4 * np.mean(comp)),
            })
        if cvs_rows:
            pd.DataFrame(cvs_rows).sort_values('CVS').to_csv(
                OUT_DIR / f"framework_cvs_scores_probe_{model}.csv",
                index=False)
            print(pd.DataFrame(cvs_rows).sort_values('CVS').to_string(
                index=False))


if __name__ == '__main__':
    main()
