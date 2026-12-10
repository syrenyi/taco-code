#!/usr/bin/env python3
"""汇总表：档位 × (CVS / 平均时延 / 每次推理 DRAM 读写字节)。

DRAM 字节按 ∫Throughput% × 峰值带宽 × dt 折算：
  bytes = Σ value/100 × PEAK_DRAM_BW × 采样间隔
  (dram.config 的指标是 pct_of_peak_sustained_elapsed；Orin NX 16GB
   LPDDR5 峰值 102.4 GB/s，写入报告并保持可配)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402

PEAK_DRAM_BW = 102.4e9          # Orin NX 16GB LPDDR5 峰值带宽(记录在报告)
MERGED_BASE_DIR = configs.HERE / 'data' / 'merged_output'
TIMING_DIR = configs.HERE / 'data' / 'timing'
ANALYSIS_DIR = configs.HERE / 'analysis_output'


def dram_bytes_per_run(model, cfg):
    path = (MERGED_BASE_DIR / f"reports_{cfg}" /
            f"{cfg}_{model}_nsys_merged_final.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    out = {"read_bytes": [], "write_bytes": [], "run_ms": []}
    for name, g in df.groupby('nvtxName'):
        pivot = g.pivot_table(index='timestamp', columns='metricName',
                              values='value', aggfunc='first')
        ts = pivot.index.to_numpy()
        if len(ts) < 2:
            continue
        dt = np.median(np.diff(ts)) / 1e9   # 秒（~10us）
        # 4 指标集：优先 CPU 来源（干净归因），否则总量
        rc = [c for c in pivot.columns
              if c.startswith('CPU') and 'Read' in c] or \
             [c for c in pivot.columns
              if c.startswith('DRAM') and 'Read' in c] or \
             [c for c in pivot.columns if 'Read' in c]
        wc = [c for c in pivot.columns
              if c.startswith('CPU') and 'Write' in c] or \
             [c for c in pivot.columns
              if c.startswith('DRAM') and 'Write' in c] or \
             [c for c in pivot.columns if 'Write' in c]
        if not rc or not wc:
            continue
        out["read_bytes"].append(float((pivot[rc[0]].to_numpy()
                                        / 100 * PEAK_DRAM_BW * dt).sum()))
        out["write_bytes"].append(float((pivot[wc[0]].to_numpy()
                                         / 100 * PEAK_DRAM_BW * dt).sum()))
        out["run_ms"].append(float((ts[-1] - ts[0]) / 1e6))
    return out


def main():
    models = sys.argv[1:] or configs.ACTIVE_MODELS
    cvs_path = ANALYSIS_DIR / 'framework_cvs_scores.csv'
    cvs = pd.read_csv(cvs_path) if cvs_path.exists() else None

    rows = []
    for cfg in configs.CONFIG_LABELS:
        for model in models:
            timing = configs.timing_json(cfg, model)
            lat = json.loads(timing.read_text()) if timing.exists() else None
            dram = dram_bytes_per_run(model, cfg)
            cvs_val = (float(cvs.loc[cvs.Framework == cfg, 'CVS'].iloc[0])
                       if cvs is not None and (cvs.Framework == cfg).any()
                       else None)
            rows.append({
                "config": cfg, "model": model,
                "axis": configs.AXIS_DESCRIPTIONS[cfg],
                "mean_ms": lat["mean_ms"] if lat else None,
                "cvs": cvs_val,
                "read_MB_per_inf": (round(np.mean(dram["read_bytes"]) / 1e6, 1)
                                    if dram and dram["read_bytes"] else None),
                "write_MB_per_inf": (round(np.mean(dram["write_bytes"]) / 1e6, 1)
                                     if dram and dram["write_bytes"] else None),
            })
    df = pd.DataFrame(rows)
    out_csv = ANALYSIS_DIR / 'summary.csv'
    df.to_csv(out_csv, index=False)
    with open(ANALYSIS_DIR / 'summary.md', 'w') as f:
        f.write(f"# 消融实验汇总（{', '.join(models)}）\n\n"
                f"峰值带宽假设 {PEAK_DRAM_BW/1e9:.1f} GB/s；"
                f"TVM {configs.TVM_VERSION}\n\n")
        for model in models:
            sub = df[df.model == model].set_index('config').reindex(
                configs.CONFIG_LABELS)
            f.write(f"\n## {model}\n\n")
            f.write(sub[['axis', 'mean_ms', 'cvs', 'read_MB_per_inf',
                         'write_MB_per_inf']].to_markdown())
            f.write('\n')
    print(df.to_string(index=False))
    print(f"-> {out_csv} / summary.md")


if __name__ == '__main__':
    main()
