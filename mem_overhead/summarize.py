#!/usr/bin/env python3
"""Aggregate mem_overhead/results/*/summary.json into paper-ready tables.

Writes mem_overhead/results/summary.md (one table per experiment) and
summary.csv (long format). All memory numbers are peaks:
  - per-process peaks use VmHWM where available (lifetime high-water mark)
  - tree/tag peaks are the max over samples of the instantaneous sum
    (never double-counts processes that did not coexist)
  - PSS sums shared pages proportionally (the honest physical footprint)

Usage:
    conda run -n dnnmc3 python mem_overhead/summarize.py
"""

import csv
import json
import pathlib
import re
from datetime import datetime

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "mem_overhead" / "results"


def mb(kb):
    return round(kb / 1024, 1) if isinstance(kb, (int, float)) else None


def mib_bytes(b):
    """bytes -> MiB (file sizes are bytes, not kB)."""
    return round(b / 1024 / 1024, 1) if isinstance(b, (int, float)) else None


def load_run(run_dir):
    run_dir = pathlib.Path(run_dir)
    summary_p = run_dir / "summary.json"
    if not summary_p.exists():
        return None, None
    summary = json.loads(summary_p.read_text())
    meta_p = run_dir / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    return summary, meta


def tag_peak(summary, tag, key="peak_rss_kb"):
    return (summary.get("per_tag", {}).get(tag, {}) or {}).get(key)


def proc_hwm_peak(summary, tag, cmdline_regex=None):
    """Max VmHWM among processes carrying this tag. Falls back to a cmdline
    regex because a process's stored tag can flip to 'other' if it was read
    in its zombie window (empty cmdline) - cmdline matching recovers it."""
    vals = []
    for p in summary.get("per_proc", []):
        hit = p.get("tag") == tag
        if not hit and cmdline_regex and re.search(cmdline_regex, p.get("cmdline", "")):
            hit = True
        if hit and p.get("peak_hwm_kb"):
            vals.append(p["peak_hwm_kb"])
    return max(vals) if vals else None


def collect(runs_glob):
    runs = {}
    for d in sorted(RESULTS.glob(runs_glob)):
        if d.name in ("report",):
            continue
        summary, meta = load_run(d)
        if summary is not None:
            runs[d.name] = (d, summary, meta or {})
    return runs


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) if c is not None else "-" for c in row) + " |")
    return "\n".join(out)


def exp1():
    runs = collect("exp1/*")
    models = sorted({meta.get("model") for _, _, meta in runs.values()
                     if meta.get("model")})
    rows, csv_rows = [], []
    for m in models:
        base = runs.get(f"{m}_baseline")
        nsys = runs.get(f"{m}_nsys")
        if not base or not nsys:
            print(f"[summarize] exp1/{m}: missing side "
                  f"({'baseline' if not base else 'nsys'}), skipped")
            continue
        b, bm = base[1], base[2]
        n, nm = nsys[1], nsys[2]
        b_hwm = proc_hwm_peak(b, "victim", r"_tvm\.py")
        n_hwm = proc_hwm_peak(n, "victim", r"_tvm\.py")
        nsys_side = tag_peak(n, "nsys")
        delta_vic = (n_hwm - b_hwm) if (b_hwm and n_hwm) else None
        total_extra = (delta_vic + nsys_side) if (delta_vic is not None
                                                  and nsys_side) else None
        rep_mb = mib_bytes(nm.get("nsys_rep_bytes"))
        rows.append([m, mb(b_hwm), mb(n_hwm), mb(delta_vic), mb(nsys_side),
                     mb(total_extra), rep_mb])
        csv_rows.append(["exp1_nsys", m, "baseline_victim_hwm_mb", mb(b_hwm)])
        csv_rows.append(["exp1_nsys", m, "nsys_victim_hwm_mb", mb(n_hwm)])
        csv_rows.append(["exp1_nsys", m, "victim_delta_mb", mb(delta_vic)])
        csv_rows.append(["exp1_nsys", m, "nsys_processes_peak_mb", mb(nsys_side)])
        csv_rows.append(["exp1_nsys", m, "total_extra_mb", mb(total_extra)])
        csv_rows.append(["exp1_nsys", m, "nsys_rep_size_mb", rep_mb])
    if not rows:
        return None, []
    table = md_table(
        ["model", "victim HWM (MB)<br>normal", "victim HWM (MB)<br>nsys",
         "Δvictim (MB)", "nsys-side procs peak (MB)", "total extra (MB)",
         ".nsys-rep (MB)"], rows)
    return ("## Exp1 nsys（GPU trace 采集）额外内存\n"
            "victim = 被测网络进程（单进程，取生命周期峰值 VmHWM，与采样时刻无关）；"
            "nsys-side = nsys 注入/采集相关进程（同一时刻求和的峰值 RSS）。"
            "总额外内存 = Δvictim + nsys-side。\n\n" + table), csv_rows


def exp2():
    # monitor output lives in <run>/mon/, meta.json in <run>/
    runs = {}
    for d in sorted(RESULTS.glob("exp2/*")):
        summary, meta = load_run(d / "mon")
        if summary is not None:
            if not meta:
                meta_p = d / "meta.json"
                meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            runs[d.name] = (d, summary, meta)
    pairs = sorted({(meta.get("model"), meta.get("engine"))
                    for _, _, meta in runs.values() if meta.get("model")})
    rows, csv_rows = [], []
    vic_re = r"dnn_victim\.py|tvm_victim\.py"
    for m, engine in pairs:
        base = runs.get(f"{m}_{engine}_baseline")
        probe = runs.get(f"{m}_{engine}_probe")
        if not base or not probe:
            print(f"[summarize] exp2/{m}/{engine}: missing side, skipped")
            continue
        b, bm = base[1], base[2]
        p, pm = probe[1], probe[2]
        b_hwm = proc_hwm_peak(b, "victim", vic_re)
        p_hwm = proc_hwm_peak(p, "victim", vic_re)
        probe_peak = tag_peak(p, "probe")
        probe_hwm = proc_hwm_peak(p, "probe", r"probe/build/probe")
        delta_vic = (p_hwm - b_hwm) if (b_hwm and p_hwm) else None
        total_extra = (delta_vic + probe_hwm) if (delta_vic is not None
                                                  and probe_hwm) else None
        rows.append([f"{m} (b{bm.get('batch')})", engine, mb(b_hwm), mb(p_hwm),
                     mb(delta_vic), mb(probe_hwm), mb(total_extra)])
        csv_rows.append(["exp2_probe", f"{m}_{engine}", "baseline_victim_hwm_mb", mb(b_hwm)])
        csv_rows.append(["exp2_probe", f"{m}_{engine}", "probe_victim_hwm_mb", mb(p_hwm)])
        csv_rows.append(["exp2_probe", f"{m}_{engine}", "victim_delta_mb", mb(delta_vic)])
        csv_rows.append(["exp2_probe", f"{m}_{engine}", "probe_peak_rss_mb", mb(probe_peak)])
        csv_rows.append(["exp2_probe", f"{m}_{engine}", "probe_hwm_mb", mb(probe_hwm)])
        csv_rows.append(["exp2_probe", f"{m}_{engine}", "total_extra_mb", mb(total_extra)])
    if not rows:
        return None, []
    table = md_table(
        ["model", "engine", "victim HWM (MB)<br>normal", "victim HWM (MB)<br>with probe",
         "Δvictim (MB)", "probe HWM (MB)", "total extra (MB)"], rows)
    return ("## Exp2 probe 探针采集额外内存\n"
            "victim 取生命周期峰值 VmHWM；probe 为 C++ 带宽探针进程（2×8MB 缓冲）。"
            "总额外内存 = Δvictim + probe HWM。\n\n" + table), csv_rows


def exp3():
    runs = collect("exp3/*")
    rows, csv_rows = [], []
    for name, (d, s, m) in runs.items():
        rows.append([m.get("model", name), f"b{m.get('batch')}",
                     m.get("trials_per_task"), m.get("n_records"),
                     mb(s.get("tree_peak_rss_kb")), mb(s.get("tree_peak_pss_kb")),
                     s.get("duration_s")])
        csv_rows.append(["exp3_tune", m.get("model", name), "tree_peak_rss_mb",
                         mb(s.get("tree_peak_rss_kb"))])
        csv_rows.append(["exp3_tune", m.get("model", name), "tree_peak_pss_mb",
                         mb(s.get("tree_peak_pss_kb"))])
        csv_rows.append(["exp3_tune", m.get("model", name), "wall_s",
                         s.get("duration_s")])
    if not rows:
        return None, []
    table = md_table(
        ["model", "batch", "trials/task", "records", "tree peak RSS (MB)",
         "tree peak PSS (MB)", "wall (s)"], rows)
    return ("## Exp3 MetaSchedule 搜索峰值内存\n"
            "调优记录流式写盘，峰值内存不随预算增长；缩减 trials 只影响时长。\n\n"
            + table), csv_rows


def exp4():
    runs = collect("exp4/*")
    rows, csv_rows = [], []
    for name, (d, s, m) in runs.items():
        rows.append([m.get("model", name), f"b{m.get('batch')}",
                     mb(s.get("tree_peak_rss_kb")), mb(s.get("tree_peak_pss_kb")),
                     mib_bytes(m.get("so_bytes")),
                     s.get("duration_s")])
        csv_rows.append(["exp4_compile", m.get("model", name), "peak_rss_mb",
                         mb(s.get("tree_peak_rss_kb"))])
        csv_rows.append(["exp4_compile", m.get("model", name), "peak_pss_mb",
                         mb(s.get("tree_peak_pss_kb"))])
        csv_rows.append(["exp4_compile", m.get("model", name), "so_size_mb",
                         mib_bytes(m.get("so_bytes"))])
        csv_rows.append(["exp4_compile", m.get("model", name), "wall_s",
                         s.get("duration_s")])
    if not rows:
        return None, []
    table = md_table(
        ["model", "batch", "peak RSS (MB)", "peak PSS (MB)", ".so size (MB)",
         "wall (s)"], rows)
    return ("## Exp4 .so 编译峰值内存（CPU / MetaSchedule 路径）\n"
            "tvm_victim.py compile-only（compile_relax + export_library + 数值校验）。\n\n"
            + table), csv_rows


def exp0():
    runs = collect("exp0_gpu_compile/*")
    rows, csv_rows = [], []
    sizes = {}
    sizes_p = RESULTS / "exp0_gpu_compile" / "artifact_sizes.json"
    if sizes_p.exists():
        sizes = json.loads(sizes_p.read_text())
    for name, (d, s, m) in runs.items():
        art = sizes.get(m.get("model", name), {})
        so_b = art.get("so_bytes")
        rows.append([m.get("model", name),
                     mb(s.get("tree_peak_rss_kb")), mb(s.get("tree_peak_pss_kb")),
                     mib_bytes(so_b), s.get("duration_s")])
        csv_rows.append(["exp0_gpu_compile", m.get("model", name), "peak_rss_mb",
                         mb(s.get("tree_peak_rss_kb"))])
        csv_rows.append(["exp0_gpu_compile", m.get("model", name), "so_size_mb",
                         mib_bytes(so_b)])
    if not rows:
        return None, []
    table = md_table(
        ["model", "peak RSS (MB)", "peak PSS (MB)", ".so size (MB)", "wall (s)"],
        rows)
    return ("## Exp0 GPU .so 编译峰值内存（dLight 路径，附带测量）\n"
            "compile_all_tvm.py（torch.export -> dLight -> tvm.compile GPU target）。\n\n"
            + table), csv_rows


def main():
    sections, all_csv = [], []
    for fn in (exp0, exp1, exp2, exp3, exp4):
        section, csv_rows = fn()
        if section:
            sections.append(section)
            all_csv += csv_rows

    notes = """## 口径说明

- **峰值 RSS**：单进程取 VmHWM（生命周期高水位）；进程树/分组取各采样时刻瞬时求和的最大值（不会重复计数未共存的进程）。
- **峰值 PSS**：smaps_rollup 的 Pss 按共享页比例分摊后求和，是跨进程求和更真实的物理占用口径。
- Jetson 统一内存架构下，victim 进程的 RSS 已包含 CUDA 分配。
- 采样间隔 100–250ms（exp3 为 1s）；存活时间超过采样间隔的子进程均被捕获。
- 监控器自身进程不在被采样树内。
- exp1/exp2 的对比运行使用相同脚本与参数（30 轮推理），仅包裹器不同；内存峰值与推理轮数无关。
"""
    out_md = RESULTS / "summary.md"
    out_md.write_text(
        "# 内存开销测量汇总\n\n"
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        + "\n\n".join(sections) + "\n\n" + notes)
    out_csv = RESULTS / "summary.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "subject", "metric", "value_mb_or_s"])
        w.writerows(all_csv)
    print(f"wrote {out_md} and {out_csv}")


if __name__ == "__main__":
    main()
