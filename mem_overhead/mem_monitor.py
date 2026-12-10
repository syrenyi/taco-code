#!/usr/bin/env python3
"""Process-tree peak-memory sampler (stdlib-only /proc parsing, no psutil).

Wraps a command, samples every --interval-ms the whole descendant tree of the
launched process, and reports per-process / per-tag / whole-tree peaks of
RSS, PSS and VmHWM. The monitor itself is the parent and is never counted.

Metrics:
  VmRSS  resident set size per process (kB)
  VmHWM  lifetime high-water mark of RSS per process (kB, monotonic)
  Pss    proportional set size from /proc/<pid>/smaps_rollup (kB; shared
         pages divided by the number of sharing processes -> the honest
         "physical memory occupied" when summing across a tree)

Tree/tag peaks are the maximum over samples of the *instantaneous* sum, so
they never double-count two processes that did not coexist.

Usage:
    python mem_monitor.py --interval-ms 250 \
        --tag victim='dnn_victim\\.py|tvm_victim\\.py' --tag probe='probe/build/probe' \
        --out results/exp2/vgg16_torch_probe -- <command...>

Outputs (in --out):
    samples.csv   one row per tick: tree sums + per-tag RSS sums
    summary.json  per-process peaks, per-tag peaks, tree peaks, rc, duration
"""

import argparse
import csv
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path


def read_status(pid):
    """Name/VmRSS/VmHWM from /proc/<pid>/status (kB)."""
    name, rss, hwm = None, None, None
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("Name:"):
                    name = line.split(":", 1)[1].strip()
                elif line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
                if name and rss and hwm:
                    break
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return name, rss, hwm


def read_ppid(pid):
    """PPid from /proc/<pid>/stat (comm may contain spaces -> parse past last ')')."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            data = f.read()
        rest = data[data.rfind(")") + 1:].split()
        return int(rest[1])  # state, ppid, ...
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
        return None


def read_cmdline(pid):
    try:
        raw = open(f"/proc/{pid}/cmdline", "rb").read()
        return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return ""


def read_pss(pid):
    """Pss from /proc/<pid>/smaps_rollup (kB); None if unavailable."""
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        pass
    return None


def list_pids():
    try:
        return [int(e.name) for e in os.scandir("/proc") if e.name.isdigit()]
    except OSError:
        return []


def descendants_of(root_pid, ppid_of):
    """root_pid + all processes whose PPid chain reaches root_pid."""
    children = {}
    for pid, ppid in ppid_of.items():
        children.setdefault(ppid, []).append(pid)
    seen, stack = {root_pid}, [root_pid]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


class ProcTracker:
    """Per-pid peaks kept across the whole run (processes may exit early)."""

    def __init__(self):
        self.info = {}  # pid -> dict(name, cmdline, tag, peak_rss, peak_hwm, peak_pss, first_s, last_s)

    def update(self, pid, name, cmdline, tag, rss, hwm, pss, now):
        rec = self.info.setdefault(pid, {
            "name": name or "?", "cmdline": cmdline, "tag": tag,
            "peak_rss_kb": 0, "peak_hwm_kb": 0, "peak_pss_kb": 0,
            "first_s": now, "last_s": now,
        })
        rec["last_s"] = now
        if name:
            rec["name"] = name
        if cmdline:
            rec["cmdline"] = cmdline
        if tag:
            rec["tag"] = tag
        if rss:
            rec["peak_rss_kb"] = max(rec["peak_rss_kb"], rss)
        if hwm:
            rec["peak_hwm_kb"] = max(rec["peak_hwm_kb"], hwm)
        if pss:
            rec["peak_pss_kb"] = max(rec["peak_pss_kb"], pss)


def classify(pid, name, cmdline, tag_rules):
    """First matching tag wins; a rule matches the full cmdline OR the comm
    name (needed because wrapper processes embed the app command in their
    own cmdline, e.g. 'nsys profile ... python victim.py'). None = no match
    (zombies have an empty cmdline - keep their previous tag)."""
    for tag, pattern in tag_rules:
        if (cmdline and re.search(pattern, cmdline)) or (
                name and re.search(pattern, name)):
            return tag
    return None


def sample_tree(root_pid, tag_rules, tracker, now):
    """One sampling tick -> (per-pid {rss,pss,hwm,tag}, tag sums, tree sums)."""
    pids = list_pids()
    ppid_of = {}
    for pid in pids:
        ppid = read_ppid(pid)
        if ppid is not None:
            ppid_of[pid] = ppid
    if root_pid not in ppid_of and root_pid not in pids:
        return None  # root gone

    live = descendants_of(root_pid, ppid_of)
    per_tag_rss, per_tag_pss = {}, {}
    tree_rss = tree_pss = 0
    for pid in live:
        if pid == os.getpid():
            continue
        name, rss, hwm = read_status(pid)
        if name is None:
            continue
        cmdline = read_cmdline(pid)
        pss = read_pss(pid)
        tag = classify(pid, name, cmdline, tag_rules)
        if tag is None:
            tag = tracker.info.get(pid, {}).get("tag") or "other"
        tracker.update(pid, name, cmdline, tag, rss, hwm, pss, now)
        if rss:
            tree_rss += rss
            per_tag_rss[tag] = per_tag_rss.get(tag, 0) + rss
        if pss:
            tree_pss += pss
            per_tag_pss[tag] = per_tag_pss.get(tag, 0) + pss
    return {"n_procs": len(live), "tree_rss_kb": tree_rss, "tree_pss_kb": tree_pss,
            "tag_rss": per_tag_rss, "tag_pss": per_tag_pss}


def run_monitored(cmd, out_dir, interval_ms, tag_rules, extra_meta=None,
                  tail_timeout_s=10.0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag_names = [t for t, _ in tag_rules] + ["other"]
    interval = interval_ms / 1000.0

    start = time.time()
    child = subprocess.Popen(cmd, start_new_session=True)

    stop = {"flag": False}

    def on_signal(signum, _frame):
        stop["flag"] = True
        try:
            os.killpg(child.pid, signum)
        except (ProcessLookupError, PermissionError):
            pass

    prev_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        prev_handlers[sig] = signal.signal(sig, on_signal)

    tracker = ProcTracker()
    tree_peak_rss = tree_peak_pss = 0
    tag_peaks = {t: {"peak_rss_kb": 0, "peak_pss_kb": 0} for t in tag_names}
    samples_path = out_dir / "samples.csv"
    n_samples = 0
    with open(samples_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["t_s", "n_procs", "tree_rss_kb", "tree_pss_kb"]
                        + [f"{t}_rss_kb" for t in tag_names])
        while True:
            now = time.time() - start
            snap = sample_tree(child.pid, tag_rules, tracker, now)
            if snap is not None:
                tree_peak_rss = max(tree_peak_rss, snap["tree_rss_kb"])
                tree_peak_pss = max(tree_peak_pss, snap["tree_pss_kb"])
                for t in tag_names:
                    tag_peaks[t]["peak_rss_kb"] = max(
                        tag_peaks[t]["peak_rss_kb"], snap["tag_rss"].get(t, 0))
                    tag_peaks[t]["peak_pss_kb"] = max(
                        tag_peaks[t]["peak_pss_kb"], snap["tag_pss"].get(t, 0))
                writer.writerow([f"{now:.3f}", snap["n_procs"],
                                 snap["tree_rss_kb"], snap["tree_pss_kb"]]
                                + [snap["tag_rss"].get(t, 0) for t in tag_names])
                n_samples += 1
            rc = child.poll()
            if rc is not None:
                # let stragglers (e.g. report writers) settle, then stop
                if snap is None or snap["n_procs"] <= 0 or time.time() - start > tail_timeout_s:
                    break
            elif stop["flag"]:
                os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(interval)

    for sig, handler in prev_handlers.items():
        signal.signal(sig, handler)
    rc = child.wait()
    duration = time.time() - start

    per_proc = []
    for pid, rec in sorted(tracker.info.items()):
        per_proc.append({
            "pid": pid, "name": rec["name"], "tag": rec["tag"],
            "cmdline": rec["cmdline"][:200],
            "peak_rss_kb": rec["peak_rss_kb"],
            "peak_hwm_kb": rec["peak_hwm_kb"],
            "peak_pss_kb": rec["peak_pss_kb"],
            "alive_s": round(rec["last_s"] - rec["first_s"], 1),
        })
    tag_summary = {t: v for t, v in tag_peaks.items() if v["peak_rss_kb"] > 0}
    # distinct processes per tag (how many coexisted at the tag's peak is in samples.csv)
    for t in tag_summary:
        tag_summary[t]["n_procs_seen"] = sum(1 for r in per_proc if r["tag"] == t)

    summary = {
        "command": cmd,
        "rc": rc,
        "duration_s": round(duration, 1),
        "interval_ms": interval_ms,
        "n_samples": n_samples,
        "start_ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start)),
        "tree_peak_rss_kb": tree_peak_rss,
        "tree_peak_pss_kb": tree_peak_pss,
        "per_tag": tag_summary,
        "per_proc": per_proc,
        # max RSS of any single waited-for child (kernel accounting, cross-check)
        "rusage_children_maxrss_kb": resource.getrusage(
            resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    if extra_meta:
        summary["meta"] = extra_meta
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[mem_monitor] rc={rc} duration={duration:.1f}s "
          f"tree_peak_rss={tree_peak_rss/1024:.1f}MB "
          f"tree_peak_pss={tree_peak_pss/1024:.1f}MB -> {out_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval-ms", type=int, default=250)
    ap.add_argument("--tag", action="append", default=[],
                    metavar="NAME=REGEX",
                    help="classify processes whose cmdline matches REGEX as NAME "
                         "(repeatable; first match wins; rest = 'other')")
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="command after '--'")
    args = ap.parse_args()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("no command given (put it after '--')")

    tag_rules = []
    for spec in args.tag:
        name, _, pattern = spec.partition("=")
        if not pattern:
            ap.error(f"bad --tag {spec!r} (expected NAME=REGEX)")
        tag_rules.append((name, pattern))
    run_monitored(cmd, args.out, args.interval_ms, tag_rules)
    sys.exit(0)


if __name__ == "__main__":
    main()
