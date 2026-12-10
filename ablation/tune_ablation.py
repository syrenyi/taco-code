#!/usr/bin/env python3
"""MetaSchedule tuning for one ablation config on one model (CPU target).

Each TVM config except tvmnokernelsel needs its OWN database: the search
space rules differ per config, so the tuner must re-search inside the
restricted space (compiling from tvmfull's DB would fall back to default
schedules for workloads whose best record uses the disabled optimization —
mixing axes instead of ablating one).

Usage:
    conda run -n dnnmc3 python tune_ablation.py --model resnet34 \
        --config tvmfull --trials-per-task 8
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402


def bootstrap():
    os.sched_setaffinity(0, configs.VICTIM_CPUS)
    for k, v in (("TVM_NUM_THREADS", str(configs.RUNTIME_THREADS)),
                 ("TVM_BIND_THREADS", "1"),
                 ("TVM_EXCLUDE_WORKER0", "0"),
                 ("OMP_NUM_THREADS", str(configs.RUNTIME_THREADS))):
        os.environ.setdefault(k, v)


def check_coverage(tasks, database):
    covered, uncovered = 0, []
    for t in tasks:
        workload = database.commit_workload(t.mod)
        if len(database.get_top_k(workload, 1)) >= 1:
            covered += 1
        else:
            uncovered.append(t.task_name)
    return covered, uncovered


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="resnet34", choices=sorted(configs.MODEL_BATCHES))
    ap.add_argument("--config", required=True, choices=configs.CONFIG_LABELS)
    ap.add_argument("--trials-per-task", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-only", action="store_true",
                    help="report per-task coverage of the existing DB")
    args = ap.parse_args()

    if args.config not in configs.NEEDS_TUNING:
        ap.error(f"config '{args.config}' does not use a tuning database")

    bootstrap()
    from tvm import meta_schedule as ms
    from tvm.target import Target

    target = Target(configs.TVM_TARGET)
    work_dir = configs.tune_dir(args.model, args.config)
    batch = configs.MODEL_BATCHES[args.model]

    mod, _, _ = configs.export_module(
        args.model, batch, configs.INPUT_SIZE,
        fusion=(args.config != "tvmnofusion"))
    tasks = ms.relax_integration.extract_tasks(mod, target, {})
    print(f"[{args.config}] {len(tasks)} tunable tasks "
          f"({args.model} b{batch}, target {target})", flush=True)

    if args.check_only:
        if not (work_dir / "database_tuning_record.json").exists():
            sys.exit(f"no database at {work_dir}")
        db = ms.database.JSONDatabase(work_dir=str(work_dir))
        covered, uncovered = check_coverage(tasks, db)
        print(f"coverage: {covered}/{len(tasks)}")
        sys.exit(0 if not uncovered else 1)

    trials = args.trials_per_task
    n_tasks = len(tasks)
    t0 = time.time()
    database = ms.relax_integration.tune_relax(
        mod=mod, params={}, target=target, work_dir=str(work_dir),
        max_trials_global=n_tasks * trials,
        max_trials_per_task=trials,
        num_trials_per_iter=trials,
        strategy="evolutionary",
        seed=args.seed,
        builder=ms.builder.LocalBuilder(timeout_sec=120),
        space=configs.build_space(args.config),
    )
    wall = time.time() - t0

    covered, uncovered = check_coverage(tasks, database)
    n_records = len(database.get_all_tuning_records())
    print(f"[{args.config}] tuning done in {wall:.0f}s: {n_records} records, "
          f"coverage {covered}/{n_tasks}"
          + (f", UNCOVERED: {uncovered}" if uncovered else ""), flush=True)

    meta = {
        "model": args.model, "batch": batch, "config": args.config,
        "trials_per_task": trials, "seed": args.seed,
        "tvm_version": configs.TVM_VERSION, "target": configs.TVM_TARGET,
        "n_tasks": n_tasks, "n_records": n_records,
        "coverage": covered, "uncovered_tasks": uncovered,
        "wall_s": round(wall, 1),
        "axis": configs.AXIS_DESCRIPTIONS[args.config],
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "tune_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"meta -> {work_dir / 'tune_meta.json'}")


if __name__ == "__main__":
    main()
