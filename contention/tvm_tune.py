#!/usr/bin/env python3
"""MetaSchedule tuning for a torchvision model on this box's CPU (Jetson Orin
NX, cortex-a78ae). Produces a JSON database work_dir that tvm_victim.py
consumes via --tvm-db / --recipe; re-running with the same work_dir resumes
(accumulates) tuning.

Two ways to drive it:

  --recipe fast   recipe-defined profile
  explicit flags  legacy/feasibility mode (no recipe)

trials_global is auto-scaled up to n_tasks * trials_per_task when not set
explicitly (the TaskScheduler hands out budget in order; an undersized global
budget leaves late heavy tasks at 0 trials).

Usage:
    conda run -n dnnmc3 python contention/tvm_tune.py --model vgg16 --recipe fast
    conda run -n dnnmc3 python contention/tvm_tune.py --model vgg16 --batch-size 1"""

import argparse
import time
from pathlib import Path

from tvm_recipes import RECIPES, tune_work_dir
from tvm_victim import MODELS, export_relax_module

HERE = Path(__file__).resolve().parent


def check_coverage(tasks, database, target, min_records=1):
    """Per-task record counts -> (tasks with >=min_records, [name(count), ...]).

    min_records=1 means "has any tuned schedule" (post-tune sanity); higher
    values let tvm_pipeline decide whether a budget escalation is needed.
    """
    covered, uncovered = 0, []
    for t in tasks:
        workload = database.commit_workload(t.mod)
        n = len(database.get_top_k(workload, max(min_records, 1)))
        if n >= min_records:
            covered += 1
        else:
            uncovered.append(f"{t.task_name}({n})")
    return covered, uncovered


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="default: the calibrated batch from tvm_recipes "
                         "(recipe mode) or 1 (legacy mode)")
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--recipe", default=None, choices=sorted(RECIPES),
                    help="tuning profile from tvm_recipes.py; recipes with "
                         "tune=None (e.g. quiet) are invalid here")
    ap.add_argument("--trials-global", type=int, default=None)
    ap.add_argument("--trials-per-task", type=int, default=None,
                    help="budget note: tasks are tuned in scheduler order and "
                         "each consumes up to this many trials, so full "
                         "coverage needs trials-global >= n_tasks * "
                         "trials-per-task (vgg16 b1: 19 tasks x 64 = 1216; "
                         "with 300 only the first 5 tasks got any records)")
    ap.add_argument("--num-cores", type=int, default=None,
                    help="target -num-cores during tuning (schedule-rule "
                         "parallelism); defaults: 3 (recipe) / 6 (legacy)")
    ap.add_argument("--strategy", default=None,
                    choices=["replay-trace", "evolutionary"])
    ap.add_argument("--work-dir", default=None,
                    help="default: output/tvm_tune/<model>_b<batch>_<profile> "
                         "(recipe) or output/tvm_tune/<model>_b<batch> (legacy)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--check-only", action="store_true",
                    help="load the existing database, report per-task coverage, "
                         "exit 0 only if every task has a tuned schedule "
                         "(used by tvm_pipeline's skip logic)")
    args = ap.parse_args()

    from tvm_recipes import MODEL_BATCHES
    if args.recipe is not None:
        tune_cfg = RECIPES[args.recipe]["tune"]
        if tune_cfg is None:
            ap.error(f"recipe '{args.recipe}' has no tuning profile "
                     f"(it reuses another recipe's database)")
    else:
        tune_cfg = {}
    if args.batch_size is None:
        args.batch_size = (MODEL_BATCHES.get(args.model, 1)
                           if args.recipe else 1)

    get = lambda key, fallback: (vars(args)[key] if vars(args)[key] is not None
                                 else tune_cfg.get(key, fallback))
    from tvm_recipes import TRIALS_PER_TASK_OVERRIDES
    trials_global = get("trials_global", None)
    if args.trials_per_task is not None:
        trials_per_task = args.trials_per_task
    elif args.recipe:
        trials_per_task = TRIALS_PER_TASK_OVERRIDES.get(
            args.model, tune_cfg.get("trials_per_task", 200))
    else:
        trials_per_task = 64
    num_cores = get("num_cores", 6 if not args.recipe else 3)
    strategy = get("strategy", "replay-trace" if not args.recipe else "evolutionary")
    seed = get("seed", 0)

    work_dir = args.work_dir or (
        str(tune_work_dir(args.model, args.batch_size,
                          RECIPES[args.recipe]["db_profile"]))
        if args.recipe else
        str(HERE / "output" / "tvm_tune" / f"{args.model}_b{args.batch_size}"))

    # LocalRunner measures in-process: the thread pool sized here is the
    # measurement environment, so keep it equal to the recipe's runtime
    # threads (deployment environment). Must be set before importing tvm.
    # Recipe env vars (e.g. TVM_EXCLUDE_WORKER0) apply here too - the tuner
    # must measure under the same runtime configuration it tunes for.
    tune_time_threads = tune_cfg.get("tune_time_threads", num_cores)
    import os
    os.environ.setdefault("TVM_NUM_THREADS", str(tune_time_threads))
    for k, v in (RECIPES[args.recipe].get("env", {}).items()
                 if args.recipe else []):
        os.environ.setdefault(k, v)

    from tvm import meta_schedule as ms
    from tvm.target import Target

    target = Target(f"llvm -mcpu=cortex-a78ae -num-cores={num_cores}")

    mod, _, _ = export_relax_module(args.model, args.batch_size, args.input_size)

    tasks = ms.relax_integration.extract_tasks(mod, target, {})
    print(f"{len(tasks)} tunable tasks (target {target}, "
          f"TVM_NUM_THREADS={tune_time_threads}):", flush=True)
    for t in tasks:
        print(f"  task: {t.task_name}  weight: {t.weight}", flush=True)

    if args.check_only:
        import sys
        from pathlib import Path as P
        if not (P(work_dir) / "database_tuning_record.json").exists():
            print(f"database not found: {work_dir}")
            sys.exit(1)
        database = ms.database.JSONDatabase(work_dir=work_dir)
        # >=N only when the budget was explicitly requested (escalation
        # intent); plain skip decisions use "has any tuned schedule" because
        # design-space dedup keeps many tasks below the nominal cap forever.
        min_rec = trials_per_task if args.trials_per_task is not None else 1
        covered, uncovered = check_coverage(tasks, database, target,
                                            min_records=min_rec)
        print(f"task coverage (>= {min_rec} records/task): "
              f"{covered}/{len(tasks)} in {work_dir}", flush=True)
        sys.exit(0 if not uncovered else 1)

    if trials_global is None:
        trials_global = 1300 if not args.recipe else 2000
    need = len(tasks) * trials_per_task
    if trials_global < need:
        print(f"auto-scaling trials_global {trials_global} -> {need} "
              f"({len(tasks)} tasks x {trials_per_task}) for full coverage",
              flush=True)
        trials_global = need

    builder, runner = "local", "local"
    if args.recipe:
        if "builder_timeout_s" in tune_cfg:
            builder = ms.builder.LocalBuilder(
                timeout_sec=tune_cfg["builder_timeout_s"])
        if tune_cfg.get("cache_flush"):
            runner = ms.runner.LocalRunner(
                evaluator_config=ms.runner.EvaluatorConfig(
                    enable_cpu_cache_flush=True))

    t0 = time.time()
    database = ms.relax_integration.tune_relax(
        mod=mod,
        params={},
        target=target,
        work_dir=work_dir,
        max_trials_global=trials_global,
        max_trials_per_task=trials_per_task,
        num_trials_per_iter=trials_per_task,
        strategy=strategy,
        seed=seed,
        **({"builder": builder} if builder != "local" else {}),
        **({"runner": runner} if runner != "local" else {}),
    )
    print(f"tuning done in {time.time() - t0:.0f} s -> {work_dir}", flush=True)
    n_records = len(database.get_all_tuning_records())
    print(f"{n_records} tuning records in database", flush=True)

    covered, uncovered = check_coverage(tasks, database, target)
    print(f"task coverage: {covered}/{len(tasks)} have a tuned schedule", flush=True)
    if uncovered:
        print(f"⚠ {len(uncovered)} tasks fall back to the default schedule: "
              f"{', '.join(uncovered)}", flush=True)


if __name__ == "__main__":
    main()
