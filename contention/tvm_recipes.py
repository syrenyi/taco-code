#!/usr/bin/env python3
"""TVM recipe registry + 11-model manifest for two-category trace collection.

A recipe bundles every TVM knob that shapes the collected bandwidth trace:

  tune    MetaSchedule profile (strategy / budget / target cores / measure env)
  build   compile target -num-cores and which tuning database profile to apply
  run     runtime TVM_NUM_THREADS (thread-pool size executing the module)

Categories:
  fast    maximize inference speed
  quiet   confusable trace

Usage is normally via tvm_pipeline.py / run_experiment.py --tvm-recipe.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent

# Calibrated collection batches
MODEL_BATCHES = {
    "vgg11": 1, "vgg16": 1, "vgg19": 1,
    "resnet18": 4, "resnet34": 4, "resnet50": 4,
    "alexnet": 32, "googlenet": 12,
    "mobilenet_v2": 1, "shufflenet_v2_x1_0": 3, "squeezenet1_0": 16,
}
DEFAULT_INPUT_SIZE = 224

# Formal collection protocol: 3 victim threads pinned to cores 1-3,
# probe alone on core 0, cores 4-5 idle.
DEFAULT_VICTIM_CORES = "1-3"
DEFAULT_VICTIM_THREADS = 3

# Baseline tuning profile for the "fast" category
FAST_TUNE = {
    "strategy": "evolutionary",
    "trials_global": 4000,
    "trials_per_task": 200,
    "num_cores": 3,            # target -num-cores while tuning
    "tune_time_threads": 3,    # TVM_NUM_THREADS during LocalRunner measurement
    "builder_timeout_s": 120,
    "seed": 0,
}

# Per-model budget exceptions
TRIALS_PER_TASK_OVERRIDES = {
    "mobilenet_v2": 100,
}

RECIPES = {
    "fast": {
        "category": "fast",
        "db_profile": "fast",
        "tune": dict(FAST_TUNE),
        "target_cores": 3,
        "runtime_threads": 3,
        "env": {"TVM_EXCLUDE_WORKER0": "0"},
    },
    "quiet": {
        "category": "quiet",
        "db_profile": "fast",
        "tune": None,
        "target_cores": 3,
        "runtime_threads": 1,
    },
}


def tune_work_dir(model, batch, profile):
    """Default work_dir for a (model, batch, db_profile) tuning database."""
    return HERE / "output" / "tvm_tune" / f"{model}_b{batch}_{profile}"


def profile_owners(recipes):
    """db_profile -> name of the recipe that tunes it (first with tune!=None).

    Recipes like `quiet` reuse another profile's database; the owner is what
    tvm_pipeline's tune stage actually invokes.
    """
    owners = {}
    for name in recipes:
        tune = RECIPES[name]["tune"]
        if tune is not None:
            owners.setdefault(RECIPES[name]["db_profile"], name)
    return owners
