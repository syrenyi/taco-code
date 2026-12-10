#!/usr/bin/env python3
"""Ablation experiment configuration registry (档位/模型/target/space).

8 configurations (single-word labels, used as file prefixes + NVTX names +
reports_{label} directories; single-word keeps the reference pipeline's
"first-underscore-split" framework/operator parsing working unchanged):

  pytorch        baseline: torchvision CPU eager, no TVM
  tvmfull        TVM relax, default fusion pipeline, full search space
  tvmnofusion    same, but FuseOps(fuse_opt_level=0) before task extraction
  tvmnotiling    full space minus MultiLevelTiling
  tvmnocache     MultiLevelTiling with reuse_read/reuse_write disabled
  tvmnoinline    full space minus AutoInline
  tvmnopvu       full space minus ParallelizeVectorizeUnroll
  tvmnokernelsel compiled without a tuning database (default schedules)
  
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent

# --- models ---------------------------------------------------------------
MODEL_BATCHES = {           # contention-calibrated batches (probe protocol)
    "resnet34": 1,
    "vgg19": 1,             # interface: enable via ACTIVE_MODELS
    "mobilenet_v2": 1,      # interface: enable via ACTIVE_MODELS
}
ACTIVE_MODELS = ["resnet34"]
INPUT_SIZE = 224

# --- execution environment -------------------------------------------------
DEVICE = "cpu"
VICTIM_CPUS = {1, 2, 3}     # probe-era protocol: cores 1-3 for the victim
RUNTIME_THREADS = 3
TVM_TARGET = "llvm -mcpu=cortex-a78ae -num-cores=3"
# recorded for the report (指导文档最小执行要求)
TVM_VERSION = "0.23.dev0 (bda2ec709)"

# --- configuration labels --------------------------------------------------
CONFIG_LABELS = [
    "pytorch", "tvmfull", "tvmnofusion", "tvmnotiling",
    "tvmnocache", "tvmnoinline", "tvmnopvu", "tvmnokernelsel",
]

PANEL_LABELS = {            # for figures, in canonical comparison order
    "pytorch": "(a) PyTorch",
    "tvmfull": "(b) TVM full",
    "tvmnofusion": "(c) no op-fusion",
    "tvmnotiling": "(d) no loop-tiling",
    "tvmnocache": "(e) no mem-reuse",
    "tvmnoinline": "(f) no inline",
    "tvmnopvu": "(g) no par/vec/unroll",
    "tvmnokernelsel": "(h) no kernel-sel",
}

AXIS_DESCRIPTIONS = {
    "pytorch": "torchvision CPU eager baseline",
    "tvmfull": "relax zero pipeline + full MetaSchedule space",
    "tvmnofusion": "FuseOps(fuse_opt_level=0) before task extraction",
    "tvmnotiling": "MultiLevelTiling rule dropped",
    "tvmnocache": "MultiLevelTiling reuse_read/reuse_write = None",
    "tvmnoinline": "AutoInline rule dropped",
    "tvmnopvu": "ParallelizeVectorizeUnroll rule dropped",
    "tvmnokernelsel": "compiled without tuning DB (default schedules)",
}

ENGINE = {c: ("pytorch" if c == "pytorch" else "tvm") for c in CONFIG_LABELS}
NEEDS_TUNING = [c for c in CONFIG_LABELS
                if ENGINE[c] == "tvm" and c != "tvmnokernelsel"]

# --- MetaSchedule space construction ---------------------------------------

def full_rules():
    from tvm.meta_schedule.schedule_rule import (
        AutoInline, InlineConstantScalars, MultiLevelTiling,
        ParallelizeVectorizeUnroll, RandomComputeLocation, ReuseType)
    return [
        InlineConstantScalars(),
        AutoInline(False, True, True, True, True, True, ["tir.exp"]),
        MultiLevelTiling(
            "SSRSRS", max_innermost_factor=64,
            reuse_write=ReuseType("may", [1, 2], "global")),
        ParallelizeVectorizeUnroll(16, 64, [0, 16, 64, 512], True),
        RandomComputeLocation(),
    ]


def full_postprocs():
    from tvm.meta_schedule.postproc import (
        DisallowDynamicLoop, RewriteParallelVectorizeUnroll,
        RewriteReductionBlock, RewriteLayout)
    return [DisallowDynamicLoop(), RewriteParallelVectorizeUnroll(),
            RewriteReductionBlock(), RewriteLayout()]


def full_mutators():
    from tvm.meta_schedule.mutator import MutateTileSize, MutateUnroll
    return {MutateTileSize(): 0.85, MutateUnroll(): 0.15}


def build_space(label):
    """PostOrderApply search space for a TVM config label."""
    from tvm.meta_schedule.schedule_rule import MultiLevelTiling
    from tvm.meta_schedule.space_generator import PostOrderApply

    rules = full_rules()
    postprocs = full_postprocs()
    muts = full_mutators()

    if label in ("tvmfull", "tvmnofusion", "tvmnokernelsel"):
        pass
    elif label == "tvmnotiling":
        rules = [r for r in rules if not isinstance(r, MultiLevelTiling)]
    elif label == "tvmnocache":
        from tvm.meta_schedule.schedule_rule import AutoInline, \
            InlineConstantScalars, ParallelizeVectorizeUnroll, \
            RandomComputeLocation
        rules = [
            InlineConstantScalars(),
            AutoInline(False, True, True, True, True, True, ["tir.exp"]),
            MultiLevelTiling("SSRSRS", max_innermost_factor=64,
                             reuse_read=None, reuse_write=None),
            ParallelizeVectorizeUnroll(16, 64, [0, 16, 64, 512], True),
            RandomComputeLocation(),
        ]
    elif label == "tvmnoinline":
        from tvm.meta_schedule.schedule_rule import AutoInline
        rules = [r for r in rules if not isinstance(r, AutoInline)]
    elif label == "tvmnopvu":
        from tvm.meta_schedule.postproc import (
            DisallowDynamicLoop, RewriteReductionBlock, RewriteLayout)
        from tvm.meta_schedule.schedule_rule import (
            ParallelizeVectorizeUnroll)
        from tvm.meta_schedule.schedule_rule import AutoInline, \
            InlineConstantScalars, MultiLevelTiling, RandomComputeLocation
        rules = [r for r in rules
                 if not isinstance(r, ParallelizeVectorizeUnroll)]
        postprocs = [DisallowDynamicLoop(), RewriteReductionBlock(),
                     RewriteLayout()]
    else:
        raise KeyError(label)
    return PostOrderApply(sch_rules=rules, postprocs=postprocs,
                          mutator_probs=muts)


def export_module(model, batch, input_size, fusion=True):
    """torchvision model -> preprocessed relax IRModule.

    fusion=True  : relax "zero" pipeline (LegalizeOps -> Annotate ->
                   FoldConstant -> FuseOps -> FuseTIR) = the project default
                   (contention/tvm_victim.export_relax_module).
    fusion=False : same pipeline with FuseOps(fuse_opt_level=0), i.e. the
                   tvmnofusion preprocessing (validated: resnet34 b1 gives
                   29 fused tasks vs 30 unfused).
    """
    import torch
    import torchvision
    from torch.export import export as torch_export
    from tvm import relax
    from tvm.relax.frontend.torch import from_exported_program

    torch_model = getattr(torchvision.models, model)(weights=None).eval()
    example = torch.randn(batch, 3, input_size, input_size,
                          dtype=torch.float32)
    raw = from_exported_program(torch_export(torch_model, args=(example,)))
    if fusion:
        return relax.get_pipeline("zero")(raw), torch_model, example
    from tvm.relax.transform import (LegalizeOps, AnnotateTIROpPattern,
                                     FoldConstant, FuseOps, FuseTIR)
    return (FuseTIR()(FoldConstant()(FuseOps(fuse_opt_level=0)(
        AnnotateTIROpPattern()(LegalizeOps()(raw))))), torch_model, example)


# --- paths -----------------------------------------------------------------
def tune_dir(model, label):
    return HERE / "data" / "tune" / f"{model}_{label}"


def kernel_so(label, model):
    return HERE / "data" / "kernels" / f"{label}_{model}.so"


def nsys_rep_dir(label):
    return HERE / "data" / "nsys_rep" / f"reports_{label}"


def timing_json(label, model):
    return HERE / "data" / "timing" / f"{label}_{model}.json"
