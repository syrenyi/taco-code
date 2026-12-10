
import argparse
import json
import os
from pathlib import Path

import numpy as np
import tvm
from tvm.script import ir as I

try:
    from tvm.script import tirx as T
except ImportError:
    from tvm.script import tir as T

if hasattr(tvm, "s_tir"):
    Schedule = tvm.s_tir.Schedule
else:
    Schedule = tvm.tir.Schedule

if hasattr(tvm, "tirx") and hasattr(tvm.tirx, "build"):
    build_tir = tvm.tirx.build
else:
    build_tir = tvm.build


def inspect_source_compat(mod, fmt=""):
    if hasattr(mod, "inspect_source"):
        return mod.inspect_source(fmt)
    if hasattr(mod, "get_source"):
        return mod.get_source(fmt=fmt) if fmt else mod.get_source()
    raise RuntimeError("No inspect_source/get_source API found")


def imported_modules_compat(mod):
    if hasattr(mod, "imports"):
        return list(mod.imports)
    if hasattr(mod, "imported_modules"):
        return list(mod.imported_modules)
    return []


def to_device_ndarray(arr, dev):
    if hasattr(tvm, "nd"):
        return tvm.nd.array(arr, device=dev)
    return tvm.runtime.tensor(arr, dev)


M = 128
N = 128
K = 128

BATCH = 1
IH = 32
IW = 32
IC = 32
OC = 32
KH = 3
KW = 3
PAD_H = 1
PAD_W = 1
OH = IH + 2 * PAD_H - KH + 1
OW = IW + 2 * PAD_W - KW + 1


@I.ir_module
class GemmModule:
    @T.prim_func
    def main(
        A: T.Buffer((M, K), "float32"),
        B: T.Buffer((K, N), "float32"),
        C: T.Buffer((M, N), "float32"),
    ):
        T.func_attr({"global_symbol": "main"})
        for i, j, k in T.grid(M, N, K):
            with T.block("C"):
                vi = T.axis.spatial(M, i)
                vj = T.axis.spatial(N, j)
                vk = T.axis.reduce(K, k)
                with T.init():
                    C[vi, vj] = T.float32(0)
                C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]


@I.ir_module
class Conv2dModule:
    @T.prim_func
    def main(
        X: T.Buffer((BATCH, IH, IW, IC), "float32"),
        W: T.Buffer((KH, KW, IC, OC), "float32"),
        Y: T.Buffer((BATCH, OH, OW, OC), "float32"),
    ):
        T.func_attr({"global_symbol": "main"})
        Padded = T.alloc_buffer((BATCH, IH + 2 * PAD_H, IW + 2 * PAD_W, IC), "float32")
        for n, h, w, c in T.grid(BATCH, IH + 2 * PAD_H, IW + 2 * PAD_W, IC):
            with T.block("Pad"):
                vn = T.axis.spatial(BATCH, n)
                vh = T.axis.spatial(IH + 2 * PAD_H, h)
                vw = T.axis.spatial(IW + 2 * PAD_W, w)
                vc = T.axis.spatial(IC, c)
                if (vh >= PAD_H) and (vh < IH + PAD_H) and (vw >= PAD_W) and (vw < IW + PAD_W):
                    Padded[vn, vh, vw, vc] = X[vn, vh - PAD_H, vw - PAD_W, vc]
                else:
                    Padded[vn, vh, vw, vc] = T.float32(0)
        for n, h, w, co, rh, rw, rc in T.grid(BATCH, OH, OW, OC, KH, KW, IC):
            with T.block("Y"):
                vn = T.axis.spatial(BATCH, n)
                vh = T.axis.spatial(OH, h)
                vw = T.axis.spatial(OW, w)
                vco = T.axis.spatial(OC, co)
                vrh = T.axis.reduce(KH, rh)
                vrw = T.axis.reduce(KW, rw)
                vrc = T.axis.reduce(IC, rc)
                with T.init():
                    Y[vn, vh, vw, vco] = T.float32(0)
                Y[vn, vh, vw, vco] = Y[vn, vh, vw, vco] + Padded[vn, vh + vrh, vw + vrw, vrc] * W[vrh, vrw, vrc, vco]


def schedule_gemm_cuda_baseline(mod):
    sch = Schedule(mod)
    block = sch.get_block("C", "main")
    i, j, k = sch.get_loops(block)
    io, ii = sch.split(i, factors=[None, 8])
    jo, ji = sch.split(j, factors=[None, 8])
    sch.reorder(io, jo, ii, ji, k)
    sch.bind(io, "blockIdx.y")
    sch.bind(jo, "blockIdx.x")
    sch.bind(ii, "threadIdx.y")
    sch.bind(ji, "threadIdx.x")
    return sch


def schedule_gemm_cuda_bind_only(mod):
    sch = Schedule(mod)
    block = sch.get_block("C", "main")
    i, j, k = sch.get_loops(block)
    sch.bind(i, "blockIdx.x")
    sch.bind(j, "threadIdx.x")
    return sch


def schedule_gemm_cuda_k_tiled(mod):
    sch = Schedule(mod)
    block = sch.get_block("C", "main")
    i, j, k = sch.get_loops(block)
    io, ii = sch.split(i, factors=[None, 8])
    jo, ji = sch.split(j, factors=[None, 8])
    ko, ki = sch.split(k, factors=[None, 8])
    sch.reorder(io, jo, ko, ii, ji, ki)
    sch.bind(io, "blockIdx.y")
    sch.bind(jo, "blockIdx.x")
    sch.bind(ii, "threadIdx.y")
    sch.bind(ji, "threadIdx.x")
    return sch


def schedule_gemm_cuda_k_tiled_decomp(mod):
    sch = Schedule(mod)
    block = sch.get_block("C", "main")
    i, j, k = sch.get_loops(block)
    io, ii = sch.split(i, factors=[None, 8])
    jo, ji = sch.split(j, factors=[None, 8])
    ko, ki = sch.split(k, factors=[None, 8])
    sch.reorder(io, jo, ko, ii, ji, ki)
    sch.bind(io, "blockIdx.y")
    sch.bind(jo, "blockIdx.x")
    sch.bind(ii, "threadIdx.y")
    sch.bind(ji, "threadIdx.x")
    sch.decompose_reduction(block, ko)
    return sch


def schedule_conv_cuda_baseline(mod):
    sch = Schedule(mod)
    pad = sch.get_block("Pad", "main")
    n, h, w, c = sch.get_loops(pad)
    ho, hi = sch.split(h, factors=[None, 4])
    wo, wi = sch.split(w, factors=[None, 4])
    co, ci = sch.split(c, factors=[None, 4])
    sch.reorder(n, ho, wo, co, hi, wi, ci)
    sch.bind(ho, "blockIdx.y")
    sch.bind(wo, "blockIdx.x")
    sch.bind(co, "blockIdx.z")
    sch.bind(hi, "threadIdx.y")
    sch.bind(wi, "threadIdx.x")
    sch.bind(ci, "threadIdx.z")

    block = sch.get_block("Y", "main")
    n, h, w, co, rh, rw, rc = sch.get_loops(block)
    ho, hi = sch.split(h, factors=[None, 4])
    wo, wi = sch.split(w, factors=[None, 4])
    coo, coi = sch.split(co, factors=[None, 4])
    sch.reorder(n, ho, wo, coo, hi, wi, coi, rh, rw, rc)
    sch.bind(ho, "blockIdx.y")
    sch.bind(wo, "blockIdx.x")
    sch.bind(coo, "blockIdx.z")
    sch.bind(hi, "threadIdx.y")
    sch.bind(wi, "threadIdx.x")
    sch.bind(coi, "threadIdx.z")
    return sch


def schedule_conv_cuda_bind_only(mod):
    sch = Schedule(mod)
    pad = sch.get_block("Pad", "main")
    n, h, w, c = sch.get_loops(pad)
    sch.bind(h, "blockIdx.y")
    sch.bind(w, "blockIdx.x")
    sch.bind(c, "threadIdx.x")

    block = sch.get_block("Y", "main")
    n, h, w, co, rh, rw, rc = sch.get_loops(block)
    sch.bind(h, "blockIdx.y")
    sch.bind(w, "blockIdx.x")
    sch.bind(co, "threadIdx.x")
    return sch


def schedule_conv_cuda_rc_tiled(mod):
    sch = Schedule(mod)
    pad = sch.get_block("Pad", "main")
    n, h, w, c = sch.get_loops(pad)
    ho, hi = sch.split(h, factors=[None, 4])
    wo, wi = sch.split(w, factors=[None, 4])
    co, ci = sch.split(c, factors=[None, 4])
    sch.reorder(n, ho, wo, co, hi, wi, ci)
    sch.bind(ho, "blockIdx.y")
    sch.bind(wo, "blockIdx.x")
    sch.bind(co, "blockIdx.z")
    sch.bind(hi, "threadIdx.y")
    sch.bind(wi, "threadIdx.x")
    sch.bind(ci, "threadIdx.z")

    block = sch.get_block("Y", "main")
    n, h, w, co, rh, rw, rc = sch.get_loops(block)
    ho, hi = sch.split(h, factors=[None, 4])
    wo, wi = sch.split(w, factors=[None, 4])
    coo, coi = sch.split(co, factors=[None, 4])
    rco, rci = sch.split(rc, factors=[None, 4])
    sch.reorder(n, ho, wo, coo, hi, wi, coi, rh, rw, rco, rci)
    sch.bind(ho, "blockIdx.y")
    sch.bind(wo, "blockIdx.x")
    sch.bind(coo, "blockIdx.z")
    sch.bind(hi, "threadIdx.y")
    sch.bind(wi, "threadIdx.x")
    sch.bind(coi, "threadIdx.z")
    return sch


def schedule_conv_cuda_rc_tiled_decomp(mod):
    sch = Schedule(mod)
    pad = sch.get_block("Pad", "main")
    n, h, w, c = sch.get_loops(pad)
    ho, hi = sch.split(h, factors=[None, 4])
    wo, wi = sch.split(w, factors=[None, 4])
    co, ci = sch.split(c, factors=[None, 4])
    sch.reorder(n, ho, wo, co, hi, wi, ci)
    sch.bind(ho, "blockIdx.y")
    sch.bind(wo, "blockIdx.x")
    sch.bind(co, "blockIdx.z")
    sch.bind(hi, "threadIdx.y")
    sch.bind(wi, "threadIdx.x")
    sch.bind(ci, "threadIdx.z")

    block = sch.get_block("Y", "main")
    n, h, w, co, rh, rw, rc = sch.get_loops(block)
    ho, hi = sch.split(h, factors=[None, 4])
    wo, wi = sch.split(w, factors=[None, 4])
    coo, coi = sch.split(co, factors=[None, 4])
    rco, rci = sch.split(rc, factors=[None, 4])
    sch.reorder(n, ho, wo, coo, hi, wi, coi, rh, rw, rco, rci)
    sch.bind(ho, "blockIdx.y")
    sch.bind(wo, "blockIdx.x")
    sch.bind(coo, "blockIdx.z")
    sch.bind(hi, "threadIdx.y")
    sch.bind(wi, "threadIdx.x")
    sch.bind(coi, "threadIdx.z")
    sch.decompose_reduction(block, rco)
    return sch


def build_case(scheduled_mod, target):
    return build_tir(scheduled_mod, target=target)


def dump_build_source(lib, out_dir: Path):
    host_src = ""
    try:
        host_src = inspect_source_compat(lib)
    except Exception:
        host_src = ""
    (out_dir / "host_source.txt").write_text(host_src)

    imported = imported_modules_compat(lib)
    for idx, submod in enumerate(imported):
        try:
            src = inspect_source_compat(submod)
        except Exception:
            try:
                src = inspect_source_compat(submod, "ptx")
            except Exception:
                src = ""
        (out_dir / f"device_source_{idx}.txt").write_text(src)


def dump_schedule_artifacts(name, base_mod, sch, target, out_root: Path):
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "base_tir.py").write_text(base_mod.script())
    (out_dir / "scheduled_tir.py").write_text(sch.mod.script())
    (out_dir / "schedule_trace.py").write_text(str(sch.trace))
    try:
        shown = str(sch)
    except Exception:
        shown = sch.mod.script()
    (out_dir / "schedule_show.txt").write_text(shown)
    lib = build_case(sch.mod, target)
    dump_build_source(lib, out_dir)
    export_path = out_dir / "module.so"
    lib.export_library(str(export_path))
    meta = {"target": str(target), "module_path": str(export_path)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def gemm_ref():
    a = np.random.uniform(-1, 1, size=(M, K)).astype("float32")
    b = np.random.uniform(-1, 1, size=(K, N)).astype("float32")
    c = a @ b
    return a, b, c


def conv2d_nhwc_ref(x, w):
    y = np.zeros((BATCH, OH, OW, OC), dtype="float32")
    xp = np.pad(x, ((0, 0), (PAD_H, PAD_H), (PAD_W, PAD_W), (0, 0)))
    for n in range(BATCH):
        for h in range(OH):
            for ww in range(OW):
                for co in range(OC):
                    acc = 0.0
                    for rh in range(KH):
                        for rw in range(KW):
                            for rc in range(IC):
                                acc += xp[n, h + rh, ww + rw, rc] * w[rh, rw, rc, co]
                    y[n, h, ww, co] = acc
    return y


def conv_ref():
    x = np.random.uniform(-1, 1, size=(BATCH, IH, IW, IC)).astype("float32")
    w = np.random.uniform(-1, 1, size=(KH, KW, IC, OC)).astype("float32")
    y = conv2d_nhwc_ref(x, w)
    return x, w, y


def verify_gemm(lib, dev):
    a, b, c_ref = gemm_ref()
    a_nd = to_device_ndarray(a, dev)
    b_nd = to_device_ndarray(b, dev)
    c_nd = to_device_ndarray(np.zeros((M, N), dtype="float32"), dev)
    lib["main"](a_nd, b_nd, c_nd)
    np.testing.assert_allclose(c_nd.numpy(), c_ref, rtol=1e-3, atol=1e-3)


def verify_conv(lib, dev):
    x, w, y_ref = conv_ref()
    x_nd = to_device_ndarray(x, dev)
    w_nd = to_device_ndarray(w, dev)
    y_nd = to_device_ndarray(np.zeros((BATCH, OH, OW, OC), dtype="float32"), dev)
    lib["main"](x_nd, w_nd, y_nd)
    np.testing.assert_allclose(y_nd.numpy(), y_ref, rtol=1e-3, atol=1e-3)


def make_cases(kind):
    if kind == "gemm":
        return GemmModule, {
            "bind_only": schedule_gemm_cuda_bind_only,
            "baseline": schedule_gemm_cuda_baseline,
            "k_tiled": schedule_gemm_cuda_k_tiled,
            "k_tiled_decomp": schedule_gemm_cuda_k_tiled_decomp,
        }
    if kind == "conv2d":
        return Conv2dModule, {
            "bind_only": schedule_conv_cuda_bind_only,
            "baseline": schedule_conv_cuda_baseline,
            "rc_tiled": schedule_conv_cuda_rc_tiled,
            "rc_tiled_decomp": schedule_conv_cuda_rc_tiled_decomp,
        }
    raise ValueError(kind)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["gemm", "conv2d"], required=True)
    parser.add_argument("--target", default="cuda")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    base_mod, schedulers = make_cases(args.kind)
    out_root = Path(args.out) / args.kind
    out_root.mkdir(parents=True, exist_ok=True)

    target = tvm.target.Target(args.target)

    for name, fn in schedulers.items():
        sch = fn(base_mod)
        dump_schedule_artifacts(name, base_mod, sch, target, out_root)
        if args.verify:
            lib = build_case(sch.mod, target)
            dev = tvm.cuda(0) if "cuda" in str(target) else tvm.cpu(0)
            if args.kind == "gemm":
                verify_gemm(lib, dev)
            else:
                verify_conv(lib, dev)


if __name__ == "__main__":
    main()
