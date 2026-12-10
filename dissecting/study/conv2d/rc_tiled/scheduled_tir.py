# from tvm.script import ir as I
# from tvm.script import tir as T

@I.ir_module
class Module:
    @T.prim_func
    def main(X: T.Buffer((1, 32, 32, 32), "float32"), W: T.Buffer((3, 3, 32, 32), "float32"), Y: T.Buffer((1, 32, 32, 32), "float32")):
        # with T.block("root"):
        Padded = T.alloc_buffer((1, 34, 34, 32))
        for n in range(1):
            for h_0 in T.thread_binding(9, thread="blockIdx.y"):
                for w_0 in T.thread_binding(9, thread="blockIdx.x"):
                    for c_0 in T.thread_binding(8, thread="blockIdx.z"):
                        for h_1 in T.thread_binding(4, thread="threadIdx.y"):
                            for w_1 in T.thread_binding(4, thread="threadIdx.x"):
                                for c_1 in T.thread_binding(4, thread="threadIdx.z"):
                                    with T.block("Pad"):
                                        vn = T.axis.spatial(1, n)
                                        vh = T.axis.spatial(34, h_0 * 4 + h_1)
                                        vw = T.axis.spatial(34, w_0 * 4 + w_1)
                                        vc = T.axis.spatial(32, c_0 * 4 + c_1)
                                        T.where(h_0 * 4 + h_1 < 34 and w_0 * 4 + w_1 < 34)
                                        T.reads(X[vn, vh - 1, vw - 1, vc])
                                        T.writes(Padded[vn, vh, vw, vc])
                                        if vh >= 1 and vh < 33 and vw >= 1 and vw < 33:
                                            Padded[vn, vh, vw, vc] = X[vn, vh - 1, vw - 1, vc]
                                        else:
                                            Padded[vn, vh, vw, vc] = T.float32(0.0)
        for n in range(1):
            for h_0 in T.thread_binding(8, thread="blockIdx.y"):
                for w_0 in T.thread_binding(8, thread="blockIdx.x"):
                    for co_0 in T.thread_binding(8, thread="blockIdx.z"):
                        for h_1 in T.thread_binding(4, thread="threadIdx.y"):
                            for w_1 in T.thread_binding(4, thread="threadIdx.x"):
                                for co_1 in T.thread_binding(4, thread="threadIdx.z"):
                                    for rh, rw, rc_0, rc_1 in T.grid(3, 3, 8, 4):
                                        with T.block("Y"):
                                            vn = T.axis.spatial(1, n)
                                            vh = T.axis.spatial(32, h_0 * 4 + h_1)
                                            vw = T.axis.spatial(32, w_0 * 4 + w_1)
                                            vco = T.axis.spatial(32, co_0 * 4 + co_1)
                                            vrh, vrw = T.axis.remap("RR", [rh, rw])
                                            vrc = T.axis.reduce(32, rc_0 * 4 + rc_1)
                                            T.reads(Padded[vn, vh + vrh, vw + vrw, vrc], W[vrh, vrw, vrc, vco])
                                            T.writes(Y[vn, vh, vw, vco])
                                            with T.init():
                                                Y[vn, vh, vw, vco] = T.float32(0.0)
                                            Y[vn, vh, vw, vco] = Y[vn, vh, vw, vco] + Padded[vn, vh + vrh, vw + vrw, vrc] * W[vrh, vrw, vrc, vco]