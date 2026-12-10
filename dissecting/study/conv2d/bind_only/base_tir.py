# from tvm.script import ir as I
# from tvm.script import tir as T

@I.ir_module
class Module:
    @T.prim_func
    def main(X: T.Buffer((1, 32, 32, 32), "float32"), W: T.Buffer((3, 3, 32, 32), "float32"), Y: T.Buffer((1, 32, 32, 32), "float32")):
        # with T.block("root"):
        Padded = T.alloc_buffer((1, 34, 34, 32))
        for n, h, w, c in T.grid(1, 34, 34, 32):
            with T.block("Pad"):
                vn, vh, vw, vc = T.axis.remap("SSSS", [n, h, w, c])
                T.reads(X[vn, vh - 1, vw - 1, vc])
                T.writes(Padded[vn, vh, vw, vc])
                if vh >= 1 and vh < 33 and vw >= 1 and vw < 33:
                    Padded[vn, vh, vw, vc] = X[vn, vh - 1, vw - 1, vc]
                else:
                    Padded[vn, vh, vw, vc] = T.float32(0.0)
        for n, h, w, co, rh, rw, rc in T.grid(1, 32, 32, 32, 3, 3, 32):
            with T.block("Y"):
                vn, vh, vw, vco, vrh, vrw, vrc = T.axis.remap("SSSSRRR", [n, h, w, co, rh, rw, rc])
                T.reads(Padded[vn, vh + vrh, vw + vrw, vrc], W[vrh, vrw, vrc, vco])
                T.writes(Y[vn, vh, vw, vco])
                with T.init():
                    Y[vn, vh, vw, vco] = T.float32(0.0)
                Y[vn, vh, vw, vco] = Y[vn, vh, vw, vco] + Padded[vn, vh + vrh, vw + vrw, vrc] * W[vrh, vrw, vrc, vco]