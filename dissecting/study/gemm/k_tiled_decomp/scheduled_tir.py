# from tvm.script import ir as I
# from tvm.script import tir as T

@I.ir_module
class Module:
    @T.prim_func
    def main(A: T.Buffer((128, 128), "float32"), B: T.Buffer((128, 128), "float32"), C: T.Buffer((128, 128), "float32")):
        # with T.block("root"):
        for i_0 in T.thread_binding(16, thread="blockIdx.y"):
            for j_0 in T.thread_binding(16, thread="blockIdx.x"):
                for i_1_init in T.thread_binding(8, thread="threadIdx.y"):
                    for j_1_init in T.thread_binding(8, thread="threadIdx.x"):
                        with T.block("C_init"):
                            vi = T.axis.spatial(128, i_0 * 8 + i_1_init)
                            vj = T.axis.spatial(128, j_0 * 8 + j_1_init)
                            T.reads()
                            T.writes(C[vi, vj])
                            C[vi, vj] = T.float32(0.0)
                for k_0 in range(16):
                    for i_1 in T.thread_binding(8, thread="threadIdx.y"):
                        for j_1 in T.thread_binding(8, thread="threadIdx.x"):
                            for k_1 in range(8):
                                with T.block("C_update"):
                                    vi = T.axis.spatial(128, i_0 * 8 + i_1)
                                    vj = T.axis.spatial(128, j_0 * 8 + j_1)
                                    vk = T.axis.reduce(128, k_0 * 8 + k_1)
                                    T.reads(C[vi, vj], A[vi, vk], B[vk, vj])
                                    T.writes(C[vi, vj])
                                    C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]