# from tvm import tir
def apply_trace(sch: tir.Schedule) -> None:
  b0 = sch.get_block(name="C", func_name="main")
  l1, l2, l3 = sch.get_loops(block=b0)
  l4, l5 = sch.split(loop=l1, factors=[None, 8], preserve_unit_iters=True, disable_predication=False)
  l6, l7 = sch.split(loop=l2, factors=[None, 8], preserve_unit_iters=True, disable_predication=False)
  l8, l9 = sch.split(loop=l3, factors=[None, 8], preserve_unit_iters=True, disable_predication=False)
  sch.reorder(l4, l6, l8, l5, l7, l9)
  sch.bind(loop=l4, thread_axis="blockIdx.y")
  sch.bind(loop=l6, thread_axis="blockIdx.x")
  sch.bind(loop=l5, thread_axis="threadIdx.y")
  sch.bind(loop=l7, thread_axis="threadIdx.x")
  b10 = sch.decompose_reduction(block=b0, loop=l8)