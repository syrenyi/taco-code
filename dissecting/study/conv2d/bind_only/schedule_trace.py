# from tvm import tir
def apply_trace(sch: tir.Schedule) -> None:
  b0 = sch.get_block(name="Pad", func_name="main")
  l1, l2, l3, l4 = sch.get_loops(block=b0)
  sch.bind(loop=l2, thread_axis="blockIdx.y")
  sch.bind(loop=l3, thread_axis="blockIdx.x")
  sch.bind(loop=l4, thread_axis="threadIdx.x")
  b5 = sch.get_block(name="Y", func_name="main")
  l6, l7, l8, l9, l10, l11, l12 = sch.get_loops(block=b5)
  sch.bind(loop=l7, thread_axis="blockIdx.y")
  sch.bind(loop=l8, thread_axis="blockIdx.x")
  sch.bind(loop=l9, thread_axis="threadIdx.x")