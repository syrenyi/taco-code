# From Dissection to Defense: Quantifying Shared-Memory Side-Channels in Deep Learning Compilers

A toolkit for measuring shared-memory side-channel leakage of compiled DNN inference on edge SoCs.

## Purpose

On edge SoCs the CPU, GPU and NPU share one off-chip DRAM. Compiler optimizations such as fusion, tiling, scheduling and memory planning are designed for performance, but they also reshape the DRAM read/write traffic that a co-located, unprivileged process can observe. The same operator can therefore leave very different traces depending on how it was compiled.

<img src="assets/threat_model.png" alt="Threat model" width="620">

*Threat model: a co-located CPU spy infers model information from the DRAM contention traces of a compiled DNN.*

<img src="assets/cross_framework_gemm.png" alt="The same GEMM operator under PyTorch, TensorRT and TVM" width="800">

*The same GEMM operator leaves three different DRAM read/write traces under PyTorch, TensorRT and TVM.*

- **Measure** — collect and compare DRAM traces of operators and networks under PyTorch, `torch.compile`, TensorRT and TVM, down to hand-written TensorIR schedules.
- **Score** — rate a compilation configuration by how distinguishable its operator traces are, without running an attack.
- **Select** — use the score as a lightweight criterion for choosing configurations that make operator sequences harder to recover within a latency budget.

<img src="assets/cvs_guided_pipeline.png" alt="CVS-guided compilation pipeline" width="800">

*Selecting by CVS: a cost model shortlists candidates by predicted score; each is compiled and latency-validated on hardware, and the best feasible one is kept.*

## Method

Under a configuration $C$, each operator $i$ is represented by a two-channel series of DRAM read/write bandwidth (smoothed and z-score normalized). For every operator pair $(T_i, T_j)$:

- $D_{\text{morph}}$: dependent multi-dimensional DTW with a shared warping path and a Sakoe–Chiba band, normalized by path length — global morphology;
- $D_{\text{feat}}$: Mahalanobis distance between 6 statistical features (peak density, average prominence and burstiness of each channel) — local salient structure;
- $D_{\text{total}} = \alpha\,\hat{D}_{\text{morph}} + (1-\alpha)\,\hat{D}_{\text{feat}}$ after min–max normalization, with $\alpha = 0.6$.

$$
\mathbb{D}_C=\{D_{\text{total}}(T_i,T_j)\mid 1\le i<j\le N\},\qquad
\mathrm{CVS}(C)=\mathrm{Var}(\mathbb{D}_C)+\lambda\cdot\mathrm{Mean}(\mathbb{D}_C),\quad \lambda=0.4
$$

A lower CVS means operator traces are more similar on average and more uniformly confused, leaving an attacker fewer landmarks to align and segment. In our experiments CVS closely tracked the error rate of operator-sequence recovery from such traces, which is what allows configurations to be selected by CVS instead of by attacking every candidate.

<img src="assets/cvs_aer_correlation.png" alt="CVS versus operator-sequence recovery error rate" width="400">

*CVS versus operator-sequence recovery error rate across compilation strategies: a lower score means a less accurate attack.*

## Getting started

The toolkit targets an NVIDIA Jetson Orin NX 8 GB (Jetson Linux) with Nsight Systems at `/usr/local/bin/nsys`; SoC-metric profiling needs root.

```bash
conda create -n yourenv python=3.10 -y && conda activate yourenv
pip install -r requirements.txt            # torch 2.8.0, torchvision 0.23.0, torch_tensorrt, dtaidistance, xgboost, ...
# TVM v0.23.dev0 is built from source (LLVM 19.x):
git clone https://github.com/apache/tvm --recursive && cd tvm && mkdir build
cp cmake/config.cmake build                # enable USE_CUDA and USE_LLVM
cmake .. && make -j && pip install -e python && cd ..
# spy probe used by contention/ and ablation/
cmake -S contention/probe -B contention/probe/build && cmake --build contention/probe/build
```

## Usage

**DRAM trace collection**

```bash
python src/kernel/tensorrt/compile_all_trt.py                      # prebuild TensorRT engines → compiled/opt3
sudo "$(which python)" run_profiling.py --tensorrt-opt-tag opt3    # operators → reports/

python src/network/tensorrt/compile_all_tensorrt.py
python src/network/tvm/compile_all_tvm.py --pass tvm_all
sudo "$(which python)" network_profiling.py --backends pytorch tensorrt tvm --pass-name tvm_all   # networks → net-reports/
python network_profiling.py --task latency --backends pytorch tensorrt tvm --pass-name tvm_all    # → network_latency.csv
```

TVM operator kernels are built with `src/kernel/tvm/compile_all_tvm.py`; `run_profiling.py` profiles them once their artifact directory is registered in `TVM_PASS_ARTIFACTS`.

**CVS computation**

```bash
cd example_code    # reports of each configuration in data/nsys_rep/reports_<config>/; config.json required
python process_step1_nsys_to_sqlite.py && python process_step2_sqlite_to_csv.py && python process_step3_merge_csv.py
python process_step4_show.py      # per-operator trace comparison → analysis_output/figures/
python process_step5_post.py      # features, pairwise distances, CVS → analysis_output/framework_cvs_scores.csv
```

<details>
<summary>Minimal config.json</summary>

```json
{
  "nsys_executable_path": "/usr/local/bin/nsys",
  "max_workers": 4,
  "nsys_rep_directories": ["reports_pytorch", "reports_tensorrt"],
  "sqlite_directories": ["reports_pytorch", "reports_tensorrt"],
  "csv_directories": ["reports_pytorch", "reports_tensorrt"],
  "tables_of_interest": {
    "SOC_METRICS": ["rawTimestamp", "metricId", "value"],
    "NVTX_EVENTS": ["text", "start", "end"],
    "TARGET_INFO_SOC_METRICS": ["metricId", "metricName"]
  }
}
```

</details>

$\alpha$, $\lambda$ and the DTW window are set in the `CONFIG` dict of `process_step5_post.py`.

**CPU spy probe**

The probe streams an 8 MB buffer on core 0 and logs its achievable bandwidth while the victim (PyTorch or TVM/LLVM, 3 threads on cores 1–3) runs inference.

```bash
sudo bash contention/setup_system.sh                          # lock clocks with jetson_clocks
python contention/run_experiment.py --model vgg16 --runs 5
python contention/analyze_trace.py contention/output/<run>
python contention/tvm_pipeline.py --models all --recipes fast,quiet --stage all
python contention/prepare_sca_data.py                         # train/val/test sets for an attack model
```

`collect_pytorch_trace.py` and `collect_tvm_trace.py` record larger trace sets (200 rounds per model). `prepare_sca_data.py` needs operator-sequence labels in `contention/output/labels/<Network>_layer.txt`.

**Compiler-level ablation**

Eight configurations: `pytorch`, `tvmfull`, and TVM without graph fusion, multi-level tiling, data reuse, auto-inlining, parallelization/vectorization/unrolling or tuned schedules.

```bash
cd ablation
python tune_ablation.py --model resnet34 --config tvmfull     # one tuning database per config
python build_stage.py --model resnet34 --all
sudo PYTHON="$(which python)" bash collect.sh --model resnet34 # DRAM traces (nsys)
bash collect_probe.sh --model resnet34                        # spy-probe traces
python process_step1_sqlite.py && python process_step2_csv.py && python process_step3_merge_csv.py
python cvs_ablation.py --sample run                           # CVS per configuration
```

The processing steps need an `ablation/config.json` with the same directory keys as above. `show_ablation.py`, `summarize.py` and `probe_analyze.py` produce the trace figures and summary tables.

**Memory overhead**

```bash
sudo "$(which python)" mem_overhead/run_exp1_nsys_gpu.py --phase all   # nsys trace collection
python mem_overhead/run_exp2_probe.py                               # spy-probe collection
python mem_overhead/run_exp3_tune.py                                # MetaSchedule search
python mem_overhead/run_exp4_compile.py                             # .so compilation
python mem_overhead/summarize.py                                    # → mem_overhead/results/summary.{md,csv}
```

## License

MIT (see [LICENSE](LICENSE)). The probe in `contention/probe/` is adapted from MC3's standalone receiver.
