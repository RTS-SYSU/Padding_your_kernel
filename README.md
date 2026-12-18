<p align="center">
  <img src="web/mark.svg" width="76" height="76" alt="Padding Your Kernel">
</p>
<h1 align="center">Padding Your Kernel</h1>
<p align="center">
  <a href="https://github.com/RTS-SYSU"><img alt="RTS SYSU" src="https://img.shields.io/badge/RTS-SYSU-006B54"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-316998?logo=python&amp;logoColor=white"></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img alt="NVIDIA CUDA" src="https://img.shields.io/badge/NVIDIA-CUDA-557D12?logo=nvidia&amp;logoColor=white"></a>
  <a href="docs/tool.md"><img alt="44 kernel stages" src="https://img.shields.io/badge/Kernel_stages-44-234C8C"></a>
</p>
<p align="center">
  <a href="README.md">English</a> &nbsp; | &nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

**Padding Your Kernel** recommends how many elements to add to each matrix row for a given CUDA kernel and launch. You can then compare the recommended layout with unpadded rows on your own GPU, inspect hardware counters and export the run as JSON.

## Quick start

With Python 3.10 or newer, you can calculate padding **without a GPU, third-party packages or benchmark downloads**.

```bash
git clone https://github.com/RTS-SYSU/Padding_your_kernel.git
cd Padding_your_kernel
python web/serve.py
```

Open [the local workbench](http://127.0.0.1:8765/). The interface is in Chinese. For a first example, choose **MVT**, keep the default 4096 × 4096 matrix, grid 16 and block 256, and click **计算补量**. The result is **64 elements per row**. The pre-run estimate is **未定** (unresolved). All seven access metrics tie with pad0, and the lower address concentration alone gives no timing direction.

| Control | What it does |
| --- | --- |
| **计算补量** | Shows the padding. Only positive padding gets a conditional estimate relative to pad0 (加速 for faster, 减速 for slower, 未定 for unresolved). `0` keeps the original layout. `不适用` means the stage has no adjustable row stride. |
| **启动真机实验** | Keeps the pre-run estimate visible, checks GPU results and shows a separate measured speedup for different layouts. The report covers memory requests, cache reuse, execution stalls and DRAM traffic. |
| **仅采硬件计数** | Checks outputs and shows coverage of all 33 fields, pass counts and analysis limits for each launch. Skips paired timing. |
| **下载实验记录** | Saves the configuration, output checks, measurements and counters. The server retains the last eight jobs in memory and stores raw counter records on disk. |

Open **四层解释条件** to set optional assumptions. **计算补量** now shows the four static explanations and lets you download them as JSON. With qualified counter captures, the report also bounds target read misses, scheduler stalls and L2 service costs separately for each capture order. These conditions never change the recommendation.

After installing the CLI, try the [example conditions](docs/mvt-conditions.json) with this small offline case.

```bash
padding-your-kernel analyze MVT --rows 512 --width 512 --block 256 --conditions docs/mvt-conditions.json
```

To analyze a different layout of cache sets, choose **自定义取模** or pass `{"mapping":{"indexing":"modulo","groups":128,"ways":8,"line_bytes":64}}`. The group is the cache line number modulo the number of sets. Line sizes must be positive multiples of 32 bytes. This changes the layer 2 analysis only.

The example assumes a four-way L1 cache with 256 sets, 128-byte lines and relative XOR indexing within aligned 256 MiB windows and a cold, 34-entry fully associative translation domain per block. Each window spans 4 KiB. These assumptions are explicit and device dependent. To count virtual windows alone, keep only `{"translation":{"window_bytes":4096}}` in the conditions file. See the [four-layer guide](docs/layers.md) for evidence requirements and the JSON fields.

## Run on your GPU

**Download the benchmark suite you need.** Benchmark source files and input data are excluded from this repository and the Python package. Open the linked revision, choose **Code → Download ZIP**, then extract and rename its top-level folder as shown below.

| Download | Stages | Folder under `dataset/` |
| --- | ---: | --- |
| [PolyBench/GPU 1.0](https://github.com/sgrauerg/polybenchGpu/tree/5584aaa7d0be810ff5eb0b61c49fb64ecc81ba4c) | 21, including MVT and GEMM | `PolyBench-GPU-1.0` |
| [Rodinia 3.1](https://github.com/HPC-FAIR/rodinia_3.1/tree/366b283456506ef2fe2c2b7dc5e83e941ffc5524) | 23, including hotspot and pathfinder | `Rodinia-3.1` |

Place `dataset/` in the repository root or alongside the checkout. For another location, set `$env:PYK_DATASET_DIR = 'D:\dataset'` in PowerShell before starting the server. Keep both CUDA subtrees of PolyBench/GPU. ATAX and MVT use the nested one.

```text
dataset/
├── PolyBench-GPU-1.0/
│   ├── CUDA/
│   └── polybenchCodesCudaOpenClHMPPOpenAcc/CUDA/
└── Rodinia-3.1/
    ├── cuda/
    └── data/myocyte/
```

Check a single stage or both suites from the repository root. Neither command starts CUDA.

```powershell
python web/serve.py --check-data MVT
python web/serve.py --check-data
```

| Feature | Requirements |
| --- | --- |
| GPU timing | Windows x64, an NVIDIA GPU and driver, CUDA Toolkit with NVRTC, `CUDA_PATH` pointing to the toolkit root, and `python -m pip install "numpy>=1.23"` in the server environment |
| Hardware counters | Nsight Compute CLI and permission to read GPU performance counters. If collection fails, valid timings remain available. |

The workbench measures **one selected kernel stage** per program. The results table shows both median runtimes, the median paired time saving and the GPU. A single layout shows its validation time and GPU. The JSON download retains the verdict, per-process counts and validation details.

## Command line

```powershell
python -m pip install ".[gpu]"
padding-your-kernel list
padding-your-kernel analyze --config configs/mvt.json
padding-your-kernel check-data MVT
padding-your-kernel profile MVT
padding-your-kernel profile --all > coverage.json
padding-your-kernel run MVT --rows 3584 --width 3520 --grid 7 --block 512
```

For static analysis only, install with `python -m pip install .`. To restart on another port, use `python web/serve.py --port 0` and open the address printed in the terminal.

Use `profile --all` to collect only counters for the default launch of each of the 44 stages. Use `profile MVT` with launch options for one stage. Both skip CUDA event timing. Each job saves raw CSVs, logs, commands and `counters.json` under `~/Padding_your_kernel/captures/`. Set `PYK_CAPTURE_DIR` to choose another root. A full single-pass capture may still fail checks for joint analysis, including CTA counts and equal issue cycles.

## Supported configurations

The workbench provides **180 launch presets**. ATAX, BICG, GEMVER, GESUMMV and MVT also accept custom matrix dimensions. See the [stage and API reference](docs/tool.md) for per-kernel limits.

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Third-party notices](src/padding_your_kernel/THIRD_PARTY_NOTICES.txt)

The upstream BFS example is restricted to educational use and may not be sold.
