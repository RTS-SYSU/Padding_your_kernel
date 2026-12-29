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

**Padding Your Kernel** selects one integer row padding from a scalar access map and a CUDA launch. Its proof covers request counts, read demand and placement, concentration, reuse positions, write ownership and block-local sharing. Timings and hardware counters contribute to the four-layer interpretation only. A feasible layout can slow down.

## Quick start

Static analysis needs Python 3.10 or newer. It runs without a GPU, a dataset or third-party packages.

~~~bash
git clone https://github.com/RTS-SYSU/Padding_your_kernel.git
cd Padding_your_kernel
python web/serve.py
~~~

Open the [local workbench](http://127.0.0.1:8765/). Use `python web/serve.py --port 0` for an available port. The shipped interface runs offline without Node.js. Choose **MVT** (4096², grid 16, block 256) and press **计算补量**. The result is **pad16**, or 16 extra elements per row. Switch between **补量计算**, **选值依据** and **四层解释**. Narrow screens show the inputs and the result separately.

For four-byte elements, the stride grows from 128 to 128.5 cache lines. A warp reading one column still touches 32 sectors. The busiest sector position in a line goes from 32 touches to 16. Both pad16 and pad48 need an allowance of 8,192 lines and tie on V. At pad48 the slice XOR excess is lower, but one placement deficit increases. The two layouts remain incomparable under (Q,D). Pad16 uses 512 KiB less additional storage and wins the final tie.

To replay evidence from an independent map, use `padding-your-kernel explain map.json record.json -o evidence.json`. Open **四层解释 → 导入报告** to view the resulting JSON locally. See the [record contract](docs/observations.md) for identity checks and optional instruction binding.

| `access_proof.status` | Result |
| --- | --- |
| `proved` | `pad` is a feasible integer chosen by the default rule. Zero retains the original pitch. |
| `not_applicable` | The stage has no independently adjustable pitch. `pad=null` and only the original layout can be validated. |

~~~bash
python -m pip install .
padding-your-kernel analyze MVT --rows 32 --width 39 --grid 32 --block 1
padding-your-kernel analyze --config configs/expressions/aligned-row.json
padding-your-kernel analyze MVT
padding-your-kernel analyze MVT --export-accesses
padding-your-kernel select configs/expressions/aligned-row.json --candidates --audit
~~~

The first two analysis commands describe the same small matrix. Both select **pad1**. The [worked example](docs/selection.md) shows how a particular subset can touch more lines while worst-case read demand stays protected. The last two commands display and export default MVT. Use `--config -` for JSON on stdin. Presets supply coordinates and launch metadata. Selection uses no instruction manifest, device calibration or stored measurements. The tool accepts scalar maps and does not parse arbitrary CUDA files.

**硬件与选值参数** sets the base, sector size S and line size L. **四层解释条件** applies only to known layouts. The default reference uses 256 sets, four ways and four slices. It compares worst-case demands at each request size and budget. Physical cache mapping and service order require separate evidence. See the [input contract](docs/accesses.md), [selection proof](docs/selection.md) and [four-layer evidence](docs/layers.md).

## Check a decision

~~~bash
padding-your-kernel analyze MVT --compare 16 48 --html mvt.html
padding-your-kernel analyze --config configs/expressions/two-rows-wide.json --audit
padding-your-kernel analyze --config configs/expressions/two-rows-tall.json --audit
padding-your-kernel launch-audit --configs configs/expressions/two-rows-wide.json configs/expressions/two-rows-tall.json
~~~

The first command explains why 16 wins over 48. It writes an offline bilingual report to a new file. The workbench's **补量对照** section also displays competing candidates, demand bounds and decision witnesses. The two maps issue the same 64 logical stores using 32×1 and 16×2 blocks. Their choices are 8 and 32. `launch-audit` finds two common candidates, 40 and 48, before the final integer tie. Only 40 matches both choices on all five dispersion bounds. See the [derivation and exclusion certificates](docs/audit.md).

Replay a captured pair with `diagnose` on a host without CUDA. Add `--config` to compare the selection with an independent projection. The report distinguishes logical requests from issued groups, checks whether two responses can share one miss allocation and tests both profiling orders together. Given paired receipts, the report also computes sharp timing bounds and a minimum edit that could break an observed direction, if one exists. `contrast --plan` lists a controlled comparison of two catalogue launches. See the [offline commands and evidence contract](docs/replay.md).

## Verify the current launch

Choose **3DCONV**, keep slice i=1 and set the block to 16×16. The grid updates to 16×16. Press **计算补量** to obtain pad32. Open **选值依据** to inspect D. **保存配置** saves parameters in this browser for the current workbench address. Use **启动配置** to reload parameters or reopen a result from this session.

With the local dataset and GPU ready, press **真机验证** to the right of **计算补量**. The workbench validates the current inputs and opens **四层解释** when the run finishes. Each nonzero choice is paired with pad0 for the same launch. A zero or inapplicable choice runs the original layout alone. See the [verification workflow](docs/tool.md#切换与验证).

## Run on your GPU

**Download the benchmark suite you need.** Benchmark source files and input data are excluded from this repository and the Python package. Open the linked revision, choose **Code → Download ZIP**, then extract and rename its top-level folder as shown below.

| Download | Stages | Folder under `dataset/` |
| --- | ---: | --- |
| [PolyBench/GPU 1.0](https://github.com/sgrauerg/polybenchGpu/tree/5584aaa7d0be810ff5eb0b61c49fb64ecc81ba4c) | 21, including MVT and GEMM | `PolyBench-GPU-1.0` |
| [Rodinia 3.1](https://github.com/HPC-FAIR/rodinia_3.1/tree/366b283456506ef2fe2c2b7dc5e83e941ffc5524) | 23, including hotspot and pathfinder | `Rodinia-3.1` |

Place `dataset/` directly inside `Padding_your_kernel/`, next to `web/` and `src/`. When moving the checkout, move `dataset/` with it. Keep both CUDA subtrees of PolyBench/GPU. ATAX and MVT use the nested one.

```text
Padding_your_kernel/
├── src/
├── web/
└── dataset/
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

The workbench measures **one selected kernel stage** per program. The results table shows both median runtimes, the median paired time saving, the per-process median savings in percent and the GPU. The verdict requires the same strict sign in all three process medians, each based on eight rounds. A single layout shows its validation time and GPU. The JSON download retains the verdict, per-process counts and validation details.

## Command line and counters

~~~powershell
python -m pip install ".[gpu]"
padding-your-kernel list
padding-your-kernel check-data MVT
padding-your-kernel profile 3DCONV
padding-your-kernel run MVT
~~~

`run` and `profile` require an executable preset. Standalone JSON maps support static analysis only. `profile` skips paired timing and records 33 fields plus the actual replay count per launch. `profile --all` visits all 44 default presets. A zero pad or a fixed pitch requires only the original layout. Incomplete captures produce JSON and a nonzero exit code. Use `PYK_CAPTURE_DIR` to override `~/Padding_your_kernel/captures/`. See [capture details](docs/tool.md#硬件计数与存档). The optional `python -m pip install ".[analysis]"` adds NumPy for independent warp progress bounds.

## Supported configurations

The [expression examples](configs/expressions) also include four static inputs for Bilateral, Laplace-red, MAT_MAT and MG-S. Try `padding-your-kernel analyze --config configs/expressions/MG-S.json`. These examples have no GPU launch preset.

The **180 launch presets** include all 44 original configurations. You can set a 1D block for 15 stages and a 2D block for 11. ATAX, BICG, GEMVER, GESUMMV, MVT, GRAMSCHM and srad accept custom dimensions. Use `--k` to choose a GRAMSCHM column or `--slice` for an interior 3DCONV slice. See the [stage and API reference](docs/tool.md) for per-kernel limits.

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Third-party notices](src/padding_your_kernel/THIRD_PARTY_NOTICES.txt)

The upstream BFS example is restricted to educational use and may not be sold.
