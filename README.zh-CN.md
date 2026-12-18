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

**Padding Your Kernel** 根据 CUDA 核函数和启动配置，计算矩阵每行应补多少个元素。你可以在本机 GPU 上对比推荐布局和原布局的耗时，查看硬件计数与四层解释，并将结果导出为 JSON。

## 快速开始

准备 Python 3.10 或更新版本。**只计算补量时，无需 GPU、第三方 Python 包或数据集。**

```bash
git clone https://github.com/RTS-SYSU/Padding_your_kernel.git
cd Padding_your_kernel
python web/serve.py
```

打开[本地工作台](http://127.0.0.1:8765/)。以 **MVT** 为例，保留默认的 4096 × 4096 矩阵、grid 16 和 block 256，点击 **计算补量**，可以看到推荐值为**每行 64 个元素**。此例的**事前判断为未定**。七项访存指标与 pad0 持平，仅凭地址集中度下降无法判断快慢。

| 操作 | 结果 |
| --- | --- |
| **计算补量** | 显示每行补量。仅当补量大于 0 时，显示相对 pad0 的事前判断（加速、减速或未定）。0 表示保留原布局，“不适用”表示该阶段没有可独立调整的行距。 |
| **启动真机实验** | 保留事前判断，校验输出。在两种布局不同时对比耗时并单列实测加速比。页面从访存请求、缓存复用、执行等待和 DRAM 流量四方面解释结果。 |
| **仅采硬件计数** | 校验输出，逐次列出 33 项计数的有效数、采集趟数和分析限制。跳过配对计时，可下载计数报告。 |
| **下载实验记录** | 保存配置、输出校验、计时和硬件计数。服务在内存中保留最近 8 个任务，计数原始记录另存到磁盘。 |

打开 **四层解释条件** 可按需指定组映射、目标读覆盖、初始缓存供数、固定 warp 归属和翻译窗口。缓存组映射支持标定 XOR 和自定义取模。选择后者可填写组数、路数及缓存行大小。点击 **计算补量** 即可阅读四层静态说明和下载 JSON。合格的真机记录还可用于逐序核查等待构成与 L2 服务假设。解释条件不参与补量选择。

[四层解释与证据边界](docs/layers.md) · [示例条件](docs/mvt-conditions.json)

```bash
padding-your-kernel analyze MVT --rows 512 --width 512 --block 256 --conditions docs/mvt-conditions.json
```

## 真机运行

**请自行下载目标算子所在的数据集。** 本仓库和 Python 安装包均不包含数据集源码或输入文件。打开下方指定版本，选择 **Code → Download ZIP**，解压后按表格重命名顶层目录。

| 下载地址 | 覆盖阶段 | 放在 `dataset/` 下的目录名 |
| --- | ---: | --- |
| [PolyBench/GPU 1.0](https://github.com/sgrauerg/polybenchGpu/tree/5584aaa7d0be810ff5eb0b61c49fb64ecc81ba4c) | 21 个，含 MVT、GEMM | `PolyBench-GPU-1.0` |
| [Rodinia 3.1](https://github.com/HPC-FAIR/rodinia_3.1/tree/366b283456506ef2fe2c2b7dc5e83e941ffc5524) | 23 个，含 hotspot、pathfinder | `Rodinia-3.1` |

将 `dataset/` 放入仓库根目录，或放在仓库的同级目录。也可以在启动前用 PowerShell 设置 `$env:PYK_DATASET_DIR = 'D:\dataset'`。请保留 PolyBench/GPU 的两层 CUDA 目录，ATAX 和 MVT 使用其中的嵌套版本。

```text
dataset/
├── PolyBench-GPU-1.0/
│   ├── CUDA/
│   └── polybenchCodesCudaOpenClHMPPOpenAcc/CUDA/
└── Rodinia-3.1/
    ├── cuda/
    └── data/myocyte/
```

在仓库根目录运行以下命令。第一条只校验 MVT，第二条检查两个数据集的全部阶段，都不会启动 CUDA。

```powershell
python web/serve.py --check-data MVT
python web/serve.py --check-data
```

| 功能 | 环境要求 |
| --- | --- |
| GPU 计时 | Windows x64、NVIDIA GPU 与驱动、带 NVRTC 的 CUDA Toolkit。将 `CUDA_PATH` 指向 Toolkit 根目录，并在服务所在环境运行 `python -m pip install "numpy>=1.23"`。 |
| 硬件计数 | 安装 Nsight Compute CLI，并确保账户有 GPU 性能计数器读取权限。采集失败时仍保留已通过校验的计时。 |

每个程序只测量**当前选中的核函数阶段**。配对结果表显示两种布局各自的耗时中位数、配对节时中位数和 GPU。只有一种布局时显示单次校验耗时和 GPU。下载的 JSON 保留性能判定、各进程轮数和校验记录。

## 命令行

```powershell
python -m pip install ".[gpu]"
padding-your-kernel list
padding-your-kernel analyze --config configs/mvt.json
padding-your-kernel check-data MVT
padding-your-kernel profile MVT
padding-your-kernel profile --all > coverage.json
padding-your-kernel run MVT --rows 3584 --width 3520 --grid 7 --block 512
```

只需要静态分析时，可以运行 `python -m pip install .`。默认端口被占用时，可用 `python web/serve.py --port 0` 启动，再打开终端打印的地址。

`profile --all` 逐个采集 44 个阶段各自的默认配置。单个阶段可通过 `profile MVT` 等命令另设启动参数。两种入口均跳过计时。计数默认存入用户主目录下的 `Padding_your_kernel/captures/`，可用环境变量 `PYK_CAPTURE_DIR` 指定根目录。单趟采齐仍需另查 CTA、发射周期等条件。详见[采集与存档说明](docs/tool.md#硬件计数与存档)。

## 支持范围

工具提供 **180 个启动预设**。ATAX、BICG、GEMVER、GESUMMV 和 MVT 还支持自定义矩阵尺寸。每个阶段的参数限制见[算子配置与接口](docs/tool.md)。

[版本记录](CHANGELOG.md) · [开发说明](CONTRIBUTING.md) · [第三方来源与许可](src/padding_your_kernel/THIRD_PARTY_NOTICES.txt)

上游 BFS 示例仅限教育用途，不得销售。
