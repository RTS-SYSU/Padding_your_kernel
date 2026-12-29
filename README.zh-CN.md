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

**Padding Your Kernel** 从标量访存表达式与 CUDA 启动配置推导一个确定的整数行尾补量。证明涵盖请求量、读足迹与放置、资源集中度、行内位置、写独占及块内共享。配对计时和硬件计数只进入四层解释。满足条件的补量也可能减速。

## 快速开始

静态分析只需 Python 3.10 或更新版本，无需 GPU、数据集或第三方包。

~~~bash
git clone https://github.com/RTS-SYSU/Padding_your_kernel.git
cd Padding_your_kernel
python web/serve.py
~~~

打开[本地工作台](http://127.0.0.1:8765/)。端口被占用时可用 `python web/serve.py --port 0`。前端资源随包提供，运行无需 Node.js。选择 **MVT** 默认启动（4096²、Grid 16、Block 256），单击**计算补量**，得到 **pad16**。顶部可切换**补量计算、选值依据、四层解释**。窄屏按参数和结果分屏显示。

每个元素 4 B，行距从 128 条缓存行增至 128.5 条。列读仍触及 32 个扇区，最忙行内位置的触及量从 32 降至 16。pad16 与 pad48 同为最低读额度 8,192 行，V 等价。pad48 的片异或超额更小，但有一个放置预算的缺口更大，两者在 (Q,D) 上互不支配。pad16 少分配 512 KiB，因此胜出。

对独立输入，使用 `padding-your-kernel explain map.json record.json -o evidence.json` 离线核对配对记录。进入**四层解释 → 导入报告**可在浏览器中查看该 JSON。详见[记录约定与指令绑定](docs/observations.md)。

| `access_proof.status` | 结果 |
| --- | --- |
| `proved` | `pad` 是按默认公式选定的可行整数。0 表示保留原行距。 |
| `not_applicable` | 没有可独立调整的行距，`pad=null`，只能核验原布局。 |

~~~bash
python -m pip install .
padding-your-kernel analyze MVT --rows 32 --width 39 --grid 32 --block 1
padding-your-kernel analyze --config configs/expressions/aligned-row.json
padding-your-kernel analyze MVT
padding-your-kernel analyze MVT --export-accesses
padding-your-kernel select configs/expressions/aligned-row.json --candidates --audit
~~~

前两条分析命令分别从预设和匿名输入描述同一个小矩阵，均选 **pad1**。[推导示例](docs/selection.md)说明了某组请求足迹增长时，最坏读需求为何仍可不增。后两条命令查看并导出默认 MVT。支持 `--config -` 从标准输入读取 JSON。预设只提供形状、启动和坐标等输入。选值不读指令清单、设备标定或历史实验结果。工具不自动解析任意 CUDA 源文件。

**硬件与选值参数**设置基址、扇区 S 和缓存行 L。**四层解释条件**只作用于已确定的布局。参考结构取 256 组、4 路、4 片，逐请求规模与预算比较最坏读需求。物理组映射和实际服务次序需要另行核实。详见[输入格式](docs/accesses.md)、[选值证明](docs/selection.md)和[四层证据](docs/layers.md)。

## 核对一次决定

~~~bash
padding-your-kernel analyze MVT --compare 16 48 --html mvt.html
padding-your-kernel analyze --config configs/expressions/two-rows-wide.json --audit
padding-your-kernel analyze --config configs/expressions/two-rows-tall.json --audit
padding-your-kernel launch-audit --configs configs/expressions/two-rows-wide.json configs/expressions/two-rows-tall.json
~~~

第一条命令给出为什么 16 和 48 同时保留，最后取 16，并生成不依赖服务器的中英文报告。请指定未占用的文件名。也可在工作台的**补量对照**中查看读额度、V 与 (Q,D)、被拒绝的首项条件和决胜证人。两个示例写入相同的 64 个坐标，分别使用 32×1 和 16×2 线程块，选出 8 和 32。`launch-audit` 放宽最后的整数决胜，得到共同候选 40 和 48。要求两种启动的五项集中度同时不超过各自推荐时，只剩 40。见[两种启动的推导和候选反证](docs/audit.md)。

已有原始计数回执时，可用 `diagnose` 在无 GPU 环境复算。提供 `--config` 可以把推荐与实发投影连接起来，检查指令分组、共同缺失分配和两种采集顺序能否共用同一响应。缺少独立来源时只保留可核验的范围。配对回执保留三次计时的原始读数，工具另算各组至多替换一条读数时的精确节时范围和反例。`contrast --plan` 列出同一工作下两个内置启动的对照。见[命令、投影格式与条件证明](docs/replay.md)。

## 验证当前配置

选择 **3DCONV**，保持切片 i=1，改用 16×16 的 Block，Grid 自动变为 16×16。点击**计算补量**得到 pad32。可在**选值依据**中核查 D 的变化。**保存配置**将参数保存在当前浏览器和工作台地址下，**启动配置**可恢复参数或本页记录。

准备好 GPU 环境和数据集后，点击**计算补量**右侧的**真机验证**。工具先核对当前参数，验证完成后自动打开**四层解释**。非零补量与同一配置的 pad0 配对。补量为零或不适用时只核验原布局。详见[切换与验证](docs/tool.md#切换与验证)。

## 真机运行

**请自行下载目标算子所在的数据集。** 本仓库和 Python 安装包均不包含数据集源码或输入文件。打开下方指定版本，选择 **Code → Download ZIP**，解压后按表格重命名顶层目录。

| 下载地址 | 覆盖阶段 | 放在 `dataset/` 下的目录名 |
| --- | ---: | --- |
| [PolyBench/GPU 1.0](https://github.com/sgrauerg/polybenchGpu/tree/5584aaa7d0be810ff5eb0b61c49fb64ecc81ba4c) | 21 个，含 MVT、GEMM | `PolyBench-GPU-1.0` |
| [Rodinia 3.1](https://github.com/HPC-FAIR/rodinia_3.1/tree/366b283456506ef2fe2c2b7dc5e83e941ffc5524) | 23 个，含 hotspot、pathfinder | `Rodinia-3.1` |

请将 `dataset/` 放在 `Padding_your_kernel/` 目录下，与 `web/`、`src/` 同级。移动工具时请一起移动 `dataset/`。请保留 PolyBench/GPU 的两层 CUDA 目录，ATAX 和 MVT 使用其中的嵌套版本。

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

在仓库根目录运行以下命令。第一条只校验 MVT，第二条检查两个数据集的全部阶段，都不会启动 CUDA。

```powershell
python web/serve.py --check-data MVT
python web/serve.py --check-data
```

| 功能 | 环境要求 |
| --- | --- |
| GPU 计时 | Windows x64、NVIDIA GPU 与驱动、带 NVRTC 的 CUDA Toolkit。将 `CUDA_PATH` 指向 Toolkit 根目录，并在服务所在环境运行 `python -m pip install "numpy>=1.23"`。 |
| 硬件计数 | 安装 Nsight Compute CLI，并确保账户有 GPU 性能计数器读取权限。采集失败时仍保留已通过校验的计时。 |

每个程序只测量**当前选中的核函数阶段**。配对结果表显示两种布局各自的耗时中位数、配对节时中位数、各进程节时率中位数和 GPU。三个独立进程各八轮，按三个节时率中位数严格同号判定方向。只有一种布局时显示单次校验耗时和 GPU。下载的 JSON 保留性能判定、各进程轮数和校验记录。

## 命令行与采集

~~~powershell
python -m pip install ".[gpu]"
padding-your-kernel list
padding-your-kernel check-data MVT
padding-your-kernel profile 3DCONV
padding-your-kernel run MVT
~~~

`run` 和 `profile` 只接受可执行的预设。独立坐标只支持静态分析。`profile` 跳过配对计时，按启动记录 33 项字段及实际趟数。`profile --all` 遍历 44 个默认预设，pad0 和无独立行距的阶段只采原布局。采集不完整时，输出 JSON 并以非零码结束。原始记录默认存入 `~/Padding_your_kernel/captures/`，可用 `PYK_CAPTURE_DIR` 更改。详见[采集与存档](docs/tool.md#硬件计数与存档)。`python -m pip install ".[analysis]"` 为可选的独立 warp 复用分析安装 NumPy。

## 支持范围

[表达式示例](configs/expressions)另含 Bilateral、Laplace-red、MAT_MAT、MG-S 四份匿名静态输入。可用 `padding-your-kernel analyze --config configs/expressions/MG-S.json` 复算。这些输入没有对应的真机执行预设。

工具保留 **44 个原始配置和共计 180 个启动预设**。15 个阶段可以手填一维 Block，11 个可以手填二维 Block。ATAX、BICG、GEMVER、GESUMMV、MVT、GRAMSCHM 和 srad 可调整尺寸。GRAMSCHM 支持 `--k` 指定列号，3DCONV 支持 `--slice` 指定内部切片。每个阶段的参数限制见[算子配置与接口](docs/tool.md)。

[版本记录](CHANGELOG.md) · [开发说明](CONTRIBUTING.md) · [第三方来源与许可](src/padding_your_kernel/THIRD_PARTY_NOTICES.txt)

上游 BFS 示例仅限教育用途，不得销售。
