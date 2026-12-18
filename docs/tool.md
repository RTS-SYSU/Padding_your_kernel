# 数据集阶段与可用启动

[四层解释与复算](layers.md)介绍可选的 `conditions` 参数、同序核验和 `four_layers` 输出。

静态计算只需内置清单。真机运行前请按 [README](../README.zh-CN.md) 下载对应数据集，并执行 `python web/serve.py --check-data MVT` 或将 MVT 改为目标算子。工具读取本地文件，统一换行后校验 SHA-256，在内存中提取核函数。未通过校验的文件不会交给 NVRTC。

清单中的每条记录对应一个数据集程序的**一个核函数阶段**。下表给出工作台默认值，行列表示目标分配，有些三维数据按行展开。时间只覆盖该阶段。大部分输入由工具生成，heartwall 读取源码中的点位，myocyte 读取原始初值和参数。行距参数只影响一个目标。源码路径、校验值和启动映射见 [配置清单](../src/padding_your_kernel/catalog.json) 与 [来源说明](../src/padding_your_kernel/THIRD_PARTY_NOTICES.txt)。

44 个阶段共 180 个预设，含每个阶段的默认配置。26 个阶段可以切换，其他 18 个只保留当前映射。预设数表示工具支持的组合数，不代表都经过本次真机复测。

## PolyBench/GPU

| 程序 | 核函数 | 目标 | 行×列 | grid / block | 预设数 | 支持调整 | 阶段说明 |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| 2DCONV | `convolution2D_kernel` | A | 4096×4096 | 128×512 / 32×8 | 7 | 切换预设 | — |
| 2MM | `mm2_kernel1` | B | 1024×1024 | 32×128 / 32×8 | 7 | 切换预设 | — |
| 3DCONV | `convolution3D_kernel` | B | 65536×256 | 8×32 / 32×8 | 7 | 切换预设 | 首个内部切片 i=1 |
| 3MM | `mm3_kernel1` | B | 512×512 | 16×64 / 32×8 | 7 | 切换预设 | — |
| ADI | `adi_kernel1` | A | 1024×1024 | 4 / 256 | 6 | 一维启动 | A 在源码中有三处读取，按参考镜像每列计两条 |
| ATAX | `atax_kernel1` | A | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| BICG | `bicg_kernel2` | A | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| CORR | `mean_kernel` | data | 2048×2048 | 8 / 256 | 6 | 一维启动 | — |
| COVAR | `mean_kernel` | data | 2048×2048 | 8 / 256 | 6 | 一维启动 | — |
| DOITGEN | `doitgen_kernel1` | C4 | 128×128 | 4×16 / 32×8 | 7 | 切换预设 | r=0 |
| FDTD-2D | `fdtd_step2_kernel` | hz | 2048×2048 | 64×256 / 32×8 | 7 | 切换预设 | — |
| GEMM | `gemm_kernel` | b | 512×512 | 16×64 / 32×8 | 7 | 切换预设 | — |
| GEMVER | `gemver_kernel3` | a | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| GESUMMV | `gesummv_kernel` | A | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| GRAMSCHM | `gramschmidt_kernel2` | a | 2048×2048 | 8 / 256 | 6 | 一维启动 | k=0 |
| JACOBI1D | `runJacobiCUDA_kernel1` | 无独立行距 | — | 16 / 256 | 1 | 固定启动 | 一维邻域无矩阵行距 |
| JACOBI2D | `runJacobiCUDA_kernel1` | A | 1000×1000 | 32×125 / 32×8 | 7 | 切换预设 | — |
| LU | `lu_kernel1` | A | 2048×2048 | 8 / 256 | 6 | 一维启动 | k=1，单主元行 |
| MVT | `mvt_kernel1` | a | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| SYR2K | `syr2k_kernel` | a | 1024×1024 | 32×128 / 32×8 | 5 | 切换预设 | — |
| SYRK | `syrk_kernel` | a | 1024×1024 | 32×128 / 32×8 | 5 | 切换预设 | — |

## Rodinia

| 程序 | 核函数 | 目标 | 行×列 | grid / block | 预设数 | 支持调整 | 阶段说明 |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| b+tree | `findK` | 无独立行距 | — | 1 / 256 | 1 | 固定启动 | 树节点结构与间接索引 |
| backprop | `bpnn_layerforward_CUDA` | input_hidden_cuda | 65537×17 | 1×4096 / 16×16 | 1 | 固定启动 | — |
| bfs | `Kernel2` | 无独立行距 | — | 1 / 512 | 1 | 固定启动 | 变长邻接表与向量 |
| cfd | `cuda_initialize_variables` | variables | 5×97152 | 506 / 192 | 4 | 切换预设 | 第一网格的 nelr 为 97,152，启动须恰好覆盖 |
| dwt2d | `c_CopySrcToComponents` | d_r | 1024×1024 | 4096 / 256 | 1 | 固定启动 | 扩展布局，RGB 拆分的红色分量按图像宽度二维化，原接口为一维，未测小波变换 |
| gaussian | `Fan1` | a_cuda | 16×16 | 1 / 512 | 6 | 一维启动 | 16² t=0 |
| heartwall | `kernel` | T | 2601×51 | 51 / 256 | 1 | 固定启动 | 首帧分支，合并 endo/epi 模板与坐标表，原点位，合成 1024² 帧 |
| hotspot | `calculate_temp` | power | 512×512 | 43×43 / 16×16 | 1 | 固定启动 | 重叠块，读入掩码，h=2 |
| hotspot3D | `hotspotOpt1` | p | 4096×512 | 8×128 / 64×4 | 7 | 切换预设 | 功率流，8 个平面 |
| huffman | `pack2` | srcData | 1024×256 | 64 / 16 | 7 | 切换预设 | TESTING 的固定容量段，合成等长 4096 bit、起始偏移 1 bit，避免移位 32，非默认编码输出 |
| hybridsort | `bucketprefixoffset` | d_prefixoffsets | 1024×1024 | 8 / 128 | 6 | 切换预设 | — |
| kmeans | `invert_mapping` | input | 494020×34 | 1936 / 256 | 6 | 一维启动 | kdd_cup 形状，跳过 ID |
| lavaMD | `kernel_gpu_cuda` | 无独立行距 | — | 1 / 128 | 1 | 固定启动 | 记录布局和邻盒偏移 |
| leukocyte | `dilate_kernel` | dilated | 219×640 | 796 / 176 | 1 | 固定启动 | CUDA 12 纹理对象适配，圆盘半径 12，保留原网格截尾 64 像素 |
| lud | `lud_diagonal` | m | 256×256 | 1 / 16 | 1 | 固定启动 | 首对角块 |
| mummergpu | `mummergpuKernel` | 无独立行距 | — | 1 / 32 | 1 | 固定启动 | 字符串及树记录 |
| myocyte | `solver_2` | x | 32×2 | 1 / 32 | 1 | 固定启动 | 32 workloads, xmax=1, x only |
| nn | `euclid` | 无独立行距 | — | 1 / 32 | 1 | 固定启动 | 坐标记录与一维距离 |
| nw | `needle_cuda_shared_1` | referrence | 2049×2049 | 1 / 16 | 1 | 固定启动 | 首条反对角线 i=1 |
| particlefilter | `likelihood_kernel` | ind | 1000×69 | 2 / 512 | 1 | 固定启动 | 第一帧合成粒子居中，必须检查 ind 不触发越界回写，按源码计重复读 |
| pathfinder | `dynproc_kernel` | gpuWall | 99×100000 | 463 / 256 | 1 | 固定启动 | 首轮 20 步，逐步缩小掩码 |
| srad | `srad_cuda_1` | C_cuda | 2048×2048 | 128×128 / 16×16 | 1 | 固定启动 | v2，J 首尾预留额外行，容纳覆盖前的边界读 |
| streamcluster | `kernel_compute_cost` | coord_d | 256×65536 | 128 / 512 | 1 | 固定启动 | 满批，候选点 x=0 |

## 参数约束

- 网页和命令行共用 [启动适配器](../src/padding_your_kernel/launches.py)。可调行列的五个核使用独立的行边界和列循环，同时更新输入向量、输出、目标分配和参考核。行列均在 1 至 8192 之间，逻辑元素总数上限 33,554,432。仅对这五个核开放改尺寸。
- 允许手填一维启动的 12 个核有有效域保护。block 在 1 至 1024 之间，grid 与 block 的乘积需覆盖有效域且最多 1,048,576。省略 grid 时按需覆盖，默认配置保留原启动。其他情况按预设选择，包含没有尾部保护、二维分块和固定缓冲区的阶段。
- `max_pad` 是每行附加元素数上限，可设 0 至 64。目标元素为 4 B。静态 `base` 须按 4 B 对齐，真机由工具分配显存，要求 4 KiB 同相对齐，建议保留 0。这些是当前工具的输入约束。
- 4 个阶段 dwt2d、heartwall、leukocyte、particlefilter 缺少独立参考核，做输出一致性与边界检查。无独立行距的 6 个阶段用各自的参考输出核对。其他 34 个阶段用未添加行距参数的核核对。截尾、合成输入和部分阶段的限制见表格。

## 硬件计数与存档

网页“仅采硬件计数”和 `padding-your-kernel profile MVT` 只执行输出校验与 NCU 采集。可用与 `analyze` 相同的参数指定单个算子。批量命令 `padding-your-kernel profile --all > coverage.json` 串行遍历所有默认配置，不接受覆盖参数。批量输出逐算子摘要，单项失败会继续处理其余项。只要有采集失败、字段不全、单趟未确认或存档失败，`profile` 在输出 JSON 后返回非零退出码。

- 非零补量分别采集正序 `[0,p]` 和逆序 `[p,0]`。pad0 和无独立行距只采原布局。按核名和启动顺序排除参考核、额外的基准核和清缓存核。
- 所有采集均使用第一个输入种子 42001，校验进程、核名、启动配置、顺序和输出。仅采计数时用第一份通过校验的回执核对另一序的设备、镜像、输出与基址相位，跳过 CUDA 事件计时。常规 `run` 仍与首个计时进程核对。两种路径均用 NCU 显式请求同一组字段。
- `counters.audit` 按目标启动记录有效字段数、缺失或无效的字段和实际趟数。33 项包括 11 个整核总量、6 个计数各自的最小值、最大值和均值，以及 CTA 首发与累计各自的总量和峰值。设备属性和重放趟数另记。均值以十进制字符串保留显示精度，零值有效，缺失值为 null。
- `complete` 表示全部字段有效，`single_pass` 表示每次目标启动均确认一趟。两者都满足时 `status` 为 `ok`，部分可用时为 `partial`，无有效计数时为 `unavailable`。一序失败保留另一序，缺失位置不补零、不拼接。
- `counters.quality` 另列分序检查发现的限制。CTA 首发和累计数均需与网格一致。发射周期不同会限制第三层联合分析。汇总值不足以唯一确定 L2 实例数时，保留总量。完整判断见 `four_layers`。仅采计数的报告不含 `measurement`、配对轮次或实测加速比，也不触发依赖已证实减速的服务代价检验。
- `run` 与 `profile` 每次采集创建独立目录，默认在用户主目录下的 `Padding_your_kernel/captures/`。启动前可设置 `$env:PYK_CAPTURE_DIR = 'D:\captures'`。网页请求不接受存档路径。目录内的 `counters.json` 保存配置、回执、各启动解析值和核验结果。按 `forward`、`reverse` 或 `original` 分开保存命令、原始 CSV 和日志。存档失败见 `archive_error`，已核验的计时与计数仍保留。日志可能含本地路径及设备信息，存档由用户管理。

## 调用方式

在仓库根目录运行 `python web/serve.py`。服务只监听 IPv4 回环地址。可用 `--port` 选择端口。命令行使用 `padding-your-kernel analyze --config configs/mvt.json` 或 `padding-your-kernel run MVT`。若已安装旧工具，需从当前仓库重新安装后再用命令行入口。

- `GET /api/presets` 返回可选阶段、尺寸、线程映射及其限制。
- `POST /api/analyze` 只做静态分析，`POST /api/run` 创建常规真机任务，`POST /api/profile` 创建仅采计数任务。三者使用同样的 JSON 参数，不接收 CUDA 文本、可执行文件或路径。二维 grid 或 block 表示为两个整数的数组。一维参数可用整数。
- `GET /api/jobs/<id>` 返回运行进度、错误或完整结果。任务状态为 `running`、`error` 或 `done`。同一服务一次只运行一项 GPU 任务。单个子进程超时 180 秒，计时或输出校验失败时不给出性能方向。独立采集失败仅限制硬件解释。

```json
{"preset":"MVT","rows":3584,"width":3520,"grid":7,"block":512,"base":0,"max_pad":64}
```

下载的 JSON 内，`selection` 记录所选补量及其访问统计，`measurement` 与 `records` 记录计时和校验。`counters.rows` 给出指标、单位和正逆序计数，`counters.samples` 给出每次独立采集的原始值与核对信息。`layers` 结合模型和可用计数。真机计时与硬件计数不参与选值。浏览器端超过安全整数范围的计数用十进制字符串保留。
