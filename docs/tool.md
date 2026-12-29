# 数据集阶段与可用启动

[统一访存表达式](accesses.md)给出独立输入和证明示例。[选值证明](selection.md)给出 V、Q、D、H 和补充证明的适用条件。[四层解释与复算](layers.md)介绍可选的 `conditions` 参数、同序核验和 `four_layers` 输出。

内置算子由预设提供映射。独立映射可以直接选值。真机运行前请按 [README](../README.zh-CN.md) 下载对应数据集，并执行 `python web/serve.py --check-data MVT` 或将 MVT 改为目标算子。工具读取本地文件，统一换行后校验 SHA-256，在内存中提取核函数。未通过校验的文件不会交给 NVRTC。

清单中的每条记录对应一个数据集程序的**一个核函数阶段**。下表给出工作台默认值，行列表示目标分配，有些三维数据按行展开。时间只覆盖该阶段。大部分输入由工具生成，heartwall 读取源码中的点位，myocyte 读取原始初值和参数。行距参数只影响一个目标。源码路径、校验值和启动映射见 [配置清单](../src/padding_your_kernel/catalog.json) 与 [来源说明](../src/padding_your_kernel/THIRD_PARTY_NOTICES.txt)。

44 个阶段保留各自的原始配置，合计 180 个内置启动预设。其中 174 个有独立行距，6 个只能核验原布局。26 个阶段可自行输入 Block，15 个是一维，11 个是二维。另外 18 个阶段的 Block 固定，其中 srad 可改尺寸并自动调整 Grid。共 7 个阶段支持修改行列数。

## 工作台

- **补量计算**可切换算子预设和访存表达式。结果区同时列出行距、额外分配和原因。行尾图压缩显示长行，行首图按实际地址对行大小取余。窄屏完成计算后自动切到结果。
- **选值依据**可在选择过程、指标明细、补量对照之间切换。选择过程列出参与比较的代表。若多项保留，可核对资源取舍和最终存储差。
- **四层解释**按层切换。实测后可另看配对计时与硬件计数。也可在此[导入已有报告](observations.md)。打开此页只查看当前状态，运行或采集要另按按钮。
- **高级设置**集中设置选值单位和基地址。四层解释条件单独填写。预设的缓存组片声明采用参考结构。要使用其他声明，可在访存表达式中载入本次预设，按[输入格式](accesses.md)添加 `geometries`。

## 切换与验证

1. 选择算子。**启动配置**中的启动预设只切换 Block 与 Grid，保留当前的数据和阶段参数。**重置**会还原该算子的尺寸、阶段参数、启动、选值单位和解释条件。
2. **计算补量**仅做静态选值。右侧的**真机验证**会先核对当前参数和补量，再提交本次配置。修改参数后可直接验证。独立访存表达式只支持静态选值。
3. 非零补量与同一配置的 pad0 配对。补量为 0 或不适用时只核验原布局。验证过程中请保持页面打开。完成后自动进入**四层解释**，可查看并下载实验记录。若只需要计数，可在计算后进入**四层解释**，选择**仅采硬件计数**。
4. **保存配置**为输入命名。在同一算子的**启动配置 → 我的配置**中载入。参数保存在当前浏览器、主机和端口下。删除保存项不影响原始配置。
5. **启动配置 → 本页记录**能恢复当前会话中某次计算的参数和结果。每份配置分别保留最新成功计时和独立计数，实测不参与选值。刷新会清空本页记录。需要保留的报告请在刷新前下载。

例如 3DCONV 固定切片 i=1，保留默认选值条件。Block 从 32×8 调到 16×16，每块仍为 256 线程。前者 Grid 为 8×32，保留 pad0。后者 Grid 为 16×16，二进制低位与片取模超额都从 1 降到 0，其他三项持平，选 pad32。这是静态推导，快慢另由真机配对决定。

## PolyBench/GPU

| 程序 | 核函数 | 目标 | 行×列 | grid / block | 预设数 | 支持调整 | 阶段说明 |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| 2DCONV | `convolution2D_kernel` | A | 4096×4096 | 128×512 / 32×8 | 7 | 二维启动 | — |
| 2MM | `mm2_kernel1` | B | 1024×1024 | 32×128 / 32×8 | 7 | 二维启动 | — |
| 3DCONV | `convolution3D_kernel` | B | 65536×256 | 8×32 / 32×8 | 7 | 二维启动、切片 i | 首个内部切片 i=1 |
| 3MM | `mm3_kernel1` | B | 512×512 | 16×64 / 32×8 | 7 | 二维启动 | — |
| ADI | `adi_kernel1` | A | 1024×1024 | 4 / 256 | 6 | 一维启动 | A 的读取按标量坐标去重，实际指令重数须独立核验 |
| ATAX | `atax_kernel1` | A | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| BICG | `bicg_kernel2` | A | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| CORR | `mean_kernel` | data | 2048×2048 | 8 / 256 | 6 | 一维启动 | — |
| COVAR | `mean_kernel` | data | 2048×2048 | 8 / 256 | 6 | 一维启动 | — |
| DOITGEN | `doitgen_kernel1` | C4 | 128×128 | 4×16 / 32×8 | 7 | 二维启动 | r=0 |
| FDTD-2D | `fdtd_step2_kernel` | hz | 2048×2048 | 64×256 / 32×8 | 7 | 二维启动 | — |
| GEMM | `gemm_kernel` | b | 512×512 | 16×64 / 32×8 | 7 | 二维启动 | — |
| GEMVER | `gemver_kernel3` | a | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| GESUMMV | `gesummv_kernel` | A | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| GRAMSCHM | `gramschmidt_kernel2` | a | 2048×2048 | 8 / 256 | 6 | 行列、一维启动、列号 k | k=0 |
| JACOBI1D | `runJacobiCUDA_kernel1` | 无独立行距 | — | 16 / 256 | 1 | 固定启动 | 一维邻域无矩阵行距 |
| JACOBI2D | `runJacobiCUDA_kernel1` | A | 1000×1000 | 32×125 / 32×8 | 7 | 二维启动 | — |
| LU | `lu_kernel1` | A | 2048×2048 | 8 / 256 | 6 | 一维启动 | k=1，单主元行 |
| MVT | `mvt_kernel1` | a | 4096×4096 | 16 / 256 | 6 | 行列和一维启动 | — |
| SYR2K | `syr2k_kernel` | a | 1024×1024 | 32×128 / 32×8 | 5 | 二维启动 | — |
| SYRK | `syrk_kernel` | a | 1024×1024 | 32×128 / 32×8 | 5 | 二维启动 | — |

## Rodinia

| 程序 | 核函数 | 目标 | 行×列 | grid / block | 预设数 | 支持调整 | 阶段说明 |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| b+tree | `findK` | 无独立行距 | — | 1 / 256 | 1 | 固定启动 | 树节点结构与间接索引 |
| backprop | `bpnn_layerforward_CUDA` | input_hidden_cuda | 65537×17 | 1×4096 / 16×16 | 1 | 固定启动 | — |
| bfs | `Kernel2` | 无独立行距 | — | 1 / 512 | 1 | 固定启动 | 变长邻接表与向量 |
| cfd | `cuda_initialize_variables` | variables | 5×97152 | 506 / 192 | 4 | 一维块，精确覆盖 | 第一网格的 nelr 为 97,152，启动须恰好覆盖 |
| dwt2d | `c_CopySrcToComponents` | d_r | 1024×1024 | 4096 / 256 | 1 | 固定启动 | 扩展布局，RGB 拆分的红色分量按图像宽度二维化，原接口为一维，未测小波变换 |
| gaussian | `Fan1` | a_cuda | 16×16 | 1 / 512 | 6 | 一维启动 | 16² t=0 |
| heartwall | `kernel` | T | 2601×51 | 51 / 256 | 1 | 固定启动 | 首帧分支，合并 endo/epi 模板与坐标表，原点位，合成 1024² 帧 |
| hotspot | `calculate_temp` | power | 512×512 | 43×43 / 16×16 | 1 | 固定启动 | 重叠块，读入掩码，h=2 |
| hotspot3D | `hotspotOpt1` | p | 4096×512 | 8×128 / 64×4 | 7 | 二维块，精确覆盖 | 功率流，8 个平面 |
| huffman | `pack2` | srcData | 1024×256 | 64 / 16 | 7 | 一维块，精确覆盖 | TESTING 的固定容量段，合成等长 4096 bit、起始偏移 1 bit，避免移位 32，非默认编码输出 |
| hybridsort | `bucketprefixoffset` | d_prefixoffsets | 1024×1024 | 8 / 128 | 6 | 一维块，精确覆盖 | — |
| kmeans | `invert_mapping` | input | 494020×34 | 1936 / 256 | 6 | 一维启动 | kdd_cup 形状，跳过 ID |
| lavaMD | `kernel_gpu_cuda` | 无独立行距 | — | 1 / 128 | 1 | 固定启动 | 记录布局和邻盒偏移 |
| leukocyte | `dilate_kernel` | dilated | 219×640 | 796 / 176 | 1 | 固定启动 | CUDA 12 纹理对象适配，圆盘半径 12，保留原网格截尾 64 像素 |
| lud | `lud_diagonal` | m | 256×256 | 1 / 16 | 1 | 固定启动 | 首对角块 |
| mummergpu | `mummergpuKernel` | 无独立行距 | — | 1 / 32 | 1 | 固定启动 | 字符串及树记录 |
| myocyte | `solver_2` | x | 32×2 | 1 / 32 | 1 | 固定启动 | 32 workloads, xmax=1, x only |
| nn | `euclid` | 无独立行距 | — | 1 / 32 | 1 | 固定启动 | 坐标记录与一维距离 |
| nw | `needle_cuda_shared_1` | referrence | 2049×2049 | 1 / 16 | 1 | 固定启动 | 首条反对角线 i=1 |
| particlefilter | `likelihood_kernel` | ind | 1000×69 | 2 / 512 | 1 | 固定启动 | 第一帧合成粒子居中，必须检查 ind 不触发越界回写，读写映射分别计入 |
| pathfinder | `dynproc_kernel` | gpuWall | 99×100000 | 463 / 256 | 1 | 固定启动 | 首轮 20 步，逐步缩小掩码 |
| srad | `srad_cuda_1` | C_cuda | 2048×2048 | 128×128 / 16×16 | 1 | 行列，固定块 | v2，J 首尾预留额外行，容纳覆盖前的边界读 |
| streamcluster | `kernel_compute_cost` | coord_d | 256×65536 | 128 / 512 | 1 | 固定启动 | 满批，候选点 x=0 |

## 预设参数约束

网页、命令行和 GPU 工作进程使用同一个[启动适配器](../src/padding_your_kernel/launches.py)。预设列表用作常用示例。自定义配置始终由后端根据执行域、边界保护和缓冲区约束重新核验。以下上限包含工作台的分析限制，不能直接当成硬件规格。

| 配置 | 可调范围 |
| --- | --- |
| 一维，有边界保护 | 12 个阶段支持手动 Grid，线程数至少覆盖有效域，总线程数不超过 1,048,576。kmeans 默认保留 Grid 1936。Block 为 256 时选择自动覆盖得到 1930。 |
| 一维，精确覆盖 | cfd、huffman、hybridsort 的 Block X 必须整除有效长度，Grid 自动匹配。 |
| 二维，有边界保护 | 可设置 X、Y 两轴。自动 Grid 按有效域上界逐轴向上取整，手动值不能低于该范围。SYRK 与 SYR2K 保留工具的双投影限制 X + Y ≤ 40。 |
| 二维，精确覆盖 | hotspot3D 的 Block X、Y 必须分别整除平面宽高。srad 固定为 16×16，Grid 随尺寸自动计算。 |
| 矩阵规模 | ATAX、BICG、GEMVER、GESUMMV、MVT 和 GRAMSCHM 的行列均在 1 至 8192 之间，最多 33,554,432 个元素。GRAMSCHM 当前支持行数不小于宽度的输入。 |
| srad 图像 | 两轴均为 16 的倍数。原核的相对边界修正互斥，每轴至少需两块。行数为 32 至 8192，宽度为 32 至 4096，保证 J 前后预留空间覆盖预读。 |
| 阶段位置 | GRAMSCHM 的 `k` 从 0 到宽度减 1，仅验证单列归一化。3DCONV 的 `slice` 从 1 到 254，每次只计算一个内部切片。 |

- 每块最多 1024 个线程。二维启动最多 33,554,432 个线程，Grid Y 不超过 65,535。自动计算按实际执行坐标，3DCONV 的目标分配展开为 65,536 行，但一次只处理平面内有效坐标 1 至 254。省略 Grid 且使用原始尺寸和 Block 时保留数据集原始 Grid。
- 命令行可用 `--block X Y`、`--grid X Y`，一维可省略 Y。阶段参数用 `--k` 或 `--slice`。JSON 的 `block` 和 `grid` 可用一维整数或两个整数的数组，`k` 和 `slice` 只对各自的阶段有效。
- `max_pad` 是每行附加元素数上限，可设 0 至 64。目标元素为 4 B。静态 `base` 须按 4 B 对齐，真机由工具分配显存，要求基址按 4 KiB 对齐且 `line_bytes` 整除 4 KiB，建议基址保留 0。这些是当前工具的输入约束。
- 4 个阶段 dwt2d、heartwall、leukocyte、particlefilter 缺少独立参考核，做输出一致性与边界检查。无独立行距的 6 个阶段用各自的参考输出核对。其他 34 个阶段用未添加行距参数的核核对。截尾、合成输入和部分阶段的限制见表格。

## 硬件计数与存档

网页“仅采硬件计数”和 `padding-your-kernel profile 3DCONV` 只执行输出校验与 NCU 采集。可用与 `analyze` 相同的参数指定单个算子。批量命令 `padding-your-kernel profile --all > coverage.json` 串行遍历所有默认配置，不接受覆盖参数。批量输出逐算子摘要。若采集失败、字段不全、单趟未确认或存档失败，`profile` 在输出 JSON 后返回非零退出码。

- 非零补量分别采集正序 `[0,p]` 和逆序 `[p,0]`。pad0 和无独立行距只采原布局。按核名和启动顺序排除参考核、额外的基准核和清缓存核。
- 所有采集均使用第一个输入种子 42001，校验进程、核名、启动配置、顺序和输出。仅采计数时用第一份通过校验的回执核对另一序的设备、镜像、逻辑输入摘要、输出与基址相位，跳过 CUDA 事件计时。常规 `run` 仍与首个计时进程核对。两种路径均用 NCU 显式请求同一组字段。
- `counters.audit` 按目标启动记录有效字段数、缺失或无效的字段和实际趟数。33 项包括 11 个整核总量、6 个计数各自的最小值、最大值和均值，以及 CTA 首发与累计各自的总量和峰值。设备属性和重放趟数另记。均值以十进制字符串保留显示精度，零值有效，缺失值为 null。
- `complete` 表示全部字段有效，`single_pass` 表示每次目标启动均确认一趟。两者都满足时 `status` 为 `ok`，部分可用时为 `partial`，无有效计数时为 `unavailable`。一序失败保留另一序，缺失位置不补零、不拼接。
- `counters.quality` 另列分序检查发现的限制。CTA 首发和累计数均需与网格一致。发射周期不同会限制第三层联合分析。汇总值不足以唯一确定 L2 实例数时，保留总量。完整判断见 `four_layers`。仅采计数的报告不含 `measurement`、配对轮次或实测加速比，也不触发依赖已证实减速的服务代价检验。
- `run` 与 `profile` 每次采集创建独立目录，默认在用户主目录下的 `Padding_your_kernel/captures/`。启动前可设置 `$env:PYK_CAPTURE_DIR = 'D:\captures'`。网页请求不接受存档路径。目录内的 `counters.json` 保存配置、回执、各启动解析值和核验结果。按 `forward`、`reverse` 或 `original` 分开保存命令、原始 CSV 和日志。存档失败见 `archive_error`，已核验的计时与计数仍保留。日志可能含本地路径及设备信息，存档由用户管理。

## 复核与对照

- 进入**选值依据 → 补量对照**，输入可选的附加补量，点击**计算对照**。该操作只重新求值和审计。**下载对照**保留原输入和决定。详见[候选说明](audit.md)。
- `POST /api/audit` 接受对象 `{"config":{"preset":"MVT"},"pad":48}`。`config` 也可为一份匿名标量输入，`pad` 可以省略。工作台有交互规模限制。对较大的离线描述可使用 `analyze --config`。
- `diagnose` 对已存档的计数和可选计时做离线核对。`contrast` 仅比较支持参考结果且工作一致的两个预设启动。两者的[声明格式和使用条件](replay.md)不同。
- `--html` 可与 `analyze` 或 `diagnose` 一起使用，指定本地新文件。切换语言、查看具体计数、下载 JSON 和打印都不需要网络。

## 调用方式

在仓库根目录运行 `python web/serve.py`。服务只监听 IPv4 回环地址。可用 `--port` 选择端口。命令行使用 `padding-your-kernel analyze --config configs/mvt.json` 或 `padding-your-kernel run MVT`。若已安装旧工具，需从当前仓库重新安装后再用命令行入口。

- `GET /api/presets` 返回可选阶段和尺寸。`launches[0]` 为原始启动，`policy` 记录可编辑轴数、覆盖方式和执行范围，`stage_parameter` 描述可选列号或切片。
- `POST /api/accesses` 将有独立行距的预设转换成可单独复算的 JSON。
- `POST /api/analyze` 接受预设或独立访存映射。两者使用同一证明，拒绝通过 URL 指定重复方式和读步。
- `POST /api/run` 创建常规真机任务，`POST /api/profile` 仅采计数。两者只接受预设参数。有独立行距时，工作进程复核本次输入和选值是否一致。一维启动可用整数，二维使用两个整数的数组。网页不接收 CUDA 文本、可执行文件或路径。
- `GET /api/jobs/<id>` 返回运行进度、错误或完整结果。任务状态为 `running`、`error` 或 `done`。同一服务一次只运行一项 GPU 任务。单个子进程超时 180 秒，计时或输出校验失败时不给出性能方向。独立采集失败仅限制硬件解释。

```json
{"preset":"MVT","rows":3584,"width":3520,"grid":7,"block":512,"base":0,"max_pad":64}
```

以下命令只做静态计算，分别演示二维分块、列位置和非方形图像。

```powershell
padding-your-kernel analyze 3DCONV --slice 254 --block 16 12
padding-your-kernel analyze GRAMSCHM --rows 4096 --width 2000 --k 31
padding-your-kernel analyze srad --rows 2032 --width 2000
```

下载的预设 JSON 内，`access_input` 和 `access_proof` 记录坐标输入与[选值依据](accesses.md#读取证明)，`projection` 记录四层的统计口径。可调行距下，`selection` 给出选定的整数与粒度，`stability.layouts` 列出基准和选定布局的单位计数与 D。运行后，`measurement` 与 `records` 记录计时和校验。真机配对另有 `timing_sensitivity`，可以[核对每次三条读数中一条改变的影响](replay.md#计时方向的可复核范围)。`counters.rows` 给出指标、单位和正逆序计数，`counters.samples` 给出每次独立采集的原始值与核对信息。`layers` 结合模型和可用计数。真机计时与硬件计数不参与选值。浏览器端超过安全整数范围的计数用十进制字符串保留。
