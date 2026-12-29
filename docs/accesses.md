# 从统一访存表达式输入

下列输入来自[小矩阵示例](../configs/expressions/aligned-row.json)，可直接粘贴到工作台“访存表达式”。

~~~json
{
  "matrix": {"rows": 32, "width": 39, "element_bytes": 4, "base": 0},
  "grid": [32, 1],
  "block": [1, 1],
  "max_pad": 64,
  "accesses": [{"kind": "ld", "row": "x", "col": "t", "extent": 39}]
}
~~~

运行 `padding-your-kernel analyze --config configs/expressions/aligned-row.json`。同一输入还可通过 `--config -` 传入。命令 `padding-your-kernel analyze MVT --rows 32 --width 39 --grid 32 --block 1 --export-accesses` 可导出对应的具名映射。移除矩阵名称后，选值和证明保持相同。这个例子选择 **pad1**。原因见[读保护示例](selection.md#两个可复算的例子)。

## 如何描述一个矩阵

| 字段 | 含义 |
|---|---|
| `matrix` | `rows`、`width` 是逻辑尺寸。可选 `name` 仅作标签，`base` 是元素对齐的字节地址，默认为 0。可写十进制整数或十进制、十六进制字符串。`element_bytes` 支持 1、2、4、8。 |
| `block`、`grid` | 两个正整数的数组，顺序为 X、Y。一维取 Y=1。块内至多 1,024 个线程。 |
| `domain` | 可选半开区间 `[x0,x1,y0,y1]`，默认覆盖整个启动。 |
| `accesses` | 至少一项。每项给出 `kind`（`ld` 或 `st`）、`row`、`col`。`extent` 默认为 1，表示 $0\le t<\mathrm{extent}$。可附整数位移 `dr`、`dc`。 |
| `where`、`clip` | 访问项中的可选谓词及越界处理。先判定谓词，再对下标加位移。`clip=true` 屏蔽越界 lane，默认越界报错。 |
| `sector_bytes`、`line_bytes`、`max_pad` | 分别为扇区字节数、行字节数、可接受的每行额外元素数。默认 32、128、64。要求元素大小整除扇区，扇区整除行。 |

全局线程坐标为 `x=bx*block_x+tx`、`y=by*block_y+ty`，块内线性编号为 `u=ty*block_x+tx`。还可用 `W`、`R`、`grid_x`、`grid_y` 和从零开始的 `t`。下标支持整数、括号、加减、常量乘法、正整数常量作除数的 `//` 和 `%`。谓词还支持比较和 `and`、`or`、`not`。不接受函数调用、指针追踪或依赖数据内容的下标。表达式长度至多 512 个字符。

完全相同的条目合并一次。不同映射即使偶尔访问相同地址也分别保留。填写 `extent` 或省略默认值 1 的效果相同。一个目标的读写都进入几何统计，只有读进入 Q。写入不扩展读窗口。

## 硬件声明与命令

可在顶层加入 `"geometries":[{"groups":256,"ways":4,"slices":4}]`。组数是正的二次幂，路数为正整数，片数为组数的正约数。声明去重，顺序不改变结果。省略时用上述参考结构。显式 `[]` 仅保留通用读足迹与二进制保护，无具名放置和组片项。工作台对去重后的声明限制为 32 项、组数乘路数的总和至多 $2^{24}$，超过时拒绝整次请求。命令行不施加这两项交互限制。

~~~sh
padding-your-kernel select configs/expressions/aligned-row.json --candidates --audit
padding-your-kernel select configs/expressions/aligned-row.json --markdown
~~~

`select` 直接输出可复算的原始证明。`--candidates` 增加 `rationale`，`--audit` 给出主过程等价压缩后的代表和反例。顶层为 `{"independent_pitch":false}` 时返回 `not_applicable`。`analyze` 也支持预设和工作台所需的附加文字。它的 `--audit` 另行对照常见行距规则。

## 访问映射能说明什么

`t` 只枚举坐标。下标相同不保证同步访问，下标连续也不保证执行次序。每次出现指一个活动 warp 中同一标量操作及其有效 lane 组。选值以目标、逻辑形状、有效 lane 组和访问集合跨布局不变为前提。映射实例各计一次，比较的是同一映射内的请求多重集。真实指令的次数须单独复核。若改变行距改变了控制流、拆分、向量化或活动掩码，须重新检查这些前提。

原始输入只接受上表字段。工具拒绝重复键、手填次数、读步、窗口界、选值容量、历史 pad 或候选分数。独立输入无可执行源码和校验器，只支持静态推导。预设的 `conditions` 可约束[运行后的证据解释](layers.md)，不会改变选值。

## 读取证明

先读 `access_proof.status`。有独立行距时，`proved` 表示按模型选定一个可行补量，`pad` 为非负整数，`pitch_elements` 等于逻辑宽度加 `pad`。零表示保留原行距。没有独立行距的预设返回 `not_applicable`，`pad` 和 `selection` 均为 `null`。

| 有独立行距时的字段 | 用途 |
|---|---|
| `access_input` | 可独立复算的坐标、单位、启动与预算。 |
| `selection` | 补量、上限、粒度与规则。 |
| `access_proof` | 下述各项在此对象中。`notes` 为逐条说明。 |
| `primary_pad`、`reference_pad`、`after_H` | 分别为 V 的代表、(Q,D) 后的参照、H 后的结果。最终值读取顶层 `pad`。 |
| `strict_gain`、`reasons` | 非零选择的主理由和并列依据。顶层 `decision` 区分预算为零、局部排除、整块阻碍和未获正证。 |
| `V` | `per_request` 表示原位逐请求不增，`role_transport` 表示同映射内能配平，`thread_totals` 检查线程合计。 |
| `Q` | `cardinality` 给出读足迹证据，`placement` 给出放置证据。`all_common` 另行检查每个相同读子集。 |
| `resource_D` | `base`、`primary`、`reference`、`selected` 对应四个布局。单结构含 `binary`、`group_mod`、`slice_mod`、`group_xor`、`slice_xor`。零或多结构下保留 `binary`，按 `per_geometry` 列具名项。兼容字段 `D0`、`D` 只记录第一个分量。 |
| `positions`、`supplement` | H 的见证及是否改选。仅走补充路径时给出候选、最终见证与联合最小值。 |
| `zero_comparison`、`block_footprint` | 对手逐项排除、块内去重合计与共享关系见证。跳过的阶段可能没有相应字段。 |
| `allowance_lines`、`allowance_bytes` | 读保护额度，分别按行和字节计。`extra_storage_bytes` 是目标分配增加的字节数。 |
| `window_delta_B` | 同一完整读请求子集的最大足迹增长。不能证明精确值时为 `null`，查看 `window_delta_lower_B` 和 `window_delta_upper_B`。额度为零也可能有子集增长。 |
| `method`、`certificate` | 最终使用的证明。`common_windows` 表示原位与共同窗口保护也成立，`resource_envelopes` 表示使用请求配对或最坏需求界。其余可为 `replicated_positions`、`position`、`joint_minimum`、`exclusive_write`。 |
| `resource_exclusions` | 可选，给出被最坏读需求条件排除的见证。 |
| `search_limit` | 实际比较的整数上界，受输入 `max_pad` 限制。 |

顶层 `rationale` 的 `qualification` 指向改善见证，`steps` 和 `frontier` 记录代表和取舍。其 `proof_sha256` 对应 `select` 的原始 `access_proof`。工作台另加的 `label` 和 `notes` 不参与计算。

顶层 `stability.layouts` 只存基线和选定布局，按记录内的 `pad` 查找。`peak_bounds_B` 给出最大单块读足迹的上下界。`six` 依次为 warp 读写扇区数、按线程分别去重后汇总的读写扇区数和 warp 读写缓存行数。六个总量不能代替[同一映射内的配对](selection.md)。真实指令重数、缓存命中及耗时另见[四层复核](layers.md)。

[四个补充输入](../configs/expressions)分别来自 HeCBench 的 Bilateral 和 Laplace-red、RAJAPerf 的 MAT_MAT、NPB-GPU 的 MG-S。文件只提供标量坐标和启动条件，适用于 `analyze --config`。
