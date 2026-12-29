# 四层解释与复算

若已有原始日志，可直接使用[离线复算命令](replay.md)。该页给出标量选值与实发指令的核对、两布局共享缺失分配、两序共同响应、观测偏差半径与服务量排除的证明。下文的 `four_layers` 是工作台运行结果。`diagnose` 则按 `orders.forward` 和 `orders.reverse` 输出每次原始采集。

运行前从[统一访存表达式](accesses.md)取得[选择结果](selection.md)。`pad=0` 表示保留原行距，`pad=null` 表示没有独立行距。两种情况均只描述原布局。工作台在选值后展示四层静态投影，运行后再补充可用的动态证据。时间、计数和镜像核验不能从地址推导出来。

~~~bash
padding-your-kernel analyze MVT
~~~

这个默认配置选择 pad16。位置证明的读额度为 8,192 行，个别读子集的足迹可能增长。实际发射次序、同时驻留的行数和命中情况仍需独立证据。预设可额外传入 `--conditions file.json` 检查下述解释条件。未提供的容量、组映射和访问顺序保持未知，解释条件不能改变补量。

## 如何查看证据联系

工作台按层列出逻辑口径与完整推导，另列实测数据。当前单次捕获有足够信息时，`four_layers.wait_link` 按顺序给出多 warp 同时长等待区间。独立表达式可用 `explain` 复算声明、来源和观测。见[跨层核对与停止条件](observations.md)。

## 配对计时

报告给出原始和补量布局各自的耗时中位数、同一对中两者之差的中位数、GPU、逐对比值的中位数及节时率。每对各自计算后再取中位数，不能直接用两个耗时中位数相减代替。每布局每轮取三次事件耗时的中位数。每个进程八轮，两个顺序各四轮。先逐轮算 `100*(t0-tp)/t0`，再按进程取中位数。`process_saved_pct` 的三个中位数全正判加速，全负判减速，其他未定。`all_rounds_same_sign` 单独标记全部配对差是否严格同号。`paired_range_us` 保留最小、最大节时。样本方向不构成置信水平或未来性能保证。

## 读懂一次报告

`layers` 是页面显示的四段说明，`four_layers` 保存可复算结果，`geometry` 保留原始几何投影。所有差值取候选减基准。`forward` 和 `reverse` 各自比较两种布局，禁止跨顺序补齐缺失字段。基址来源 `launch` 表示输入的虚拟地址，`profile` 表示该顺序的实际剖析地址。计时与剖析的绝对地址可能不同。

| 层次 | 证据与输出 | 适用边界 |
| --- | --- | --- |
| 1　请求 | `geometry.flows` 和 `four_layers.requests` 按活动线程和标量映射的单位贡献，分别列出 32 B 与 128 B 的统计。仅用于计数核验，选值用输入的 S、L | 整核全局读写计数还包括其他数组 |
| 2　缓存 | `cache.reuse` 给出 warp 和块内首次、重复请求。`cache.placements` 联合分析组、分片与复用位置。`cache.orders` 记录每个顺序的目标、首次与重复缺失差界 | 复用机会、标签缺口不等于缺失次数 |
| 3　执行 | `scheduler.orders` 给出未发射周期 E、其中的长等待和其余 warp 周期 LE、NE、全员长等待周期 W 的变化范围、共同变化下界、平均构成和反例 | 匹配适用于任意调度器配对，不能恢复物理编号或动态指令时间线 |
| 4　服务 | `service.translations` 给出虚拟窗口和条件缺失界。`service.orders` 检验 L2 各实例的命中变化、缺失集中程度和服务量解释 | 不能从虚拟地址恢复实际 TLB、物理分片或 DRAM 排队时间 |

### 第二层的条件

工作台勾选“分析缓存组、分片与复用位置”。下面的 `conditions` 示例为 128 组、8 路、每行 64 B。分为 4 片，每片最多同时放 192 行。

~~~json
{
  "mapping": {"indexing": "modulo", "groups": 128, "ways": 8, "line_bytes": 64, "slices": 4},
  "slice_capacity": 192
}
~~~

组数 $G$ 与路数 $w$ 取正整数。映射行大小 $L_m$ 取 32 B 的正整数倍。分片数 $J$ 默认 1，须为不超过 2048 且整除组数的 2 的幂。取模模型中，地址 $a$ 所在行 $t=\lfloor a/L_m\rfloor$，组 $g=t\bmod G$，片 $j=g\bmod J$。`slice_capacity` 以每片的行数计，省略表示只检查路数。此项仅用于解释，不提供选值容量。

**按无序访问集合检查组竞争。** `instruction_pressure` 按每个标量 warp 请求计算扇区、行、行内位置、分片与组的峰值。`equal_size_changes` 比较单个请求在两种布局触及同样多行时的标签缺口。`position_unit=warp_request`。同一循环下标不会被当作同步点。

每个 CTA 内取至少由两个读请求触及的不同扇区，按标签去重。`joint_reuse.basis=cta_repeated_support`。若这些标签需要同时保留，组 $g$ 需要 $n_g$ 个标签，路数 $w$，每片可用行数 $c_j$，能放下的最大行数是

$$
R=\sum_j\min\left(c_j,\sum_{g\in j}\min(w,n_g)\right).
$$

先按路数截断，再按片容量截断即可达到上界。`joint_unplaced` 是按块求和的最小缺口，`joint_cuts` 是有缺口的块数。实际执行可能在不同时间复用这些标签，因此缺口不能换算为缺失次数。`positions` 只配对整个块内两侧扇区划分能一一对应的情况，不能一一对应的块记录于 `unmatched_cuts`。`forward.holds` 和 `reverse.holds` 对共同位置分别检查可保留子集的包含关系。

**计数条件**

- `eviction_min` 额外要求只读目标、已核验目标读覆盖和组映射。只有已知每个块内同一扇区再次读取前，前一次读取已填入并刷新，且失效只能来自至少 K 个同组异标签时才可填写。一块内某扇区出现 m 次，在任意服务全序里都有 m−1 次重复。直方图计入该块全部目标读标签。若该组含目标自身共 n 个不同标签，一个重复缺失至少需要 max(0,K+1−n) 个外部异标签。按必须发生的重复缺失数取最小各项相加。不同间隙可共用外部标签，不能据此推出独立驱逐次数。
- `target_read_coverage: true` 声明目标读指令次数和 sector 统计口径与实测吻合。若整核读取 T 个 sector 请求，目标占 n 个，整核缺失 S 个，则目标缺失在 `[max(0,S-(T-n)), min(S,n)]`。没有这项声明、相位一致的剖析地址或匹配的计数时，不给出目标归属。
- `supply` 在上述声明下进一步限制全核首次供数。`domains` 是初始缓存域数上限，`capacity_bytes` 是每域初态容量上限，`extra_first_hits` 为两种布局各自的额外首次命中上限。`counts` 和 `conditional` 分开保存。若交集为空，保留不相容状态。

### 第三层的条件

默认使用设备上限 `device`。只有 `fixed_warp_assignment: true` 才额外尝试 `fixed`，假定每个 warp 始终归属同一调度器。若总量为 X、单调度器峰值为 x、可用调度器上限为 K，则任意 k 个调度器的总量在 `[max(0,X-(K-k)x), min(X,kx)]`。用发射容量和共同差额约束进一步求 `joint`。`composition` 约束未发射时的平均状态。`witnesses` 中的反号构造说明同一批计数仍允许相反的解释，未找到构造不代表方向已确定。

### 第四层的条件

- `translation.window_bytes` 指定虚拟窗口大小。单独使用只统计逐指令、逐 warp、逐块和全核窗口数 `P_I/P_W/P_B/P_K`。
- `capacity` 指定每块独立、全相联 LRU 翻译域的容量，单位为项。`initial_hits` 是每块初态可命中的不同窗口上限，0 表示冷态，省略则初态未知。`order` 默认 `unknown`。仅有独立顺序证据时才可用 `warp` 表示同一 warp 内按给定坐标序服务，此时可设 `interference` 限制相邻复用间额外插入的不同窗口数。`external_windows` 限制块内非目标窗口总数。未给出的上限不能按零使用。
- 仅当有独立减速判定、同序执行合格且前三层尚缺少同向证据时，检验调度器活动周期峰值 `active_max` 和总未发射周期 `empty` 的增长。`M` 只计算 L2 读缺失，`RM` 给读取和缺失追加代价分别定价，`HM` 对命中与缺失独立定价。每种模型都假设单价与背景非负、布局间固定。`totals` 只用全核总量，逐实例模型允许各实例不同价。翻译量可按全核或逐 CTA 联立。
- `excluded: true` 表示这些服务量的最大增长仍不足以解释所观察的增长。`false` 仅表示未排除，`null` 或 `reason` 表示缺少必要条件或未进入该检验。不得据此分摊执行时间。

## 分序复算

- `four_layers.orders` 给出两序的设备代码摘要、逻辑输入摘要、基址、整核读写量、目标逻辑量与恢复记录。由实发指令、活动掩码及辅助操作数独立重建触及量之前，`issued_totals_verified` 保留 `null`。整核相等不能证明指令分组唯一。
- `orders[].wait` 记录未发射周期 E、长记分牌等待 warp 周期 L 和发射周期 J。`changes` 的前两项是 E 和 L 的差，后两项是 E/J 和 L/J 差的分子，公分母为 `denominator`。单趟、无恢复、镜像合格时，四个变化都与明确的耗时变化严格同向才算支持。`wait_summary.support` 汇总支持序数，`strict_support` 另限 J 相等。计时未定时查看 `directed` 区别于有方向但缺少支持。
- `order_comparison` 要求两序通过核验并有匹配的输入、镜像、设备、启动与输出。按原布局、候选的顺序记录各自后采减先采 `later_minus_first`。`layout_delta` 则是正序、逆序各自的候选减基线。反号与绝对基址差异单独保留。L2 与 DRAM 不能单独识别地址转换开销。
- `service.orders` 的服务量增长检验要求明确减速、同序缓存和执行合格，执行核对还要求发射周期相等。仅有流量和耗时同向不能证明因果。

### 已独立核对机器指令时

可用[计数函数](../src/padding_your_kernel/evidence.py)离线复算。对有匹配镜像、目标、相位和启动的单趟无恢复采集，`cells` 必须按原布局、候选排序，即使实际采集是逆序。`issued` 每行依次是独立重建的目标读、辅助读、目标写、辅助写扇区数。`first` 每行为目标与辅助不相交的不同首次扇区下界和两者共享的首次命中上限，缺乏依据时省略。禁止用整核减目标反推辅助量再声称已核实。

~~~python
from padding_your_kernel.evidence import issued_evidence

cells = [dict(global_read=12, global_write=7, l1_miss=m) for m in (7, 4)]
issued = [(8, 4, 3, 4), (8, 4, 3, 4)]
check = issued_evidence(cells, issued, first=[(5, 2, 3), (5, 2, 3)])
assert check["count_delta"] == [-7, 1]
assert check["conditional_delta"] == [-5, 1]
~~~

这是算术示例。给定整核缺失 M、其他源触及 O、目标触及 T，基本界为 `[max(0,M-O),min(T,M)]`。若另知首次下界 Fₜ、Fₒ 及预算 K，再与 `[Fₜ-K,M-Fₒ+K]` 相交。若区间为空或 `Fₜ+Fₒ>M+K`，条件矛盾，保留基本界。两个布局作区间差时用候选下端减基线大端、候选上端减基线小端。跨零则方向未定。已知不合格的顺序可传入 `excluded="restore"` 等原因，此时不产生目标缺失界。

## 证据不足时

启动配置、进程、设备、镜像、校验结果和次序要能对上。`image_check` 核实计数与运行回执是否一致，不读取历史镜像清单。每个采集顺序独立判定。采集需能核实单趟、CTA 总数及峰值。发射周期不等时仍可核对归一化方向，跳过要求发射周期相等的调度器和服务量联合检验。缺少 L2 查询时不以 L1 缺失代替。缺少部分峰值时只保留可证明的范围。真机计时独立报告，采集不可用时保留静态结果和已核验计时。

实现见[统一入口](../src/padding_your_kernel/layers.py)、[计数解析](../src/padding_your_kernel/counters.py)和[离线测试](../tests/test_layers.py)。
