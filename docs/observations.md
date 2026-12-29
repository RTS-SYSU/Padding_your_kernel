# 从选定布局核对四层证据

先用同一份匿名输入固定补量，再读取配对记录。选值不访问计时、计数或历史查询。非零补量允许加速、减速或方向未定。没有独立行距和选择零时没有第二个布局，不能构造配对解释。

## 三种输入

| 已有材料 | 使用方式 |
| --- | --- |
| 算子预设和本地 GPU | 在工作台的**四层解释**页选择真机实验或仅采硬件计数。静态界、配对计时、两序捕获分别保留。 |
| 本工具的历史采集日志和可选计时 | 按[回放约定](replay.md)使用 `diagnose`，核对原始日志。 |
| 匿名标量映射及匹配的观测记录 | 运行 `explain`。在工作台选择**四层解释 → 导入报告**，选择命令生成的 JSON。导入只在浏览器本地展示，不会验证文件真实性。 |

~~~sh
padding-your-kernel select map.json --candidates -o selected.json
padding-your-kernel explain map.json record.json -o report.json
padding-your-kernel explain map.json record.json --binding sites.json kernel.cubin kernel.sass --markdown -o report.md
~~~

第二条命令不需要绑定材料。第三条在提供静态证据时额外核对分组。两条命令都从原始映射重新计算布局。`record.json` 是独立配对声明，和工作台的完整实验回执、`diagnose` 输出、`explain` 输出格式不同。

## 观测记录

[入口核对](../src/padding_your_kernel/_core/evidence.py)要求顶层给出 `input_sha256`、`pad`、`target`、`binary_sha256`、`device`、`sector_bytes`。输入摘要来自同一映射的 `select` 结果。设备和目标为非空字符串。哈希使用 64 个小写十六进制字符。可选的 `artifacts` 用于保留原始材料索引。摘要能检查一致性，不能代替原始来源。

每个计时进程和计数点分别给出 `device`、`binary_sha256`、`data_sha256`、各操作数的实际字节地址 `bases`。目标基址须与映射声明同缓存行相位。可附 `input_sha256` 与 `sector_bytes` 交叉核对。

- 可选的 `timing` 含三个进程，分别记录不同的 `seed`、通过次数 `checks` 和八轮 `events`。每轮有 `order` 和 `us`。顺序为 `[0,p]` 和 `[p,0]`，各四轮。微秒读数用十进制补量字符串作键，每侧三个正数。没有计时时仍可检验计数变化。
- 可选的 `orders.forward` 与 `orders.reverse` 各存两个计数点，按实际顺序排列。每点再给出 `pad`、`capture_sha256`、`passes`、`restores`、`verified`、`counters`。单趟、零恢复、输出校验和同序地址及数据一致是联合推断的前提。缺少的计数省略，不能填零。
- 有独立实发投影时，给每点附 `projection`，包括目标读、其他读、目标写、其他写扇区数 `T,O,TW,OW`、布尔量 `grouping_verified` 与 `source_sha256`。[指令绑定](../src/padding_your_kernel/_core/binding.py)还需目标访问位置、机器镜像与反汇编。实际动态路径仍是前提。
- 两序比较须核对操作数地址、逻辑数据和设备限制。计时方向与计数之间还要检查同数据、同地址的计时记录。未通过时保留各自可用的证据，不能把未测解释成不变。

| `counters` 字段 | 口径 |
| --- | --- |
| `G,S,M` | 全局读、写扇区数及 L1 全局读缺失扇区数 |
| `Q,D` | L2 TEX 读查询与读缺失扇区数。此处是计数缩写，与静态选值符号分开 |
| `B,J,A,L` | 调度器活跃周期、发射活跃周期、活跃 warp 周期、长记分牌等待 warp 周期 |
| `U,K,R` | 每调度器最大 warp 数、设备调度器数、每个 SM 的调度器数 |
| `b,j,a` | 同一捕获的单调度器活跃周期、发射周期、活跃 warp 周期峰值 |
| `DR,DW` | DRAM 读、写字节数 |

## 四层能共同说明什么

1. **全局访存**　[重命名检验](../src/padding_your_kernel/_core/rename.py)分别核对扇区与行上的地址相等关系及字节偏移。分源计数之和与整核吻合是必要条件，逐条分组仍需依据。
2. **缓存与复用**　读源可信时，目标 L1 读缺失位于 $[\max(0,M-O),\min(T,M)]$。从候选下端减去基准上端得到变化下界，反向取端点得到上界。逻辑分组成立时才将块内首次与重复触及接到该区间。
3. **执行与等待**　$E=B-J$ 是未发射的调度器周期，$L$ 是 warp 周期。对每个活跃调度器周期，设至少一个、至多 $u$ 个活跃 warp，发射至少需要一个没有长等待的 warp。令 $C$ 统计所有活跃 warp 都长等待的周期，$X$ 另要求至少两个同时活跃。设 $n=A-L$。

$$
C_-=\max(0,B-n),\qquad C_+=\min(E,L,B-\lceil n/u\rceil).
$$

当 $u=1$ 时 $X=0$。当 $u>1$ 时，[同时等待界](../src/padding_your_kernel/_core/co_wait.py)为

$$
\max\!\left(0,C_- -\left\lfloor\frac{uB-A}{u-1}\right\rfloor\right)
\le X\le\min(C_+,L-C_-,\lfloor L/2\rfloor).
$$

全部长等待但只有一个活跃 warp 的周期消耗 $u-1$ 个空位，给出下界。每个 $X$ 周期至少消耗两份长等待，且比计入 $C$ 的最低要求多一份，给出上界。`fixed_X` 还假定 warp 固定归属，并核对同次捕获的峰值。用每块限制时另假定同一块由同一个 SM 完成。工作台仅在用户选择固定归属时使用该附加条件，独立报告并列展示条件界。两序统一用候选减基线，同时检查按 $J$ 归一化的方向。

4. **翻译与内存服务**　比较 L2 查询、命中、缺失及 DRAM 字节，核对与前层证据的相容性。地址相位变化、计数缺失和正逆序反号限制跨层推断。流量不能单独识别地址翻译延迟或带宽瓶颈。

`wait_link.orders` 按序列出区间、条件和不成立的假设。`joint` 单列跨序结果。若较高响应下界超过另一侧上界，可检验由各输入最大增长比所限制的响应假设。存在独立读源区间时，可反推维持该假设所需的目标缺失范围和首次命中下界。详见[连接条件](../src/padding_your_kernel/_core/wait_link.py)。排除某个数量解释不等于识别了唯一原因。所有推断都不将调度器周期直接换算为墙钟耗时。
