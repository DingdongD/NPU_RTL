# OASIS 数字电路模块 RTL 实现细节要求

> 文档类型：RTL 微架构设计需求 / 实现检查清单  
> 来源：`OASIS: Outlier-Aware LUT-Based GEMM with Dual-Side Quantization for LLM Inference Acceleration`，基于论文 Fig. 6-Fig. 10、Fig. 14、Fig. 18 和 Table II 整理。  
> 重要说明：OASIS 论文给出了体系结构、关键微结构、配置、面积功耗和 pipeline latency，但**没有发布完整 RTL**。因此本文把论文中明确给出的内容与可落地的 RTL 实现要求整理成工程规格草案。凡属于实现选择或推断的地方，均以“实现建议”或“需确认”标出。

---

## 目录

1. [目标与范围](#1-目标与范围)
2. [OASIS 顶层架构与参数](#2-oasis-顶层架构与参数)
3. [数据格式、索引格式与数学定义](#3-数据格式索引格式与数学定义)
4. [顶层 RTL 模块划分](#4-顶层-rtl-模块划分)
5. [主分支 Main Branch RTL 要求](#5-主分支-main-branch-rtl-要求)
6. [Outlier 分支 RTL 要求](#6-outlier-分支-rtl-要求)
7. [存储系统与片上互连 RTL 要求](#7-存储系统与片上互连-rtl-要求)
8. [控制器、流水线与调度 RTL 要求](#8-控制器流水线与调度-rtl-要求)
9. [模块级接口建议](#9-模块级接口建议)
10. [精度、异常值与 corner case 处理](#10-精度异常值与-corner-case-处理)
11. [验证计划与 golden model](#11-验证计划与-golden-model)
12. [综合、时序、面积功耗实现要求](#12-综合时序面积功耗实现要求)
13. [实现风险与待确认事项](#13-实现风险与待确认事项)

---

## 1. 目标与范围

本文档面向希望复现或实现 OASIS 类 ASIC 加速器的 RTL/微架构工程师，覆盖如下数字电路模块：

- `oasis_top` 顶层系统
- `pe_line` 处理线
- `concat_unit` 索引拼接单元
- `index_counter_16` 和 histogram accumulator
- `cartesian_product_lut` / activation codebook / weight codebook
- `clustering_unit` 激活非均匀量化索引生成单元
- `mac_tree32` 主分支 weighted-sum reduction 单元
- `orizuru16` 动态 top-k max/min outlier 检测单元
- `dequant_unit` 权重反量化单元
- `error_calc_unit` residual 计算单元
- `fp16_mac` / outlier error compensation MAC 阵列
- `output_buffer`、`activation_index_buffer`、`weight_index_buffer`
- `memory_controller`、片上互连、广播网络、merge 单元

本文档默认以论文中的 W4A4 配置为主，同时给出 W4A3 可参数化实现要求。

---

## 2. OASIS 顶层架构与参数

### 2.1 论文明确给出的硬件配置

OASIS accelerator 由以下模块组成：

| 模块 | 论文配置 |
|---|---:|
| PE Line | 16 条 / chip |
| Concat Unit | 4096 个 / PE Line |
| Weight Index Buffer | 2 KB / PE Line |
| Index Counter | 32 个 16-input Index Counter / PE Line |
| Dequantization Unit | 1 个 / PE Line |
| MAC Tree | 1 个 32-input FP16 MAC Tree / PE Line |
| FP16 MAC Unit | 8 个 / PE Line，用于 error compensation |
| Output Buffer | 64 KB / chip |
| Activation Index Buffer | 16 KB / chip |
| LUT | 2 KB / chip |
| Clustering Unit | 4 个 / chip |
| Orizuru | 273 个 16-input Orizuru Unit / chip |
| Error Calculation Unit | 1 个 / chip |
| Functional Unit | 1 个 / chip |
| Memory Controller | 1 个 / chip |
| 工艺与频率 | TSMC 28 nm，500 MHz |
| 总面积 / 功耗 | 15.31 mm² / 9.66 W |

### 2.2 推荐 RTL 参数

```systemverilog
parameter int PE_LINES              = 16;
parameter int CONCAT_PER_LINE       = 4096;
parameter int INDEX_COUNTERS_LINE   = 32;
parameter int INDEX_COUNTER_INPUTS  = 16;
parameter int MAC_TREE_INPUTS       = 32;
parameter int ERR_MACS_PER_LINE     = 8;
parameter int CLUSTER_UNITS         = 4;
parameter int ORIZURU_UNITS         = 273;
parameter int ORIZURU_INPUTS        = 16;

parameter int FP16_W                = 16;
parameter int W_IDX_W               = 4;
parameter int A_IDX_W               = 4;   // W4A4 default; W4A3 时设为 3
parameter int CP_IDX_W              = W_IDX_W + A_IDX_W;
parameter int CP_ENTRIES            = 1 << CP_IDX_W; // W4A4 = 256, W4A3 = 128

parameter int CHANNEL_IDX_W         = 16;  // 至少覆盖 K <= 65535；LLaMA-70B 可扩展
parameter int OUT_CH_IDX_W          = 16;
parameter int COUNT_W               = 16;  // 至少覆盖 K；也可用 $clog2(K_MAX+1)
parameter int K_MAX                 = 4096; // 默认，可扩展至 8192/11008/14336/28672 等
parameter int N_MAX                 = 4096; // 默认输出通道 tile
```

### 2.3 顶层数据流

OASIS 采用双分支数据流：

```mermaid
flowchart LR
    A[FP16 Activation in Output Buffer] --> CU[Clustering Units]
    CU --> AIB[Activation Index Buffer]
    AIB --> BCAST[Activation Index Broadcast]
    BCAST --> PE[16 PE Lines]
    WBUF[Weight Index Buffer per PE Line] --> PE
    LUT[Cartesian Product LUT] --> PE
    PE --> YMAIN[Look-ahead Main Result]

    A --> ORI[Orizuru Units]
    ORI --> ERR[Error Calc Unit]
    ORI --> DQ[Dequantization Unit]
    WBUF --> DQ
    DQ --> EMAC[FP16 Error MACs]
    ERR --> EMAC
    EMAC --> YERR[Error Compensation Result]

    YMAIN --> MERGE[Merge]
    YERR --> MERGE
    MERGE --> OUT[Output Buffer]
```

主分支执行：

\[
Y^* = Q(A) \times Q(W)
\]

Outlier 分支执行：

\[
Y' = \sum_{i \in \text{outlier}} \left(A_i - Q(A_i)\right) \cdot W_i
\]

最终输出：

\[
Y = Y^* + Y'
\]

---

## 3. 数据格式、索引格式与数学定义

### 3.1 FP16 数据

- activation 原值：FP16
- centroid/codebook entry：FP16
- Cartesian Product LUT entry：FP16 或内部扩展格式
- reduction accumulator：建议 FP16 输入、FP32 或 FP24/FP32 内部累加；论文写作中称 32-input FP16 MAC Tree，具体 accumulator precision 未展开。

### 3.2 非均匀量化索引

权重和激活均采用 learned-codebook non-uniform quantization。

- 权重索引：`w_idx[k][n]`，默认 4 bit
- 激活索引：`a_idx[k]`，W4A4 时 4 bit，W4A3 时 3 bit
- 拼接索引：

```systemverilog
concat_idx = {a_idx, w_idx};
```

W4A4 下：

```text
a_idx:      4 bit
w_idx:      4 bit
concat_idx: 8 bit
CP_ENTRIES: 256
```

W4A3 下：

```text
a_idx:      3 bit
w_idx:      4 bit
concat_idx: 7 bit
CP_ENTRIES: 128
```

### 3.3 LUT-GEMM 数学定义

Cartesian Product LUT 存储：

\[
\text{CP\_LUT}[a, w] = C_A[a] \times C_W[w]
\]

主分支对一个输出通道的计算：

\[
Y^*[n] = \sum_{k=0}^{K-1} \text{CP\_LUT}[a\_idx[k], w\_idx[k,n]]
\]

OASIS 不是逐元素执行上述求和，而是先统计 concat index 出现次数：

\[
\text{cnt}[j] = \#\{k \mid \{a\_idx[k], w\_idx[k,n]\}=j\}
\]

然后做 weighted sum：

\[
Y^*[n] = \sum_{j=0}^{2^{A\_IDX\_W+W\_IDX\_W}-1} \text{cnt}[j] \times \text{CP\_LUT}[j]
\]

### 3.4 Outlier error compensation 数学定义

对每个 outlier channel `ch`：

\[
\text{residual}[ch] = A[ch] - C_A[a\_idx[ch]]
\]

对输出通道 `n`：

\[
Y'[n] = \sum_{ch \in \text{outlier}} \text{residual}[ch] \times \text{dequant}(w\_idx[ch,n])
\]

最终：

\[
Y[n] = Y^*[n] + Y'[n]
\]

---

## 4. 顶层 RTL 模块划分

推荐顶层结构：

```text
oasis_top
├── mem_controller
├── onchip_interconnect
├── output_buffer
├── activation_index_buffer
├── global_lut_bank
│   ├── cartesian_product_lut
│   ├── activation_codebook_lut
│   └── weight_codebook_lut
├── clustering_cluster[0:CLUSTER_UNITS-1]
├── orizuru_forest
│   └── orizuru16[0:ORIZURU_UNITS-1]
├── error_calc_unit
├── functional_unit
└── pe_line[0:PE_LINES-1]
    ├── weight_index_buffer
    ├── concat_unit[0:CONCAT_PER_LINE-1]
    ├── index_counter_16[0:INDEX_COUNTERS_LINE-1]
    ├── histogram_accumulator
    ├── dequant_unit
    ├── mac_tree32
    ├── error_fp16_mac[0:ERR_MACS_PER_LINE-1]
    └── output_merge_slice
```

---

## 5. 主分支 Main Branch RTL 要求

主分支执行 look-ahead WAQ LUT-GEMM。pipeline 阶段如下：

1. Activation Quantization
2. Activation Index Broadcast
3. Index Concatenation
4. Index Distribution Calculation
5. Weighted-Sum Reduction
6. Merge with outlier branch

论文 Fig. 14 给出在 `1-4096-4096 GEMM`、`W4A4`、`1% outliers` 下的 cycle 参考：

| 阶段 | 论文 cycle |
|---|---:|
| Concat | 256 |
| Activation Quantization | 2048 |
| Index Distribution Calculation | 1024 |
| Reduction | 2304 |
| Merge | 256 |

### 5.1 Clustering Unit：激活索引生成

#### 5.1.1 功能

将 FP16 activation `x` 映射到最近的 activation centroid，输出 `a_idx`。

论文定义边界：

\[
b_i = \frac{c_i+c_{i+1}}{2}
\]

若：

\[
x \in [b_{i-1}, b_i)
\]

则输出 index `i`。

#### 5.1.2 RTL 输入输出

输入：

- `clk`, `rst_n`
- `in_valid`
- `fp16_x[15:0]`
- `codebook_base` 或 codebook read data
- `centroid[0:ACT_CENTROIDS-1]`
- `mode_a_bits`：3-bit 或 4-bit 激活量化模式

输出：

- `out_valid`
- `a_idx[A_IDX_W-1:0]`
- `q_x_fp16[15:0]`，可选，用于 error residual
- `ready`

#### 5.1.3 RTL 结构

```text
FP16 x
  │
  ├── boundary generator / boundary LUT
  │       b_i = (c_i + c_{i+1}) / 2
  │
  └── binary search comparator tree
          ├── compare x < b_mid
          ├── select left/right interval
          └── encode cluster index
```

#### 5.1.4 实现要求

- 支持 W4A4：16 个 centroids、15 个 boundaries、4 级 binary search。
- 支持 W4A3：8 个 centroids、7 个 boundaries、3 级 binary search。
- 边界值可在 layer/token 开始时预计算并写入 `boundary_regfile`，避免每个 activation 都计算一次。
- centroids 必须保持单调排序；若训练侧未排序，加载 codebook 前必须排序并重映射 index。
- `x < b_i` 的 FP16 comparator 需要处理符号、指数、尾数。
- 默认 activation 为有限值；如出现 NaN，建议通过断言捕获，或固定映射到 index 0。
- 对 `x < b_0` 输出 index 0；对 `x >= b_last` 输出最大 index。
- 支持 `valid/ready`，允许 Output Buffer 读端口拥塞时暂停。
- 输出的 `a_idx` 写入 Activation Index Buffer，同时可供 Error Calculation Unit 复用。

#### 5.1.5 推荐状态机

```text
IDLE
  -> LOAD_CODEBOOK
  -> BUILD_BOUNDARIES
  -> STREAM_COMPARE
  -> DRAIN
  -> DONE
```

---

### 5.2 Activation Index Buffer 与 Broadcast

#### 5.2.1 功能

存储每个 token 的 activation indices，并广播给所有 PE Lines。

#### 5.2.2 容量

论文配置：16 KB / chip。

#### 5.2.3 RTL 要求

- 写端：来自 Clustering Units。
- 读端：由 Memory Controller 控制，按 K 维顺序广播。
- 对 W4A4，每个 index 4 bit；对 W4A3，每个 index 3 bit，可选择 packed memory 或对齐到 4 bit。
- 推荐采用 banked SRAM，支持：
  - 多 Clustering Unit 并行写
  - 广播端连续读
  - outlier branch 根据 channel index 读取 `a_idx[ch]`
- 需要在读出后对 16 条 PE Line fanout 做寄存器分级，避免大扇出造成 timing violation。

---

### 5.3 Concat Unit

#### 5.3.1 功能

每个 Concat Unit 接收一个 activation index 和一个 weight index，将二者拼接为 concat index。

#### 5.3.2 论文配置

- 每条 PE Line 有 4096 个 Concat Units。
- 输入为两个 4-bit indices，输出存入 8-bit register。

#### 5.3.3 RTL 结构

```text
a_idx[A_IDX_W-1:0] ─┐
                    ├── concat ── concat_idx_reg[CP_IDX_W-1:0]
w_idx[W_IDX_W-1:0] ─┘
```

#### 5.3.4 RTL 要求

- `CP_IDX_W = A_IDX_W + W_IDX_W`。
- W4A4 输出 8 bit；W4A3 输出 7 bit。
- 支持 clock enable，只有 `in_valid && in_ready` 时锁存。
- 支持 PE Line 内 4096 路并行或分时展开。若完整 4096 路并行，需强制进行 physical hierarchy 和 local clock gating。
- 与 Weight Index Buffer 的读出顺序严格对齐：`a_idx[k]` 必须与 `w_idx[k,n]` 同 cycle 到达。
- 推荐输出寄存器后接 Index Counter 分组网络，每 16 个 concat index 组成一个 counter input group。

#### 5.3.5 最小 RTL 示例

```systemverilog
module concat_unit #(
    parameter int A_IDX_W = 4,
    parameter int W_IDX_W = 4
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         en,
    input  logic [A_IDX_W-1:0]           a_idx_i,
    input  logic [W_IDX_W-1:0]           w_idx_i,
    output logic [A_IDX_W+W_IDX_W-1:0]   concat_idx_o
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            concat_idx_o <= '0;
        end else if (en) begin
            concat_idx_o <= {a_idx_i, w_idx_i};
        end
    end
endmodule
```

---

### 5.4 Index Counter

#### 5.4.1 功能

统计一组 concat indices 中每个 unique concat index 出现的次数。

论文中的 Index Counter：

- concat indices 并行 decode 成 one-hot vectors。
- bit counters 计算 one-hot matrix 的 row-wise sums。
- 采用 16-input 设计。
- 每条 PE Line 集成 32 个 Index Counters。

#### 5.4.2 输入输出

输入：

- `idx_i[16]`，每个宽度 `CP_IDX_W`
- `idx_valid`

输出：

- `local_count[CP_ENTRIES]`，每个计数宽度 `LOCAL_COUNT_W = clog2(17) = 5`
- `count_valid`

#### 5.4.3 RTL 结构

```text
16 concat indices
    │
    ├── one-hot decoder 0 ─┐
    ├── one-hot decoder 1 ─┤
    ├── ...               ├── row-wise popcount / bit counter
    └── one-hot decoder15 ─┘
                              │
                              └── local_count[0:CP_ENTRIES-1]
```

#### 5.4.4 One-hot decoder 要求

对于第 `t` 个输入 index：

```systemverilog
onehot[t][idx_i[t]] = 1'b1;
```

其余 bit 为 0。

W4A4 时，one-hot 宽度 256；W4A3 时 one-hot 宽度 128。

#### 5.4.5 Bit counter / popcount 要求

对每个 row `j`：

```text
local_count[j] = sum_{t=0}^{15} onehot[t][j]
```

- 最大值 16，因此 5 bit 足够。
- 推荐用 compressor tree 或平衡 adder tree。
- 对 256 rows 的并行 popcount 面积较大，需综合后检查；若面积/功耗过高，可采用 time-multiplexed counter，但会改变 pipeline latency。

#### 5.4.6 Histogram Accumulator

Index Counter 仅对 16 个输入产生 local counts。PE Line 需要把 32 个 Index Counter 和多个 cycle 的结果累加成完整 histogram：

```text
hist[j] += sum_{c=0}^{31} local_count_c[j]
```

RTL 要求：

- `hist[j]` 计数宽度至少 `ceil(log2(K+1))`。
- 每个输出通道/tile 开始时清零。
- 需要支持 `hist_clear`、`hist_accumulate_en`、`hist_read_en`。
- 对 256 entries 的 histogram，推荐分 bank 存储，或者寄存器阵列实现以满足 500 MHz。
- 若使用 SRAM 存 histogram，需要解决 32 个 local counter 同时写同一 address 的多写口问题；建议使用寄存器阵列 + adder tree，或分阶段 reduction。

#### 5.4.7 推荐分层实现

```text
Level 0: 32 个 index_counter_16，各自产生 256×5-bit local_count
Level 1: 对 32 个 local_count[j] 做 adder tree，得到 cycle_count[j]
Level 2: hist[j] <= hist[j] + cycle_count[j]
Level 3: reduction 阶段读出 hist[j]
```

---

### 5.5 Cartesian Product LUT

#### 5.5.1 功能

存储所有 activation centroid 与 weight centroid 的乘积：

\[
\text{CP\_LUT}[{a\_idx,w\_idx}] = C_A[a\_idx] \times C_W[w\_idx]
\]

#### 5.5.2 容量

- W4A4：256 entries × 16 bit = 512 B，仅 Cartesian Product。
- W4A3：128 entries × 16 bit = 256 B。
- 论文中 LUT 总容量为 2 KB / chip，同时还存 activation codebook 和 weight codebook。

#### 5.5.3 RTL 要求

- 支持配置加载：layer/token 开始前由 Memory Controller 或 host 写入。
- 支持 MAC Tree 每 cycle 读取最多 32 个 entries。
- 若单 bank SRAM 无法提供 32 read ports，需采用：
  - LUT replication；或
  - 32-bank interleaving；或
  - 一次读出连续 32 entries 的 wide SRAM；或
  - 将 LUT 存为 register file。
- CP_LUT address 等于 concat index。
- W4A3 下高位无效地址不可读，或映射为 0。

#### 5.5.4 LUT memory map 建议

```text
0x000 - 0x1FF : Cartesian Product LUT, W4A4, 256 × FP16 = 512 B
0x200 - 0x23F : Activation Codebook, 16 × FP16 + padding
0x240 - 0x27F : Weight Codebook, 16 × FP16 + padding
0x280 - 0x2FF : Boundary LUT, 15 × FP16 + padding, optional
0x300 - ...   : scale factors / metadata / reserved
```

> 注意：论文说明权重采用 per-output-channel scaling factor。RTL 必须明确 scaling factor 存放位置。可放入独立 scale buffer，也可在 weight codebook/dequant path 中支持 `scale[n]`。

---

### 5.6 MAC Tree / Weighted-Sum Reduction

#### 5.6.1 功能

计算：

\[
Y^*[n] = \sum_j \text{hist}[j] \times \text{CP\_LUT}[j]
\]

论文配置：每条 PE Line 一个 32-input FP16 MAC Tree。

#### 5.6.2 输入输出

输入：

- `count_i[31:0]`：32 个 histogram count
- `lut_val_i[31:0]`：32 个 FP16 CP_LUT values
- `acc_clear`
- `in_valid`

输出：

- `partial_sum_o` 或 `final_sum_o`
- `out_valid`

#### 5.6.3 RTL 结构

```text
32 lanes:
    count[j] ─ int-to-fp ─┐
                          ├── FP16 multiply ─┐
    lut[j]  ──────────────┘                  │
                                             ├── FP adder tree ─ accumulator
    ...                                      │
```

#### 5.6.4 计数乘法实现选择

`count × FP16_lut` 可有三种实现：

1. **int-to-FP16 + FP16 multiplier**：实现简单，面积较大。
2. **FP16 exponent/mantissa scaling**：利用 count 为非负整数，设计专用 int×FP multiplier。
3. **固定点/扩展定点累加**：将 LUT entry 转为内部定点格式；需量化误差分析。

论文称为 FP16 MAC Tree，建议先采用方案 1 作为功能正确版本，再优化。

#### 5.6.5 Reduction 调度

W4A4 有 256 个 CP entries，32-input MAC Tree 每次处理 32 个 entries：

```text
pass 0: hist[0:31]
pass 1: hist[32:63]
...
pass 7: hist[224:255]
```

然后对 8 个 partial sums 累加得到最终 `Y_main`。

W4A3 有 128 entries，共 4 pass。

---

## 6. Outlier 分支 RTL 要求

Outlier 分支执行动态 top-k 检测、residual 计算、权重反量化、FP16 error compensation。论文流程：

1. Orizuru 从 Output Buffer 读取 FP16 activation，动态识别 outlier value 和 channel index。
2. 根据 outlier channel index，从 Weight Index Buffer 读取对应 input channel 的 weight indices。
3. Dequantization Unit 将 weight index 映射为 FP16 weight。
4. Error Calculation Unit 计算 residual：`A_outlier - Q(A_outlier)`。
5. FP16 MAC Units 计算 `residual × dequantized_weight` 并累加。
6. 将 error compensation result 与 main branch result merge。

论文 Fig. 14 给出 outlier branch 参考 cycle：

| 阶段 | 论文 cycle |
|---|---:|
| Outlier Detection | 1344 |
| Error Compensation | 1536 |

---

### 6.1 Orizuru：动态 top-k max/min 检测单元

#### 6.1.1 功能

从一个 activation token 中检测：

- top-k largest activations
- bottom-k smallest activations

并输出：

- `outlier_value_fp16`
- `outlier_channel_idx`
- `outlier_type`：max-side 或 min-side

论文默认算法中，top 0.5% largest 和 bottom 0.5% smallest 被保留为 FP16。对 K=4096，单侧 outlier 数量约为 20.48，工程实现需明确取整策略，建议：

```text
k_each_side = ceil(K * 0.005)
```

#### 6.1.2 Orizuru16 单元结构

论文 Table II 配置为 273 个 16-input Orizuru Units / chip。单个 `orizuru16` 推荐结构：

```text
16 FP16 inputs
    │
    ├── max tree: complete binary tournament tree
    │       ├── FP16 comparators
    │       ├── bit buffers
    │       ├── 2-to-1 MUX nodes
    │       └── mask vector
    │
    └── min tree: complete binary tournament tree
            ├── shares leaf values
            ├── reuses reversed bottom-level max comparison results
            ├── independent bit buffers
            └── independent mask vector
```

#### 6.1.3 Max tree RTL 定义

对于 N=16：

- `L = log2(16) = 4`
- 非叶节点数：15
- 叶值：16 个 FP16 activation
- 每个非叶节点包含：
  - 1-bit selector buffer
  - 2-to-1 MUX
  - 初始化/维护时需要 FP16 comparator

Max tree selector：

```text
sel = 0 -> 选择左 child
sel = 1 -> 选择右 child
```

Max tree 中 selector 指向较大 child。root MUX 输出当前最大值。

#### 6.1.4 Min tree RTL 定义

与 max tree 对称，selector 指向较小 child。root MUX 输出当前最小值。

#### 6.1.5 FP16 min/max comparator 实现要求

输入：

```text
a[15:0] = {sign_a, exp_a[4:0], frac_a[9:0]}
b[15:0] = {sign_b, exp_b[4:0], frac_b[9:0]}
```

比较规则：

1. 若 `a` 或 `b` 被 mask 掉，则被 mask 的值视为不可用：
   - max tree 中视为 `-inf`
   - min tree 中视为 `+inf`
2. 若符号不同：
   - 正数 > 负数
   - `+0` 与 `-0` 按 tie 处理，固定选左
3. 若同为正数：
   - `{exp, frac}` 大者更大
4. 若同为负数：
   - `{exp, frac}` 小者数值更大
5. 若完全相等：
   - max tree 选左 child 作为 larger
   - min tree 选左 child 作为 smaller
6. NaN 处理：论文未规定。建议训练/运行时保证无 NaN；RTL 加 assertion。若必须容错，建议 NaN 在 max/min 中均按 unavailable 处理。

推荐 comparator 输出：

```systemverilog
typedef struct packed {
    logic a_gt_b;
    logic a_lt_b;
    logic eq;
    logic select_right_for_max;
    logic select_right_for_min;
} fp16_cmp_result_t;
```

#### 6.1.6 Orizuru 初始化

初始化流程：

```text
Level 3: 比较 16 个 leaves，得到 8 个 selector
Level 2: 比较 8 个 winners，得到 4 个 selector
Level 1: 比较 4 个 winners，得到 2 个 selector
Level 0: 比较 2 个 winners，得到 root selector
```

论文指出，N-input tree 初始化 max/min tree 时，max tree 需要 `N-1` 次 FP16 comparison。min tree 可复用 max tree 最底层比较结果的反向结果，从而跳过底层比较，降低初始化比较量。

#### 6.1.7 Pop 与 index recovery

Max 或 min value 在初始化完成后从 root 读出。index recovery 不需要比较，只需沿 root 到 leaf 读取 selector bits：

```text
path_bits = {sel_level0, sel_level1, sel_level2, sel_level3}
local_index = path_bits
```

对于 `orizuru16`，`local_index` 为 4 bit。全局 channel index：

```text
global_channel_idx = group_base + local_index
```

若使用层级 Orizuru forest，则还需要把上层 path 与下层 local index 拼接。

#### 6.1.8 Tree maintenance

Pop 出某个元素后：

1. 设置对应 mask bit 为 0。
2. 在 max tree 中，该 leaf 维护时视为 `-inf`。
3. 在 min tree 中，该 leaf 维护时视为 `+inf`。
4. 只更新该 leaf 到 root 路径上的祖先节点。
5. 每层执行一次比较，因此单次 maintenance 需要 `log2(N)` 次顺序比较。

对 `orizuru16`，一次 maintenance 为 4 次比较。

#### 6.1.9 Tie-breaking

论文明确指出：当 FP16 activation 出现相等值时，为保证每次输出恰好 k 个 outliers：

- max tree 中固定选择左 child 为 larger。
- min tree 中固定选择左 child 为 smaller。

RTL comparator 必须可重复、确定性地实现这一规则。

#### 6.1.10 Orizuru 比较次数

论文给出成本：

\[
1.5N + 2k\log_2N
\]

用于从 N 个输入中取 k 个最大值和 k 个最小值。

#### 6.1.11 273 个 Orizuru16 的层级组织建议

论文只给出 273 个 16-input Orizuru Units / chip，未详细解释层级连接。对 K=4096，273 的自然分解是：

```text
256 + 16 + 1 = 273
```

因此推荐实现为三级 16-way Orizuru forest：

```text
Level 0: 256 个 Orizuru16，覆盖 4096 个 activation，每个处理 16 个元素
Level 1: 16 个 Orizuru16，处理 Level 0 的候选输出
Level 2: 1 个 Orizuru16，处理 Level 1 的候选输出，给出 global max/min
```

实现建议：

- Level 0 每个 unit 维护本地 16 元素 max/min tree。
- Level 1/2 的输入是下层当前 winner value。
- 当 Level 2 pop 出 global winner 后，反向发送 `pop_ack` 到对应 Level 1 和 Level 0 unit，触发下层 maintenance。
- 下层 winner 更新后，上层相应输入值也更新，并执行上层 maintenance。
- 对 top-k，需要重复上述过程 k 次。
- 该层级实现是对论文 Table II 数量的合理推断，具体需与作者实现或 cycle-accurate simulator 对齐。

#### 6.1.12 Orizuru16 推荐状态机

```text
IDLE
  -> LOAD_INPUTS
  -> INIT_MAX_BOTTOM
  -> INIT_MAX_UP
  -> INIT_MIN_REUSE_BOTTOM
  -> INIT_MIN_UP
  -> OUTPUT_MAX_OR_MIN
  -> WAIT_POP_ACK
  -> MAINTAIN_PATH
  -> DONE_OR_NEXT_POP
```

---

### 6.2 Error Calculation Unit

#### 6.2.1 功能

计算 activation outlier 的 residual：

\[
\text{residual} = A_\text{outlier} - Q(A_\text{outlier})
\]

其中：

\[
Q(A_\text{outlier}) = C_A[a\_idx[channel]]
\]

#### 6.2.2 RTL 输入输出

输入：

- `outlier_valid`
- `outlier_value_fp16[15:0]`
- `outlier_channel_idx`
- `a_idx[channel]`，来自 Activation Index Buffer，或由本地 Clustering Unit 重新计算
- `activation_codebook[a_idx]`

输出：

- `residual_valid`
- `residual_fp16[15:0]`
- `channel_idx`

#### 6.2.3 实现要求

- 推荐复用主分支生成的 `a_idx[channel]`，避免重复 clustering。
- 若 outlier branch 先于 activation quantization 完成，需：
  - 等待 `a_idx` 可用；或
  - 使用本地 comparator tree 计算 outlier 的 nearest centroid。
- 使用 FP16 subtracter。
- residual 应带 channel index 一起进入 error compensation pipeline。

---

### 6.3 Dequantization Unit

#### 6.3.1 功能

将 outlier channel 对应的一行 weight indices 反量化为 FP16 weights，用于 residual × weight。

\[
W_{fp16}[ch,n] = C_W[w\_idx[ch,n]] \times scale[n]
\]

论文明确说明权重采用 per-output-channel scaling factor，因此 dequantization path 必须支持 output-channel scale。

#### 6.3.2 输入输出

输入：

- `w_idx_vec`：来自 Weight Index Buffer 的若干 weight index
- `weight_codebook`
- `scale[n]`，若使用 per-output-channel scale
- `channel_idx`

输出：

- `w_fp16_vec`
- `valid`

#### 6.3.3 RTL 要求

- 1 个 Dequant Unit / PE Line。
- 支持从 Weight Index Buffer 读取 outlier channel 对应的 weight indices。
- W4A4 默认每个 weight index 4 bit。
- 如果 scale 在训练/预处理时已经折叠进 codebook 或 CP_LUT，则 RTL 可省略 scale multiplier；否则必须实现 `centroid × scale[n]`。
- 输出带有输出通道位置，以便 error MAC 累加到正确 partial sum。

---

### 6.4 FP16 Error Compensation MAC Units

#### 6.4.1 功能

计算：

\[
Y'[n] += residual[ch] \times W_{fp16}[ch,n]
\]

论文配置：每条 PE Line 8 个 FP16 MAC Units。

#### 6.4.2 RTL 要求

- 输入 residual 可广播到 PE Line 内 8 个 MAC lanes。
- 每个 MAC lane 从 Dequant Unit 接收一个 `w_fp16`。
- 累加器可以是 FP16 或更高精度；建议内部至少 FP32 accumulator，以降低 residual 累加误差。
- 支持 `acc_clear`、`acc_en`、`acc_flush`。
- 支持多个 outlier sequential accumulation。
- 输出写入 Output Buffer 或 PE Line local result buffer。
- 最终与 main branch `Y_main` 做 merge。

---

### 6.5 Merge Unit

#### 6.5.1 功能

计算最终输出：

\[
Y = Y^* + Y'
\]

论文 Fig. 14 中 Merge 为 256 cycles。

#### 6.5.2 RTL 要求

- 支持 main branch 先完成或 outlier branch 先完成两种情况。
- 需要 result valid bitmap 或 tile done flag。
- 若 outlier branch 先完成，写入 Output Buffer 等待 main result。
- 若 main branch 先完成，写入 Output Buffer 等待 error result。
- Merge 时执行 FP16/FP32 add，输出格式按下一层 activation 要求存回 Output Buffer。

---

## 7. 存储系统与片上互连 RTL 要求

### 7.1 Output Buffer

论文配置：64 KB / chip。

功能：

- 存当前 layer 输入 activation。
- 存 main branch partial/final result。
- 存 outlier branch error compensation result。
- 存 merge 后输出 activation。

RTL 要求：

- 至少支持 Clustering Units 和 Orizuru 并行读取 FP16 activation。
- 支持 PE Lines / merge unit 写回。
- 建议 banked SRAM，多端口通过 banking + arbitration 实现。
- 读写冲突必须由 Memory Controller 消解。

### 7.2 Weight Index Buffer

论文配置：2 KB / PE Line。

功能：

- 存当前 tile 的 quantized weight indices。
- 主分支供 Concat Units 使用。
- Outlier 分支根据 outlier channel index 读取对应 input channel 的 weight index。

RTL 要求：

- 支持 packed 4-bit weight indices。
- 主分支高带宽顺序读。
- outlier 分支随机/半随机 channel read。
- 建议按 K 维和输出通道 lane 做 banking，避免主分支和 outlier 分支端口冲突。
- 支持双缓冲：一组计算，一组从 HBM 预取。

### 7.3 Activation Index Buffer

论文配置：16 KB / chip。

功能：

- 存 Clustering Units 输出的 `a_idx[k]`。
- 主分支按 K 顺序广播。
- Error Calculation Unit 根据 outlier channel index 读取对应 index。

RTL 要求：

- W4A3/W4A4 可配置 packing。
- 支持按 token/layer 清除或覆盖。
- 若 outlier branch 复用主分支 index，需保证 read-after-write 正确。

### 7.4 LUT / Codebook Storage

论文配置：2 KB / chip。

内容：

- Cartesian Product LUT
- Activation Codebook
- Weight Codebook
- 可选 Boundary LUT
- 可选 scale/metadata

RTL 要求：

- 配置加载端口：host/HBM -> LUT。
- reduction 多读端口：供 MAC Tree 批量读 CP entries。
- clustering/error/dequant 多读端口：供 activation/weight codebook lookup。
- 小容量下建议用 register file 或多 bank SRAM。

### 7.5 On-Chip Interconnect

功能：

- 连接 HBM controller、Output Buffer、Activation Index Buffer、LUT、PE Lines、Clustering Units、Orizuru、Functional Unit。

RTL 要求：

- 支持 activation index broadcast。
- 支持 weight tile DMA 到各 PE Line。
- 支持 result write-back。
- 支持 backpressure。
- 需要优先级策略：
  1. 正在执行 pipeline 的关键读
  2. result write-back
  3. HBM prefetch
  4. configuration load

---

## 8. 控制器、流水线与调度 RTL 要求

### 8.1 Memory Controller / Global Scheduler

功能：

- 管理 HBM 与片上 buffer。
- 发送 layer/tile command。
- 同步主分支和 outlier 分支。
- 维持 Fig. 14 所示 pipeline。

### 8.2 Command descriptor 建议

```systemverilog
typedef struct packed {
    logic [31:0] layer_id;
    logic [31:0] token_id;
    logic [15:0] K;
    logic [15:0] N;
    logic [3:0]  w_bits;
    logic [3:0]  a_bits;
    logic [15:0] outlier_k_each_side;
    logic [63:0] hbm_weight_idx_base;
    logic [63:0] hbm_codebook_base;
    logic [63:0] hbm_output_base;
    logic        use_dynamic_outlier;
    logic        use_scale;
} oasis_cmd_t;
```

### 8.3 Global FSM 建议

```text
RESET
  -> IDLE
  -> LOAD_CODEBOOK_AND_LUT
  -> LOAD_WEIGHT_TILE
  -> READ_ACTIVATION
  -> START_MAIN_AND_OUTLIER
  -> MAIN_ACT_QUANT
  -> MAIN_CONCAT
  -> MAIN_INDEX_COUNT
  -> MAIN_REDUCTION
  -> OUTLIER_DETECT
  -> OUTLIER_ERROR_COMP
  -> WAIT_BOTH_BRANCHES
  -> MERGE
  -> WRITEBACK
  -> NEXT_TILE_OR_DONE
```

主分支和 outlier 分支应为并行子 FSM，而不是严格串行 FSM。

### 8.4 Pipeline valid/ready 约束

所有模块均建议支持 ready/valid：

```text
producer_valid && consumer_ready -> transfer
```

关键通道：

- Output Buffer -> Clustering Unit
- Clustering Unit -> Activation Index Buffer
- Activation Index Buffer -> Broadcast -> PE Lines
- Weight Index Buffer -> Concat Units
- Concat Units -> Index Counters
- Histogram -> MAC Tree
- Orizuru -> Error Calc / Dequant
- Dequant/Error Calc -> Error MACs
- Main/Error result -> Merge

### 8.5 分支同步

需要以下 done 信号：

```text
main_result_valid[tile]
err_result_valid[tile]
merge_ready[tile]
```

Merge 条件：

```text
if main_result_valid && err_result_valid:
    merge
```

若 outlier_k=0，可直接令 `err_result=0`，`err_result_valid=1`。

---

## 9. 模块级接口建议

本节给出可用于 SystemVerilog 实现的接口草案。

### 9.1 `oasis_top`

```systemverilog
module oasis_top #(
    parameter int PE_LINES = 16,
    parameter int FP16_W   = 16
) (
    input  logic         clk,
    input  logic         rst_n,

    // Host/control interface
    input  logic         cmd_valid,
    output logic         cmd_ready,
    input  oasis_cmd_t   cmd_i,
    output logic         done_valid,
    output logic [31:0]  status_o,

    // HBM/AXI-like interface, simplified
    output logic         mem_rd_valid,
    input  logic         mem_rd_ready,
    output logic [63:0]  mem_rd_addr,
    output logic [31:0]  mem_rd_len,
    input  logic         mem_r_valid,
    input  logic [511:0] mem_r_data,

    output logic         mem_wr_valid,
    input  logic         mem_wr_ready,
    output logic [63:0]  mem_wr_addr,
    output logic [511:0] mem_wr_data
);
endmodule
```

### 9.2 `pe_line`

```systemverilog
module pe_line #(
    parameter int CONCAT_PER_LINE      = 4096,
    parameter int INDEX_COUNTERS_LINE  = 32,
    parameter int A_IDX_W              = 4,
    parameter int W_IDX_W              = 4,
    parameter int FP16_W               = 16
) (
    input  logic clk,
    input  logic rst_n,

    // Main branch activation index stream
    input  logic                       aidx_valid,
    output logic                       aidx_ready,
    input  logic [A_IDX_W-1:0]         aidx_i,
    input  logic [CHANNEL_IDX_W-1:0]   k_idx_i,

    // Weight index buffer load/read
    input  logic                       wbuf_wr_en,
    input  logic [15:0]                wbuf_wr_addr,
    input  logic [127:0]               wbuf_wr_data,

    // LUT read side for reduction
    output logic                       lut_req_valid,
    output logic [CP_IDX_W-1:0]        lut_req_addr [MAC_TREE_INPUTS],
    input  logic [FP16_W-1:0]          lut_rd_data  [MAC_TREE_INPUTS],

    // Outlier branch
    input  logic                       outlier_valid,
    input  logic [CHANNEL_IDX_W-1:0]   outlier_ch_i,
    input  logic [FP16_W-1:0]          residual_i,

    // Result
    output logic                       main_result_valid,
    output logic [FP16_W-1:0]          main_result_o,
    output logic                       err_result_valid,
    output logic [FP16_W-1:0]          err_result_o
);
endmodule
```

### 9.3 `index_counter_16`

```systemverilog
module index_counter_16 #(
    parameter int CP_IDX_W    = 8,
    parameter int CP_ENTRIES  = 256,
    parameter int INPUTS      = 16,
    parameter int LOCAL_CNT_W = 5
) (
    input  logic clk,
    input  logic rst_n,
    input  logic in_valid,
    input  logic [CP_IDX_W-1:0] idx_i [INPUTS],
    output logic out_valid,
    output logic [LOCAL_CNT_W-1:0] local_count_o [CP_ENTRIES]
);
endmodule
```

### 9.4 `clustering_unit`

```systemverilog
module clustering_unit #(
    parameter int FP16_W       = 16,
    parameter int A_IDX_W      = 4,
    parameter int ACT_CENTROIDS = (1 << A_IDX_W)
) (
    input  logic clk,
    input  logic rst_n,
    input  logic in_valid,
    output logic in_ready,
    input  logic [FP16_W-1:0] x_i,

    input  logic [FP16_W-1:0] centroid_i [ACT_CENTROIDS],
    input  logic [FP16_W-1:0] boundary_i [ACT_CENTROIDS-1],

    output logic out_valid,
    input  logic out_ready,
    output logic [A_IDX_W-1:0] a_idx_o,
    output logic [FP16_W-1:0]  q_x_o
);
endmodule
```

### 9.5 `orizuru16`

```systemverilog
module orizuru16 #(
    parameter int FP16_W = 16,
    parameter int N      = 16,
    parameter int IDX_W  = 4
) (
    input  logic clk,
    input  logic rst_n,

    input  logic load_valid,
    input  logic [FP16_W-1:0] x_i [N],
    input  logic [CHANNEL_IDX_W-1:0] base_idx_i,

    input  logic start_init,
    output logic init_done,

    input  logic pop_max_req,
    input  logic pop_min_req,
    output logic pop_valid,
    output logic pop_is_max,
    output logic [FP16_W-1:0] pop_value_o,
    output logic [CHANNEL_IDX_W-1:0] pop_channel_idx_o,

    input  logic maintain_req,
    output logic maintain_done
);
endmodule
```

### 9.6 `fp16_minmax_cmp`

```systemverilog
module fp16_minmax_cmp (
    input  logic [15:0] a_i,
    input  logic [15:0] b_i,
    input  logic        a_valid_i,
    input  logic        b_valid_i,
    output logic        select_right_for_max_o,
    output logic        select_right_for_min_o,
    output logic        equal_o
);
endmodule
```

### 9.7 `error_calc_unit`

```systemverilog
module error_calc_unit #(
    parameter int FP16_W  = 16,
    parameter int A_IDX_W = 4
) (
    input  logic clk,
    input  logic rst_n,

    input  logic in_valid,
    output logic in_ready,
    input  logic [FP16_W-1:0] outlier_value_i,
    input  logic [CHANNEL_IDX_W-1:0] outlier_ch_i,
    input  logic [A_IDX_W-1:0] a_idx_i,
    input  logic [FP16_W-1:0] activation_centroid_i,

    output logic out_valid,
    input  logic out_ready,
    output logic [FP16_W-1:0] residual_o,
    output logic [CHANNEL_IDX_W-1:0] outlier_ch_o
);
endmodule
```

### 9.8 `mac_tree32`

```systemverilog
module mac_tree32 #(
    parameter int FP16_W   = 16,
    parameter int COUNT_W  = 16,
    parameter int LANES    = 32
) (
    input  logic clk,
    input  logic rst_n,
    input  logic clear_i,
    input  logic in_valid,
    input  logic [COUNT_W-1:0] count_i [LANES],
    input  logic [FP16_W-1:0]  lut_val_i [LANES],
    output logic out_valid,
    output logic [FP16_W-1:0]  sum_o
);
endmodule
```

---

## 10. 精度、异常值与 corner case 处理

### 10.1 FP16 特殊值

论文没有给出 NaN/Inf 处理细节。RTL 应明确设计策略：

| 情况 | 推荐处理 |
|---|---|
| NaN activation | assert 或映射为 0/index 0 |
| +Inf activation | clustering 映射到最大 centroid，max tree 可选为最大 |
| -Inf activation | clustering 映射到最小 centroid，min tree 可选为最小 |
| +0/-0 | comparator 视为相等，tie 选左 |
| subnormal | 支持 IEEE-754 半精度，或在前处理 flush-to-zero |

### 10.2 Outlier k 取整

对单侧 outlier 数：

```text
k_each_side = ceil(K * outlier_percentage / 2)
```

如果论文语境为 top 0.5% largest + bottom 0.5% smallest，总 outlier 为 1%，则：

```text
k_max = ceil(K * 0.005)
k_min = ceil(K * 0.005)
```

### 10.3 重复 outlier 防止

- Max tree 和 min tree 有独立 mask。若同一元素既可能被 max tree 又可能被 min tree 选中，需定义是否允许重复。
- 对正常 K 大于 2k 的场景，最大和最小集合通常不重叠。
- RTL 应在 merge compensation 前去重，或保证 k 设置不会导致重叠。

### 10.4 Histogram overflow

`hist[j]` 最大值为 K，计数宽度必须满足：

```systemverilog
COUNT_W >= $clog2(K_MAX + 1)
```

### 10.5 CP_LUT 地址越界

- W4A3 模式下 CP_IDX_W=7，实际 LUT entries=128。
- 若固定 8-bit concat pipeline，A3 模式下高位应强制为 0 或禁用无效 entries。

---

## 11. 验证计划与 golden model

### 11.1 模块级验证

#### Concat Unit

- Exhaustive test all `a_idx` and `w_idx`.
- W4A4：16×16 = 256 cases。
- W4A3：8×16 = 128 cases。

#### Index Counter

测试：

- 16 个输入全相同。
- 16 个输入全不同。
- 随机输入。
- W4A4/W4A3。
- 与 Python golden `np.bincount` 对比。

Golden：

```python
hist = np.bincount(concat_indices, minlength=CP_ENTRIES)
```

#### Clustering Unit

测试：

- x 小于最小 boundary。
- x 等于 boundary。
- x 位于 boundary 之间。
- x 大于最大 boundary。
- 负数、正数、零、subnormal。

Golden：

```python
idx = argmin_k((x - centroid[k])**2)
```

若 boundary tie，需与 RTL 比较方向一致。

#### Orizuru

测试：

- 单调递增输入。
- 单调递减输入。
- 全相等输入。
- 包含重复最大/最小。
- 包含负数和正数。
- mask 后重新 pop。
- 连续 pop top-k。
- max/min tie 固定选择左 child。

Golden：

```python
max_indices = stable_argsort(x, descending=True, tie='left')[:k]
min_indices = stable_argsort(x, ascending=True, tie='left')[:k]
```

#### MAC Tree

测试：

- count 全 0。
- 单个 count 非 0。
- 随机 hist + LUT。
- 与 FP32 golden 对比，允许 FP16 rounding tolerance。

### 11.2 系统级验证

完整 GEMM golden：

```python
# main branch
cp_idx = (a_idx << W_IDX_W) | w_idx
hist = np.bincount(cp_idx, minlength=CP_ENTRIES)
y_main = sum(hist[j] * cp_lut[j] for j in range(CP_ENTRIES))

# outlier branch
y_err = 0
for ch in outlier_channels:
    residual = A[ch] - A_codebook[a_idx[ch]]
    for n in output_channels:
        w_fp = W_codebook[w_idx[ch, n]] * scale[n]
        y_err[n] += residual * w_fp

Y = y_main + y_err
```

### 11.3 Pipeline 验证

- 验证 main branch 先完成。
- 验证 outlier branch 先完成。
- 验证 0% outlier。
- 验证 1% outlier。
- 验证 10% outlier，此时 outlier branch 可能成为瓶颈。
- 验证 `valid/ready` 随机 backpressure。

### 11.4 性能计数器

建议加入硬件 performance counters：

- activation quantization cycles
- concat cycles
- index count cycles
- reduction cycles
- outlier detection cycles
- error compensation cycles
- merge cycles
- LUT read count
- Weight Index Buffer read count
- HBM bytes read/write
- branch stall cycles

---

## 12. 综合、时序、面积功耗实现要求

### 12.1 目标

论文中核心逻辑在 TSMC 28 nm standard cell library 下综合，目标频率为 500 MHz。RTL 实现建议以 500 MHz 为初始 timing target。

### 12.2 Timing-critical 模块

高风险路径：

1. Index Counter 的 one-hot + 256-row popcount。
2. Histogram 32-counter 汇总加法树。
3. FP16 MAC Tree 32-input reduction。
4. Orizuru FP16 comparator + MUX tree。
5. Activation index broadcast 的高扇出网络。

### 12.3 Pipelining 建议

- Concat Unit 输出必须寄存。
- Index Counter 中 one-hot decode 和 popcount 分级寄存。
- Histogram accumulation 可分两级：counter group sum -> hist update。
- MAC Tree 每 1-2 层 adder 插入 pipeline register。
- Orizuru tree 初始化可按 level sequential，降低单周期路径。
- Broadcast network 分层寄存。

### 12.4 Clock gating

推荐 clock gating：

- Concat Units 在非 main branch 计算阶段关断。
- Orizuru 在 non-outlier branch stage 关断。
- Error MACs 在 `outlier_k=0` 时完全关断。
- LUT/codebook 读端口按需 enable。
- Histogram registers 在非 accumulate/reduction 阶段关断。

### 12.5 SRAM 与寄存器选择

| 存储 | 推荐实现 |
|---|---|
| CP_LUT / codebooks | 小容量 register file 或 replicated SRAM |
| Histogram | register array 优先，方便多路并行更新 |
| Weight Index Buffer | banked SRAM，支持 packed 4-bit read |
| Activation Index Buffer | SRAM/register file 混合，取决于 K 和访问端口 |
| Output Buffer | banked SRAM |

---

## 13. 实现风险与待确认事项

### 13.1 论文未展开但 RTL 必须明确的点

1. **FP16 MAC Tree accumulator precision**  
   论文称 32-input FP16 MAC Tree，但没有说明内部累加是否 FP16、FP32 或定制格式。

2. **权重 per-output-channel scale 的硬件位置**  
   论文说明权重有 per-output-channel scaling factor。RTL 需要明确 scale 是：
   - 折叠进 CP_LUT；
   - 折叠进 weight codebook；
   - 或在 Dequant/MAC path 单独乘。

3. **273 个 Orizuru16 的确切连接方式**  
   `256 + 16 + 1 = 273` 与 K=4096 的三级 16-way tree 非常吻合，但论文没有直接给出该连接细节。实现时需与 cycle-accurate simulator 对齐。

4. **Activation centroid 是否每个 token 更新**  
   论文说 activation token-wise quantization，并且 activation centroids 离线学习。RTL 需明确每 token 的 centroids/scale 是从哪里加载，以及是否每 token 都不同。

5. **Functional Unit 的具体功能**  
   论文 Table II 列出了 Functional Unit，但没有展开内部 microarchitecture。实际实现需定义其支持的算子。

6. **NaN/Inf/subnormal 策略**  
   论文未规定，RTL 与软件前处理必须保持一致。

### 13.2 推荐最小可实现版本 MVP

为了快速验证 OASIS 数据流，建议第一版 RTL 实现如下：

- 固定 W4A4。
- 固定 K=N=4096。
- CP_LUT/codebook 用 register file。
- Histogram 用寄存器阵列。
- FP16 单元调用可综合 IP。
- Orizuru 先实现单层 `orizuru16`，再扩展到 273-unit forest。
- Error compensation 先支持固定 1% outlier。
- 使用 FP32 golden model 做端到端 bit/误差对比。

### 13.3 推荐交付物

- `rtl/concat_unit.sv`
- `rtl/index_counter_16.sv`
- `rtl/histogram_accumulator.sv`
- `rtl/clustering_unit.sv`
- `rtl/fp16_minmax_cmp.sv`
- `rtl/orizuru16.sv`
- `rtl/orizuru_forest.sv`
- `rtl/dequant_unit.sv`
- `rtl/error_calc_unit.sv`
- `rtl/mac_tree32.sv`
- `rtl/pe_line.sv`
- `rtl/oasis_top.sv`
- `tb/python/oasis_golden.py`
- `tb/sv/*_tb.sv`
- `docs/memory_map.md`
- `docs/pipeline_schedule.md`

---

## 附录 A：模块与论文图表对应关系

| RTL 模块 | 论文位置 | 说明 |
|---|---|---|
| WAQ LUT-GEMM dataflow | Fig. 6 | concat -> index distribution -> weighted sum |
| Look-ahead + error compensation | Fig. 7 | main branch 和 outlier branch 并行 |
| Overall architecture | Fig. 8 | PE Line、LUT、buffer、Orizuru、Cluster、Error Calc |
| Index Counter | Fig. 9(a) | one-hot decoder + bit counter |
| Clustering Unit | Fig. 9(b) | boundary comparison + binary search |
| Orizuru | Fig. 10 | two-fold binary trees with shared leaves |
| Hardware configuration | Table II | 模块数量、面积、功耗 |
| Pipeline cycles | Fig. 14 | 各阶段 cycle latency |
| Memory/energy breakdown | Fig. 18 | Weight Index Buffer traffic、reduction/merge energy |

---

## 附录 B：简化 RTL 实现优先级

| 优先级 | 模块 | 原因 |
|---|---|---|
| P0 | Concat Unit | 最简单，主分支基础 |
| P0 | Index Counter + Histogram | OASIS 区别于传统 GEMM 的核心 |
| P0 | CP_LUT + MAC Tree | 主分支可运行的必要条件 |
| P1 | Clustering Unit | 在线 activation index 生成 |
| P1 | Error Calc + Dequant + Error MAC | 支持 outlier compensation |
| P2 | Orizuru16 | 动态 outlier 检测 |
| P2 | Orizuru forest | 支持 K=4096 全 token top-k |
| P3 | Memory Controller + DMA | 系统集成性能 |
| P3 | Functional Unit | 论文未展开，可后置 |

