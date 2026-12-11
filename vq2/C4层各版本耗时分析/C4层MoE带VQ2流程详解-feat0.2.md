# C4 层 MoE：VQ2A8 混合量化计算与逐算子解析

分析日期：2026-11-12。本文展开 C4 Transformer 层的 MoE/FFN；C4 是注意力压缩比，与权重位宽不是同一概念。样本沿用同目录《decodeC4单层差异分析》的 A 样本，文末保留其全部 185 条 FFN 设备记录。

## 1. 一图看完整流程

```text
attention HcPost 的 residual [1,4,4096]
  └─ HcPre → RMSNorm → x [1,4096]
      ├─ Cast FP32 → router [1,256] → top-6 → 专家 ID 和路由权重
      │   └─ MoeInitRoutingV3 → 6 条 token-expert 行 [6,4096]
      │       └─ GateUp：按投影的权重类型分别处理 VQ2 / MXFP4 bank
      │           ├─ 路由元数据 → gather → 专家相关置换 → K32 MXFP8
      │           ├─ VQ2：packed index + pair LUT → mixed_w2w4_moe_ffn
      │           └─ MXFP4：FP8 × FP4 GroupedMatmul
      │           → 掩码、恢复原路由行顺序、合并 → [6,4096]
      │           → FP32 clamp / SiLU / Mul → BF16 [6,2048]
      │           → Down：按 Down 权重类型重新分 bank、准备、投影、恢复
      │           → [6,4096] → MoeFinalizeRoutingV2 加权归并 [1,4096]
      └─ 共享专家：MXFP8 GateUp → clamp/SwiGLU → MXFP8 Down
          → 与路由专家结果组合 → HcPost → [1,4,4096]
```

分叉表示逻辑依赖，不表示并发。GateUp 和 Down 的量化类型由每个专家的对应投影独立选择。同一个专家的两次投影可以不同。样本中 `mixed_w2w4_moe_ffn` 出现两次：本机桥接代码复用该算子的 **DownW2 stage 做单次投影**，GateUp 和 Down 各调用一次，中间由外部执行有界 SwiGLU。独立算子 README 描述的单次完整 FFN 接口与此 staged 桥接调用不同。

## 2. 数据口径与证据

- profiling：`C:\Users\t00958607\Desktop\profiling\vq2a8\ASCEND_PROFILER_OUTPUT-ep1c16-vq\kernel_details.csv`，device 7、stream 27。选该流第 11 个满足单 token C4 特征的候选层；attention HcPre 起点 1794448932079105.360 µs，FFN HcPre 起点 1794448932079400.751 µs，下层起点 1794448932079991.138 µs。trace 没有直接标记模型层号，不能将本样本与另一报告的推定层 8 混同。
- FFN 185 条设备 kernel 的 Duration 和为 **582.776 µs**：前处理及门控 27.850、路由专家及聚合 501.446、共享专家与输出 53.480。核耗时和不等于端到端 TPOT；单样本不能证明精度或整体性能。
- 本机代码 `D:\projects\vllm-ascend-vq2a8` 的 HEAD 为 `c33031af9a7e7fdb86301284923faa054dc1dfab`，工作区状态干净。尚未核实采样机器的 commit、二进制、checkpoint 和参数，所以下文源码细节是该版本的可核对实现，不能直接当作采样二进制的确认事实。两个自定义设备核的输入形状/dtype 为 N/A，具体专家 ID 和量化参数无法从它们还原。
- 宿主 `operator_details.csv` 中可见 `vq2a8_gs32_stage::prepare_device_routes`、`device_routes_status` 和 `project_grouped_device`；不能仅凭时间邻近把宿主调用和图回放设备核逐一绑定。

## 3. MoE 的数学形状

`x` 是一条 token 的 4096 维 FFN 输入；router 有 256 个候选专家，选择 6 个。6 是 token-expert 工作项数，并非 6 个 token。第 i 个被选专家记为 e_i、路由权重为 p_i：

```text
z_i = W_GU[e_i] x                         # 4096 = gate 2048 + up 2048
(g_i, u_i) = split(z_i)
h_i = BF16(SiLU(min(g_i, L)) * clamp(u_i, -L, L))
y_i = W_D[e_i] h_i                        # 4096
r = Σ_i p_i y_i
output = HcPost(residual, combine(r, shared(x)))
```

式子省略了投影中的量化与舍入。源码在 L>0 时对 gate 仅限制上界，对 up 限制上下界；L<=0 不裁剪。采样的实际 L 需配置验证。路由权重归一化、routed scaling 和共享分支加法的顺序依模型配置及实现，不应从未显示标量的 `Muls` 猜具体系数。

## 4. VQ2 权重格式和 A8 激活

本机 source-v3 格式 `vq2_mixed_gs32_source` 对每个专家和每个投影独立存储，逻辑矩阵形状 `[N,K]`：

| 字段 | 形状和作用 |
|---|---|
| `packed_indices` | U8 `[N/32,K/16,16,8]`；每字节两个 4-bit 索引，每个索引选择一个二维权重向量，平均每个权重值 2 bit。 |
| `codebooks` | E4M3 `[N/32,K/32,16,2]`；每个 N/K 的 32×32 tile 有 16 个二维码字，native 的 pair LUT 为 32 字节。 |
| `perm` | I32 `[K]`，加载为 I64；按专家重排输入列，使激活与对应的权重编码顺序匹配。 |
| `out_dim_scale` | U64 `[N]`，低 32 位按 FP32 解读，是每输出通道 scale；native 字段为 `row_scale_bits`。 |
| MXFP4 bank | U8 `[N,K/2]`，每字节两个 E2M1 值；E8M0 scale `[N,K/32]`，独立走 GMM。 |

例如 nibble `0xA` 选择当前 tile 的第 10 个二维码字 `(c0,c1)`，表示同一输入列中相邻两输出行的权重；与激活相乘累加，再按输出行缩放。`packed_zn` 的物理重排和 nibble 顺序以源码为准，不能把它当作逐行连续的 2 bit 标量流。参考数值语义为：

```text
x' = x[:, perm_e]
(q, s) = MXFP8_K32(x')
a[k] = E4M3(q[k]) * E8M0(s[k//32])
y[n] = BF16(Σ_k a[k] * codebook_weight_e[n,k] * out_dim_scale_e[n])
```

这是数值示意，不声称设备先在全局内存展开整张权重，也不规定硬件累加顺序。历史 producer/oracle 可能含列 scale 和 bias 等变换；不要把旧格式直接当作 source-v3 的运行时输入。真实采样 checkpoint 是否匹配仍需核实。

### 4.1 每 32 个元素的激活量化

每个专家的 VQ2 perm 可以不同，因此先按 bank 和专家重排行，再准备激活。MXFP4 bank 不传 VQ2 perm。本机 `quantize_mxfp8_k32` 的参考路径：输入先按 BF16 舍入，每 32 个数求 `amax` 并选 E8M0 二次幂 scale；缩放后再次 BF16 舍入、裁剪到 ±448、转换 E4M3FN。全零组 scale 编码为 127；指数边界处理以源码为准。输出 data `[M,K]` 为 FP8 字节，scale `[M,K/32]` 为 E8M0。不同专家置换不同时，不能默认相同 token 的不同路由行可共享量化结果。

## 5. 按样本逐段展开

### 5.1 前处理与路由（序号 42–47）

`HcPre` 汇聚四路 residual，`RmsNorm` 得 `[1,4096]`。`Cast` 转 FP32，`MatMulV3` 输入 `[1,4096];[256,4096]`，计算 256 维 router logits。`MoeGatingTopKHash` 输入 `[1,256];[256]`，未见 hash 表；名字含 Hash 不能证明此实例使用 hash 路由。`MoeInitRoutingV3` 输入 `[1,4096];[1,6]`，准备按专家排列的工作行和恢复元数据。top-k 的细节应以采样版本和算子参数为准。

### 5.2 GateUp 的 VQ2 bank（48–103）

`ClipByValueV2`、`GreaterEqual`、`LessEqual`、`LogicalAnd`、`ReduceAll`、`Equal`、`LogicalOr`、`ReduceSum` 对 256 个专家计数做比较、归约和状态合并；本机 `_apply_device` 包括数量范围、非负、resident 专家和总行数检查，但每一条 trace 不能仅凭名字唯一映射到 Python 条件。`ZerosLike`、`OnesLike`、`Fill` 初始化结果和状态。

接着三核一组：

1. `_route_metadata_kernel` 根据 bank 的 expert IDs、逻辑专家到 bank slot 的映射和计数，生成物理顺序、计数、逆映射及状态。
2. `_gather_hidden_kernel` 把逻辑行按该 bank 的物理顺序 gather；无效或填充行安全处理。
3. `_prepare_activation_kernel` 按专家 perm 重排并准备 BF16/K32 MXFP8 激活及 scale，同时给出状态。

69–85 号继续检查标志、约束和掩码并初始化输出。86 号 `mixed_w2w4_moe_ffn`（40.835 µs）与 VQ2 GateUp 投影对应。其后 `Range`、`ReduceSum`、`Less` 生成有效行，`SelectV2` 清理未计算尾部；`GreaterEqual`、`ClipByValueV2`、`GatherV2` 用逆映射恢复原逻辑行，`SelectV2` 将非该 bank 的行置零；`IsFinite`、`ReduceAll`、`LogicalAnd` 汇总状态；`Add` 写入结果。

### 5.3 GateUp 的 MXFP4 bank（104–130）

104–113 号再次生成本 bank 的路由、gather、激活准备并检查状态。114 号 `GroupedMatmul` 为 24.921 µs，输入显示 FP8 E4M3 激活 `[6,4096]`、FP4 E2M1 权重、E8M0 scale，输出 BF16。权重首维 12 是 bank 张量维度，不是本 token 选择了 12 个专家。115–128 号掩码、恢复并 `Add` 到 `[6,4096]` 结果。逻辑行属于某个 bank，恢复后的加法用于合并不同专家行，不能理解为将同一专家两份 W2/W4 矩阵结果相加。129–130 号检查 GateUp 原始输出，防止后面的裁剪掩盖 Inf/NaN。

### 5.4 有界 SwiGLU（131–138）

`Cast` 转 FP32；两次 `Slice` 将 `[6,4096]` 拆成 gate/up 各 `[6,2048]`；两次 `ClipByValueV2` 分别限制 gate 上界和 up 上下界；`Swish` 计算 `gate × sigmoid(gate)`；`Mul` 乘 up；`Cast` 回 BF16。此样本显示独立设备核，本机也提供可选 `swiglu_quant` 融合路径，不能因此把融合视作本次采样事实。

### 5.5 Down 的两个 bank（139–210）

Down 输入 `[6,2048]`，根据 **Down** 权重类型重新分组。139–161 号执行 VQ2 初始化、路由、准备和检查；162 号 `mixed_w2w4_moe_ffn` 为 22.312 µs；163–179 号清理、恢复、累加。180–189 号为 MXFP4 准备，190 号 `GroupedMatmul` 为 19.804 µs，191–204 号恢复和累加，205–210 号汇总中间激活及阶段状态。GateUp 与 Down 的专家 bank 大小和顺序可以不同；从权重维度无法还原具体路由 ID。

### 5.6 聚合、共享专家和输出（211–226）

`Cast` 将 `[1,6]` 权重转成所需 dtype；`MoeFinalizeRoutingV2` 使用 `[6,4096]`、恢复索引和 `[1,6]` 权重，把 6 行加权归并回 `[1,4096]`。共享专家执行 `DynamicMxQuant → QuantBatchMatmulV3`（4096→4096）→ 两次裁剪、`Muls`、`Sigmoid`、`Mul`、`Add`、`Mul` 的激活序列 → 再次 `DynamicMxQuant → QuantBatchMatmulV3`（2048→4096）。该路径 trace 显示 FP8 E4M3 激活/权重和 E8M0 scale，不是 VQ2 codebook 投影。其后 `Muls`、`ForeachAddList` 组合分支，`HcPost` 与 4 路 residual 混合。共享分支逐元素核的确切代数需结合采样版本及隐藏标量参数，不能从名字唯一还原。

## 6. 辅助算子逐类说明与耗时

| 算子 | 基本作用及注意点 |
|---|---|
| `ClipByValueV2` | 将值限制在区间，用于安全计数或激活裁剪，需按形状和阶段区分。 |
| `GreaterEqual`, `LessEqual`, `Less`, `Equal` | 逐元素比较，产生合法性或有效行掩码；不同出现位置的比较对象不同。 |
| `LogicalAnd`, `LogicalOr`, `ReduceAll` | 合并或归约布尔状态；不能只因单次短就判断可删除。 |
| `ReduceSum`, `Range` | 汇总计数、生成行序号，用于有效行等判断。 |
| `ZerosLike`, `OnesLike`, `Fill` | 初始化结果、状态或缓冲区，后续掩码和计算使用。 |
| `SelectV2`, `GatherV2` | 条件选择和索引取行；此处用于清理无效尾部和恢复物理/逻辑行顺序。 |
| `IsFinite` | 检查 NaN/Inf；设备状态需要在接受输出前汇总检查。 |
| `Cast`, `Slice`, `Swish`, `Sigmoid`, `Mul`, `Muls`, `Add` | 类型转换、拆分和逐元素运算；具体标量未必由 CSV 给出。 |
| `_route_metadata_kernel`, `_gather_hidden_kernel`, `_prepare_activation_kernel` | bank 路由、输入行 gather、专家相关置换与 FP8 量化；四组对应 GU/VQ2、GU/FP4、Down/VQ2、Down/FP4。 |
| `mixed_w2w4_moe_ffn` | 本机桥接复用 DownW2 stage 执行一次 VQ2 投影；实际采样二进制需单独核实。 |
| `GroupedMatmul` | 本样本显示 FP8 激活 × FP4 权重的分组投影；还需结合 bank 路由和 scale。 |
| `MoeInitRoutingV3`, `MoeFinalizeRoutingV2` | 分别准备专家输入和加权恢复；它们不是 VQ 编码或反量化。 |

样本中两个 VQ 投影核和为 63.147 µs，两个 FP4 GMM 和为 44.725 µs。四次 `_route_metadata_kernel` 共 35.322 µs，四次 `_gather_hidden_kernel` 共 10.173 µs，四次 `_prepare_activation_kernel` 共 25.959 µs。所选路由专家段中 `ReduceAll` 21 次共 52.338 µs，`LogicalAnd` 24 次共 35.059 µs；这些辅助核不能全部归因于 VQ2。以上是设备 Duration 和，不能再与包含它们的整段耗时重复相加。

## 7. 逐条设备算子明细

以下为所选 C4 层 FFN 全部 185 条记录，沿用原报告序号，均为 stream 27；耗时单位 µs。按 CSV 记录顺序列出，`—` 是 profiler 未提供，不代表无输入。各条的阶段及同名算子的作用参照第 5、6 节。

| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 42 | 27 | `HcPre` | 10.015 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 43 | 27 | `RmsNorm` | 2.539 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 44 | 27 | `Cast` | 1.748 | `1,4096` | `DT_BF16` |
| 45 | 27 | `MatMulV3` | 10.080 | `1,4096;256,4096` | `FLOAT;FLOAT` |
| 46 | 27 | `MoeGatingTopKHash` | 3.468 | `1,256;256;;;` | `FLOAT;FLOAT;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |
| 47 | 27 | `MoeInitRoutingV3` | 10.641 | `1,4096;1,6` | `DT_BF16;INT32` |
| 48 | 27 | `ClipByValueV2` | 2.366 | `256;;` | `INT64;INT64;INT64` |
| 49 | 27 | `GreaterEqual` | 2.162 | `256;` | `INT64;INT64` |
| 50 | 27 | `LessEqual` | 2.691 | `256;` | `INT64;INT64` |
| 51 | 27 | `LogicalAnd` | 1.336 | `256;256` | `BOOL;BOOL` |
| 52 | 27 | `ReduceAll` | 2.448 | `256;1` | `BOOL;INT64` |
| 53 | 27 | `GreaterEqual` | 1.579 | `256;` | `INT64;INT64` |
| 54 | 27 | `ReduceAll` | 2.298 | `256;1` | `BOOL;INT64` |
| 55 | 27 | `LogicalAnd` | 1.443 | `;` | `BOOL;BOOL` |
| 56 | 27 | `Equal` | 1.768 | `256;` | `INT64;INT64` |
| 57 | 27 | `LogicalOr` | 2.269 | `256;256` | `BOOL;BOOL` |
| 58 | 27 | `ReduceAll` | 2.244 | `256;1` | `BOOL;INT64` |
| 59 | 27 | `LogicalAnd` | 1.427 | `;` | `BOOL;BOOL` |
| 60 | 27 | `ReduceSum` | 2.866 | `256;1` | `INT64;INT64` |
| 61 | 27 | `Equal` | 1.703 | `;` | `INT64;INT64` |
| 62 | 27 | `LogicalAnd` | 1.334 | `;` | `BOOL;BOOL` |
| 63 | 27 | `ZerosLike` | 2.485 | `6,4096` | `DT_BF16` |
| 64 | 27 | `OnesLike` | 1.832 | `—` | `BOOL` |
| 65 | 27 | `Fill` | 1.811 | `1;` | `INT64;INT64` |
| 66 | 27 | `_route_metadata_kernel` | 8.273 | `—` | `—` |
| 67 | 27 | `_gather_hidden_kernel` | 2.600 | `—` | `—` |
| 68 | 27 | `_prepare_activation_kernel` | 8.415 | `—` | `—` |
| 69 | 27 | `Equal` | 1.739 | `1;` | `INT32;INT32` |
| 70 | 27 | `ReduceAll` | 2.339 | `1;1` | `BOOL;INT64` |
| 71 | 27 | `LogicalAnd` | 1.477 | `;` | `BOOL;BOOL` |
| 72 | 27 | `Equal` | 1.256 | `6;` | `INT32;INT32` |
| 73 | 27 | `ReduceAll` | 2.725 | `6;1` | `BOOL;INT64` |
| 74 | 27 | `LogicalAnd` | 1.435 | `;` | `BOOL;BOOL` |
| 75 | 27 | `ClipByValueV2` | 2.348 | `244;;` | `INT64;INT64;INT64` |
| 76 | 27 | `ReduceSum` | 2.773 | `244;1` | `INT64;INT64` |
| 77 | 27 | `LessEqual` | 1.714 | `;` | `INT64;INT64` |
| 78 | 27 | `Equal` | 1.521 | `244;244` | `INT64;INT64` |
| 79 | 27 | `ReduceAll` | 2.396 | `244;1` | `BOOL;INT64` |
| 80 | 27 | `LogicalAnd` | 1.578 | `;` | `BOOL;BOOL` |
| 81 | 27 | `ZerosLike` | 3.040 | `244` | `INT64` |
| 82 | 27 | `SelectV2` | 2.251 | `;244;244` | `BOOL;INT64;INT64` |
| 83 | 27 | `Cast` | 1.516 | `—` | `BOOL` |
| 84 | 27 | `Fill` | 2.120 | `2;` | `INT64;DT_BF16` |
| 85 | 27 | `ZerosLike` | 2.285 | `6,4096` | `DT_BF16` |
| 86 | 27 | `mixed_w2w4_moe_ffn` | 40.835 | `—` | `—` |
| 87 | 27 | `Equal` | 1.522 | `1;` | `INT32;INT32` |
| 88 | 27 | `ReduceAll` | 2.316 | `1;1` | `BOOL;INT64` |
| 89 | 27 | `LogicalAnd` | 1.387 | `;` | `BOOL;BOOL` |
| 90 | 27 | `Range` | 1.989 | `;;` | `INT64;INT64;INT64` |
| 91 | 27 | `ReduceSum` | 2.422 | `244;1` | `INT64;INT64` |
| 92 | 27 | `Less` | 1.406 | `6;` | `INT64;INT64` |
| 93 | 27 | `Fill` | 1.340 | `1;` | `INT64;DT_BF16` |
| 94 | 27 | `SelectV2` | 3.827 | `6,1;6,4096;` | `BOOL;DT_BF16;DT_BF16` |
| 95 | 27 | `GreaterEqual` | 1.618 | `6;` | `INT64;INT64` |
| 96 | 27 | `ClipByValueV2` | 1.642 | `6;;` | `INT64;INT64;INT64` |
| 97 | 27 | `GatherV2` | 3.862 | `6,4096;6;1` | `DT_BF16;INT64;INT64` |
| 98 | 27 | `Fill` | 1.137 | `1;` | `INT64;DT_BF16` |
| 99 | 27 | `SelectV2` | 3.526 | `6,1;6,4096;` | `BOOL;DT_BF16;DT_BF16` |
| 100 | 27 | `IsFinite` | 2.519 | `6,4096` | `DT_BF16` |
| 101 | 27 | `ReduceAll` | 3.212 | `6,4096;2` | `BOOL;INT64` |
| 102 | 27 | `LogicalAnd` | 1.576 | `;` | `BOOL;BOOL` |
| 103 | 27 | `Add` | 2.328 | `24576;24576` | `DT_BF16;DT_BF16` |
| 104 | 27 | `Fill` | 1.325 | `1;` | `INT64;INT64` |
| 105 | 27 | `_route_metadata_kernel` | 8.006 | `—` | `—` |
| 106 | 27 | `_gather_hidden_kernel` | 2.719 | `—` | `—` |
| 107 | 27 | `_prepare_activation_kernel` | 6.770 | `—` | `—` |
| 108 | 27 | `Equal` | 1.427 | `1;` | `INT32;INT32` |
| 109 | 27 | `ReduceAll` | 2.033 | `1;1` | `BOOL;INT64` |
| 110 | 27 | `LogicalAnd` | 1.360 | `;` | `BOOL;BOOL` |
| 111 | 27 | `Equal` | 1.137 | `6;` | `INT32;INT32` |
| 112 | 27 | `ReduceAll` | 2.133 | `6;1` | `BOOL;INT64` |
| 113 | 27 | `LogicalAnd` | 1.431 | `;` | `BOOL;BOOL` |
| 114 | 27 | `GroupedMatmul` | 24.921 | `6,4096;12,128,256,16,32;;;;12,4096,64,2;;12;6,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT4_E2M1;DT_BF16;UINT64;FLOAT;DT_FLOAT8_E8M0;DT_BF16;INT64;DT_FLOAT8_E8M0` |
| 115 | 27 | `Range` | 1.594 | `;;` | `INT64;INT64;INT64` |
| 116 | 27 | `ReduceSum` | 2.358 | `12;1` | `INT64;INT64` |
| 117 | 27 | `Less` | 1.499 | `6;` | `INT64;INT64` |
| 118 | 27 | `Fill` | 1.317 | `1;` | `INT64;DT_BF16` |
| 119 | 27 | `SelectV2` | 3.734 | `6,1;6,4096;` | `BOOL;DT_BF16;DT_BF16` |
| 120 | 27 | `GreaterEqual` | 1.555 | `6;` | `INT64;INT64` |
| 121 | 27 | `ClipByValueV2` | 1.597 | `6;;` | `INT64;INT64;INT64` |
| 122 | 27 | `GatherV2` | 3.887 | `6,4096;6;1` | `DT_BF16;INT64;INT64` |
| 123 | 27 | `Fill` | 1.104 | `1;` | `INT64;DT_BF16` |
| 124 | 27 | `SelectV2` | 3.630 | `6,1;6,4096;` | `BOOL;DT_BF16;DT_BF16` |
| 125 | 27 | `IsFinite` | 1.774 | `6,4096` | `DT_BF16` |
| 126 | 27 | `ReduceAll` | 3.072 | `6,4096;2` | `BOOL;INT64` |
| 127 | 27 | `LogicalAnd` | 1.590 | `;` | `BOOL;BOOL` |
| 128 | 27 | `Add` | 1.760 | `24576;24576` | `DT_BF16;DT_BF16` |
| 129 | 27 | `IsFinite` | 1.608 | `6,4096` | `DT_BF16` |
| 130 | 27 | `ReduceAll` | 2.944 | `6,4096;2` | `BOOL;INT64` |
| 131 | 27 | `Cast` | 1.870 | `6,4096` | `DT_BF16` |
| 132 | 27 | `Slice` | 3.980 | `6,4096;2;2` | `FLOAT;INT64;INT64` |
| 133 | 27 | `ClipByValueV2` | 4.433 | `6,2048;;` | `FLOAT;FLOAT;FLOAT` |
| 134 | 27 | `Slice` | 3.289 | `6,4096;2;2` | `FLOAT;INT64;INT64` |
| 135 | 27 | `ClipByValueV2` | 3.650 | `6,2048;;` | `FLOAT;FLOAT;FLOAT` |
| 136 | 27 | `Swish` | 2.276 | `6,2048` | `FLOAT` |
| 137 | 27 | `Mul` | 3.921 | `12288;12288` | `FLOAT;FLOAT` |
| 138 | 27 | `Cast` | 2.229 | `6,2048` | `FLOAT` |
| 139 | 27 | `ZerosLike` | 2.180 | `6,4096` | `DT_BF16` |
| 140 | 27 | `OnesLike` | 1.474 | `—` | `BOOL` |
| 141 | 27 | `Fill` | 1.180 | `1;` | `INT64;INT64` |
| 142 | 27 | `_route_metadata_kernel` | 7.887 | `—` | `—` |
| 143 | 27 | `_gather_hidden_kernel` | 2.621 | `—` | `—` |
| 144 | 27 | `_prepare_activation_kernel` | 6.192 | `—` | `—` |
| 145 | 27 | `Equal` | 1.393 | `1;` | `INT32;INT32` |
| 146 | 27 | `ReduceAll` | 1.879 | `1;1` | `BOOL;INT64` |
| 147 | 27 | `LogicalAnd` | 1.304 | `;` | `BOOL;BOOL` |
| 148 | 27 | `Equal` | 1.172 | `6;` | `INT32;INT32` |
| 149 | 27 | `ReduceAll` | 2.127 | `6;1` | `BOOL;INT64` |
| 150 | 27 | `LogicalAnd` | 1.838 | `;` | `BOOL;BOOL` |
| 151 | 27 | `ClipByValueV2` | 2.263 | `192;;` | `INT64;INT64;INT64` |
| 152 | 27 | `ReduceSum` | 2.724 | `192;1` | `INT64;INT64` |
| 153 | 27 | `LessEqual` | 1.603 | `;` | `INT64;INT64` |
| 154 | 27 | `Equal` | 1.807 | `192;192` | `INT64;INT64` |
| 155 | 27 | `ReduceAll` | 2.373 | `192;1` | `BOOL;INT64` |
| 156 | 27 | `LogicalAnd` | 1.566 | `;` | `BOOL;BOOL` |
| 157 | 27 | `ZerosLike` | 2.014 | `192` | `INT64` |
| 158 | 27 | `SelectV2` | 1.920 | `;192;192` | `BOOL;INT64;INT64` |
| 159 | 27 | `Cast` | 1.473 | `—` | `BOOL` |
| 160 | 27 | `Fill` | 2.122 | `2;` | `INT64;DT_BF16` |
| 161 | 27 | `ZerosLike` | 1.919 | `6,4096` | `DT_BF16` |
| 162 | 27 | `mixed_w2w4_moe_ffn` | 22.312 | `—` | `—` |
| 163 | 27 | `Equal` | 1.860 | `1;` | `INT32;INT32` |
| 164 | 27 | `ReduceAll` | 2.078 | `1;1` | `BOOL;INT64` |
| 165 | 27 | `LogicalAnd` | 1.464 | `;` | `BOOL;BOOL` |
| 166 | 27 | `Range` | 1.890 | `;;` | `INT64;INT64;INT64` |
| 167 | 27 | `ReduceSum` | 2.753 | `192;1` | `INT64;INT64` |
| 168 | 27 | `Less` | 1.547 | `6;` | `INT64;INT64` |
| 169 | 27 | `Fill` | 1.309 | `1;` | `INT64;DT_BF16` |
| 170 | 27 | `SelectV2` | 3.694 | `6,1;6,4096;` | `BOOL;DT_BF16;DT_BF16` |
| 171 | 27 | `GreaterEqual` | 1.646 | `6;` | `INT64;INT64` |
| 172 | 27 | `ClipByValueV2` | 1.835 | `6;;` | `INT64;INT64;INT64` |
| 173 | 27 | `GatherV2` | 3.661 | `6,4096;6;1` | `DT_BF16;INT64;INT64` |
| 174 | 27 | `Fill` | 1.329 | `1;` | `INT64;DT_BF16` |
| 175 | 27 | `SelectV2` | 3.600 | `6,1;6,4096;` | `BOOL;DT_BF16;DT_BF16` |
| 176 | 27 | `IsFinite` | 1.844 | `6,4096` | `DT_BF16` |
| 177 | 27 | `ReduceAll` | 3.259 | `6,4096;2` | `BOOL;INT64` |
| 178 | 27 | `LogicalAnd` | 1.760 | `;` | `BOOL;BOOL` |
| 179 | 27 | `Add` | 2.191 | `24576;24576` | `DT_BF16;DT_BF16` |
| 180 | 27 | `Fill` | 1.325 | `1;` | `INT64;INT64` |
| 181 | 27 | `_route_metadata_kernel` | 11.156 | `—` | `—` |
| 182 | 27 | `_gather_hidden_kernel` | 2.233 | `—` | `—` |
| 183 | 27 | `_prepare_activation_kernel` | 4.582 | `—` | `—` |
| 184 | 27 | `Equal` | 1.419 | `1;` | `INT32;INT32` |
| 185 | 27 | `ReduceAll` | 2.164 | `1;1` | `BOOL;INT64` |
| 186 | 27 | `LogicalAnd` | 1.494 | `;` | `BOOL;BOOL` |
| 187 | 27 | `Equal` | 1.284 | `6;` | `INT32;INT32` |
| 188 | 27 | `ReduceAll` | 2.282 | `6;1` | `BOOL;INT64` |
| 189 | 27 | `LogicalAnd` | 1.419 | `;` | `BOOL;BOOL` |
| 190 | 27 | `GroupedMatmul` | 19.804 | `6,2048;64,64,256,16,32;;;;64,4096,32,2;;64;6,32,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT4_E2M1;DT_BF16;UINT64;FLOAT;DT_FLOAT8_E8M0;DT_BF16;INT64;DT_FLOAT8_E8M0` |
| 191 | 27 | `Range` | 1.885 | `;;` | `INT64;INT64;INT64` |
| 192 | 27 | `ReduceSum` | 2.596 | `64;1` | `INT64;INT64` |
| 193 | 27 | `Less` | 1.537 | `6;` | `INT64;INT64` |
| 194 | 27 | `Fill` | 1.505 | `1;` | `INT64;DT_BF16` |
| 195 | 27 | `SelectV2` | 3.536 | `6,1;6,4096;` | `BOOL;DT_BF16;DT_BF16` |
| 196 | 27 | `GreaterEqual` | 1.701 | `6;` | `INT64;INT64` |
| 197 | 27 | `ClipByValueV2` | 1.879 | `6;;` | `INT64;INT64;INT64` |
| 198 | 27 | `GatherV2` | 3.307 | `6,4096;6;1` | `DT_BF16;INT64;INT64` |
| 199 | 27 | `Fill` | 1.313 | `1;` | `INT64;DT_BF16` |
| 200 | 27 | `SelectV2` | 3.586 | `6,1;6,4096;` | `BOOL;DT_BF16;DT_BF16` |
| 201 | 27 | `IsFinite` | 1.971 | `6,4096` | `DT_BF16` |
| 202 | 27 | `ReduceAll` | 3.216 | `6,4096;2` | `BOOL;INT64` |
| 203 | 27 | `LogicalAnd` | 1.736 | `;` | `BOOL;BOOL` |
| 204 | 27 | `Add` | 1.950 | `24576;24576` | `DT_BF16;DT_BF16` |
| 205 | 27 | `IsFinite` | 1.691 | `6,2048` | `DT_BF16` |
| 206 | 27 | `ReduceAll` | 2.800 | `6,2048;2` | `BOOL;INT64` |
| 207 | 27 | `LogicalAnd` | 1.533 | `;` | `BOOL;BOOL` |
| 208 | 27 | `LogicalAnd` | 1.152 | `;` | `BOOL;BOOL` |
| 209 | 27 | `LogicalAnd` | 1.188 | `;` | `BOOL;BOOL` |
| 210 | 27 | `LogicalAnd` | 1.231 | `;` | `BOOL;BOOL` |
| 211 | 27 | `Cast` | 1.392 | `1,6` | `FLOAT` |
| 212 | 27 | `MoeFinalizeRoutingV2` | 3.615 | `6,4096;6;1,6` | `DT_BF16;INT32;DT_BF16` |
| 213 | 27 | `DynamicMxQuant` | 4.247 | `1,4096` | `DT_BF16` |
| 214 | 27 | `QuantBatchMatmulV3` | 14.216 | `1,4096;4096,4096;4096,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 215 | 27 | `ClipByValueV2` | 3.235 | `1,2048;;` | `DT_BF16;DT_BF16;DT_BF16` |
| 216 | 27 | `ClipByValueV2` | 1.642 | `1,2048;;` | `DT_BF16;DT_BF16;DT_BF16` |
| 217 | 27 | `Muls` | 1.811 | `1,2048` | `DT_BF16` |
| 218 | 27 | `Sigmoid` | 1.638 | `1,2048` | `DT_BF16` |
| 219 | 27 | `Mul` | 2.266 | `2048;2048` | `DT_BF16;DT_BF16` |
| 220 | 27 | `Add` | 1.796 | `2048;` | `DT_BF16;DT_BF16` |
| 221 | 27 | `Mul` | 1.487 | `2048;2048` | `DT_BF16;DT_BF16` |
| 222 | 27 | `DynamicMxQuant` | 2.896 | `1,2048` | `DT_BF16` |
| 223 | 27 | `QuantBatchMatmulV3` | 8.158 | `1,2048;4096,2048;4096,32,2;1,32,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 224 | 27 | `Muls` | 2.358 | `1,4096` | `DT_BF16` |
| 225 | 27 | `ForeachAddList` | 3.806 | `1,4096;1,4096;` | `DT_BF16;DT_BF16;FLOAT` |
| 226 | 27 | `HcPost` | 3.924 | `1,1,4096;1,1,4,4096;1,1,4;1,1,4,4` | `DT_BF16;DT_BF16;FLOAT;FLOAT` |

## 8. 代码与数据索引

- 明细来自同目录 [decodeC4单层差异分析.md](decodeC4单层差异分析.md) 的 A 样本 42–226 号；整体模型背景见 [单次decode差异分析.md](单次decode差异分析.md)。原始数据为第 2 节 `kernel_details.csv`。
- [GS32 模型集成说明](D:/projects/vllm-ascend-vq2a8/docs/vq2a8/vq2a8_gs32.md)：权重 bank、图模式和运行限制。
- [专家投影和 bank 调度](D:/projects/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32.py)：`GS32ExpertWeights`、`_project_device`、`_apply_device`、`_mxfp4`。
- [格式定义](D:/projects/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_format.py)、[量化与激活参考](D:/projects/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_staged.py)、[独立码本参考](D:/projects/vllm-ascend-vq2a8/tests/ut/quantization/vq2a8_gs32_reference.py)。
- [设备侧路由](D:/projects/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32_routes.py)、[Torch 桥接](D:/projects/vllm-ascend-vq2a8/csrc/vq2a8_gs32_stage/torch_binding.cpp)、[独立混合算子说明](D:/projects/vllm-ascend-vq2a8/csrc/mixed_w2w4_moe_ffn/README.md)。独立完整 FFN 与当前 staged 桥接调用边界不同。
- 要把源码解释提升为采样事实，应核对采集机器的 commit、`.so` 和 `.o` 哈希、checkpoint metadata、启动参数及图模式，并用 profiler 关联信息核对 host/设备调用。本文没有运行 NPU，也没有修改 profiling 数据。