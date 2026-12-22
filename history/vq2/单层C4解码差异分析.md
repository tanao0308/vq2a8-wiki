# 单层 C4 算子流程与 VQ2 差异分析

分析日期：2026-11-12。单位：微秒（µs）。

## 1. 结论
所选单 token decode C4 候选层中，EP1/C16/VQ 为 226 条 kernel 明细、耗时和 874.711 µs；EP2/C8 rank 0 为 62 条、399.819 µs。两者差值 474.892 µs 中，FFN 部分相差 416.673 µs。VQ 侧门控后的专家流程包含 `mixed_w2w4_moe_ffn`、多轮路由准备和大量检查类 kernel；EP2 侧使用分布式 dispatch/combine 和 FP8/FP4 grouped matmul。**这是两种完整配置的观察差异，不能直接当作 VQ2 的因果开销。**

## 2. 数据与统计口径
- A：`ASCEND_PROFILER_OUTPUT-ep1c16-vq/kernel_details.csv`，device 7，所选计算 stream 27。
- B：`ASCEND_PROFILER_OUTPUT-ep2c8/ep0/kernel_details.csv`，device 0，所选计算 stream 26，并包含导出为 stream `N/A` 的通信任务；未将 ep1 加到本表。
- 两侧分别按顺序选择第 11 个满足以下特征的单 token decode 候选层：注意力 `HcPre` 输入为 `[1,4,4096]`，随后在下一个 `HcPre` 之前出现 `VllmAscendQuantLightningIndexerV2`。每层取注意力 `HcPre` 起至下一层注意力 `HcPre` 前，包含本层 FFN。没有显式模型层号，不能证明二者是同一模型层号。
- A 的注意力起点、FFN 起点和下层起点分别为 `1794448932079105.360`、`1794448932079400.751`、`1794448932079991.138`；B 分别为 `1794473111385258.921`、`1794473111385497.287`、`1794473111385669.588`，单位 µs。窗口内按 CSV 记录顺序统计。
- “耗时和”是所列明细的 `Duration(us)` 相加，不是模型端到端延迟，也不是跨 stream 的关键路径。通信行可能与计算重叠，`N/A` stream 的记录也不能只凭 CSV 顺序断言严格依赖；dispatch/combine kernel 耗时不能与通信明细机械相加解释为通信净开销。
- 核心路径或阶段名称依据算子名称、顺序和输入形状归纳，是便于阅读的功能划分；未通过代码或关联 ID 验证每个算子的模型语义和依赖。

## 3. 总体与阶段对比
| 阶段（按选中明细连续分段） | A 次数 | A 耗时和 | B 次数 | B 耗时和 | A − B |
|---|---:|---:|---:|---:|---:|
| 注意力准备、Q/KV 投影与首次缓存写入 | 15 | 78.641 | 15 | 67.250 | +11.391 |
| Indexer 投影、压缩与索引 | 14 | 77.876 | 14 | 65.980 | +11.896 |
| KV 压缩写入与稀疏注意力 | 5 | 53.141 | 5 | 42.416 | +10.725 |
| 注意力输出投影与残差 | 7 | 82.277 | 8 | 58.070 | +24.207 |
| FFN 前处理与门控 | 5 | 27.850 | 7 | 29.021 | -1.171 |
| 路由专家处理与结果聚合 | 166 | 501.446 | 6 | 97.034 | +404.412 |
| 共享分支与 FFN 输出 | 14 | 53.480 | 7 | 40.048 | +13.432 |
| **合计** | **226** | **874.711** | **62** | **399.819** | **+474.892** |

注意力前四段分别合计 A 291.935、B 233.716；FFN 后三段分别合计 A 582.776、B 166.103。单层边界跨度 A 885.778、B 410.667。B 的 62 条包括 3 条 `hcom` 记录。

```text
HcPre / RmsNorm
  → Q/KV 投影与 RoPE → KV 首次写入
  → indexer 投影与 Compressor → Indexer
  → KV Compressor / 写入 → Sparse Flash MLA
  → 输出投影 / HcPost
  → HcPre / gate
  → 路由与专家计算 → 聚合
  → 共享分支 → HcPost
```

## 4. 分阶段分析

### 4.1 Q/KV 投影与首次写入
两边都采用 `HcPre → RmsNorm → DynamicMxQuant → QuantBatchMatmulV3` 等流程，并包含 RoPE。A 的大 Q 投影形状为 `[1,1024] × [32768,1024]`，耗时 24.944；B 对应为 `[1,1024] × [16384,1024]`，耗时 14.859。注意力 query 为 A 的 64 头、B 的 32 头，投影大小随配置变化。首次 KV 写入 A 为 `ScatterNdUpdate` 4.103，B 为 `KvCompressEpilog` 2.685；写入格式不同，不宜仅比较单个 kernel 推断整体收益。

### 4.2 Indexer 投影、压缩与索引
两边依次出现投影和 RoPE、`MatMulV3`、第一处 `Compressor`、`DynamicQuantV2`、`IndexerCompressEpilogV2`、`VllmAscendQuantLightningIndexerV2`。第一处 Compressor 为 A 20.708、B 15.574；Indexer 分别为 12.643、10.921。两侧 indexer 输入都显示 FP8，说明其本身已使用量化，不能把这段差异简单视为 VQ2 引入的独有代价。

### 4.3 KV 压缩与稀疏注意力
第二处 `Compressor` A 24.397、B 22.361。其后 A 通过 `ScatterNdUpdate` 写 BF16 KV，并以 BF16 KV 运行 `SparseFlashMla`（20.801）；B 使用 `KvCompressEpilog` 写入，`MixedQuantSparseFlashMla` 的 KV 输入为 FP8（13.967）。A/B 的 query 头数 64/32，缓存分配形状也不同；不能从算子耗时直接推导 KV 量化的单独收益。

### 4.4 注意力输出
A 的 `TransposeQuantBatchMatMul` 处理 `[1,8,4096]`，耗时 40.128；B 处理 `[1,4,4096]`，耗时 18.007。接下来的 `QuantBatchMatmulV3` 分别为 24.627、14.055，输入规模同样不同。B 另出现 1 条 `hcom_allReduce_AicpuKernel`，10.898，和计算可能重叠。

### 4.5 门控
双方都经历 `HcPre → RmsNorm → Cast → MatMulV3 → MoeGatingTopKHash`；B 在 top-k 前还出现两条 `ConcatD`。这段作为连续序列的精确统计见上表，具体调用见附录。

### 4.6 路由、专家计算与聚合
A 在 gate 后以 `MoeInitRoutingV3` 开始，出现四轮 `_route_metadata_kernel → _gather_hidden_kernel → _prepare_activation_kernel`，穿插 `mixed_w2w4_moe_ffn` 两次（40.835、22.312）和 `GroupedMatmul` 两次（24.921、19.804），末尾是 `MoeFinalizeRoutingV2`。其间大量 `ReduceAll`、`LogicalAnd`、`SelectV2` 等可能参与检查、掩码或数据整理；仅凭名称不能确认全部用途。
B 的对应连续序列为 `MoeDistributeDispatchV3` 14.851 → `GroupedMatmul` 23.512 → `SwigluGroupQuant` 3.885 → `GroupedMatmul` 14.980 → `MoeDistributeCombineV3` 30.061，另有 `hcom_allGather_AicpuKernel` 9.745。A 的 grouped matmul 输入行数为 6，B 为 12；因此专家计算规模也不一致。
整段 A 的检查/准备 kernel 数量是首要调查点，但 VQ 的源码实现、专家分片和不同通信策略可能共同导致差异。`mixed_w2w4_moe_ffn` 在本文件中输入形状和类型均为 `N/A`，不能据此测出内部 VQ2 解码或重建的独立耗时。

### 4.7 共享分支与输出
A 使用两次 `DynamicMxQuant`、两次 `QuantBatchMatmulV3`，中间展开 `ClipByValueV2`、`Muls`、`Sigmoid`、`Mul`、`Add` 等；B 使用一次 `DynamicMxQuant`、两次 `QuantBatchMatmulV3`，并以 `SwigluGroupQuant` 表示部分激活和量化流程。B 还出现一次 `hcom_allReduce_AicpuKernel`（11.293）。两侧矩阵尺寸不同，融合程度与算子调用次数的差异不代表单独的融合收益。

## 5. VQ2 影响的判断与后续验证
**可直接观察：** A 独有 `mixed_w2w4_moe_ffn` 以及大量小 kernel；B 的 `GroupedMatmul` 输入类型同样显示 FP8 和 FP4，因此 B 不是全精度基线。A 对应 FFN kernel 耗时和明显更高，专家外围流程值得优先检查。
**不能直接推断：** VQ2 本身导致 474.892 µs 差值；单次算子差异代表同样计算量下的加速比；`N/A` stream 通信的耗时能够简单叠加到设备关键路径。profiling 也不能评价数值精度。
**建议：** 固定模型层号、输入 token、有效上下文、并行拓扑、KV 精度、硬件、采样方式和软件版本，仅切换 VQ2；对同一层做重复 decode 采样。用调用栈/源码和 profiler 关联 ID 确认路由检查与 VQ kernel 的依赖，再分别测量外围准备、专家核心计算、通信及端到端关键路径，并核对输出精度。优先排查重复路由准备和小算子能否安全合并。

## 6. 各阶段算子汇总
同名算子在同一阶段内按次数和耗时求和；完整顺序及输入信息见下一节。

### 1. 注意力准备、Q/KV 投影与首次缓存写入
| 算子类型 | A 次数 | A 耗时 | B 次数 | B 耗时 |
|---|---:|---:|---:|---:|
| `QuantBatchMatmulV3` | 3 | 35.443 | 3 | 25.504 |
| `RmsNorm` | 4 | 10.612 | 4 | 11.961 |
| `DynamicMxQuant` | 3 | 10.123 | 3 | 10.355 |
| `HcPre` | 1 | 10.035 | 1 | 9.415 |
| `InplacePartialRotaryMul` | 2 | 5.926 | 2 | 5.384 |
| `ZerosLike` | 1 | 2.399 | 1 | 1.946 |
| `ScatterNdUpdate` | 1 | 4.103 | 0 | 0.000 |
| `KvCompressEpilog` | 0 | 0.000 | 1 | 2.685 |

### 2. Indexer 投影、压缩与索引
| 算子类型 | A 次数 | A 耗时 | B 次数 | B 耗时 |
|---|---:|---:|---:|---:|
| `Compressor` | 1 | 20.708 | 1 | 15.574 |
| `MatMulV3` | 3 | 13.522 | 3 | 10.745 |
| `VllmAscendQuantLightningIndexerV2` | 1 | 12.643 | 1 | 10.921 |
| `QuantBatchMatmulV3` | 1 | 8.429 | 1 | 8.559 |
| `Muls` | 3 | 6.197 | 3 | 6.236 |
| `DynamicQuantV2` | 1 | 5.871 | 1 | 5.119 |
| `InplacePartialRotaryMul` | 1 | 3.598 | 1 | 2.675 |
| `IndexerCompressEpilogV2` | 1 | 2.841 | 1 | 2.391 |
| `DynamicMxQuant` | 1 | 2.658 | 1 | 2.390 |
| `Cast` | 1 | 1.409 | 1 | 1.370 |

### 3. KV 压缩写入与稀疏注意力
| 算子类型 | A 次数 | A 耗时 | B 次数 | B 耗时 |
|---|---:|---:|---:|---:|
| `Compressor` | 1 | 24.397 | 1 | 22.361 |
| `SparseFlashMla` | 1 | 20.801 | 0 | 0.000 |
| `MixedQuantSparseFlashMla` | 0 | 0.000 | 1 | 13.967 |
| `ScatterNdUpdate` | 1 | 4.448 | 0 | 0.000 |
| `FloorDiv` | 1 | 1.666 | 1 | 2.034 |
| `FloorMod` | 1 | 1.829 | 1 | 1.694 |
| `KvCompressEpilog` | 0 | 0.000 | 1 | 2.360 |

### 4. 注意力输出投影与残差
| 算子类型 | A 次数 | A 耗时 | B 次数 | B 耗时 |
|---|---:|---:|---:|---:|
| `TransposeQuantBatchMatMul` | 1 | 40.128 | 1 | 18.007 |
| `QuantBatchMatmulV3` | 1 | 24.627 | 1 | 14.055 |
| `DynamicMxQuant` | 2 | 7.679 | 2 | 6.974 |
| `hcom_allReduce_AicpuKernel` | 0 | 0.000 | 1 | 10.898 |
| `HcPost` | 1 | 4.429 | 1 | 3.802 |
| `InplacePartialRotaryMul` | 1 | 3.503 | 1 | 3.097 |
| `Neg` | 1 | 1.911 | 1 | 1.237 |

### 5. FFN 前处理与门控
| 算子类型 | A 次数 | A 耗时 | B 次数 | B 耗时 |
|---|---:|---:|---:|---:|
| `MatMulV3` | 1 | 10.080 | 1 | 8.814 |
| `HcPre` | 1 | 10.015 | 1 | 8.783 |
| `MoeGatingTopKHash` | 1 | 3.468 | 1 | 2.976 |
| `RmsNorm` | 1 | 2.539 | 1 | 2.356 |
| `ConcatD` | 0 | 0.000 | 2 | 4.405 |
| `Cast` | 1 | 1.748 | 1 | 1.687 |

### 6. 路由专家处理与结果聚合
| 算子类型 | A 次数 | A 耗时 | B 次数 | B 耗时 |
|---|---:|---:|---:|---:|
| `GroupedMatmul` | 2 | 44.725 | 2 | 38.492 |
| `mixed_w2w4_moe_ffn` | 2 | 63.147 | 0 | 0.000 |
| `ReduceAll` | 21 | 52.338 | 0 | 0.000 |
| `_route_metadata_kernel` | 4 | 35.322 | 0 | 0.000 |
| `LogicalAnd` | 24 | 35.059 | 0 | 0.000 |
| `SelectV2` | 10 | 33.304 | 0 | 0.000 |
| `MoeDistributeCombineV3` | 0 | 0.000 | 1 | 30.061 |
| `_prepare_activation_kernel` | 4 | 25.959 | 0 | 0.000 |
| `ClipByValueV2` | 9 | 22.013 | 0 | 0.000 |
| `Equal` | 14 | 21.008 | 0 | 0.000 |
| `Fill` | 14 | 20.237 | 0 | 0.000 |
| `ReduceSum` | 7 | 18.492 | 0 | 0.000 |
| `MoeDistributeDispatchV3` | 0 | 0.000 | 1 | 14.851 |
| `GatherV2` | 4 | 14.717 | 0 | 0.000 |
| `ZerosLike` | 6 | 13.923 | 0 | 0.000 |
| `IsFinite` | 6 | 11.407 | 0 | 0.000 |
| `MoeInitRoutingV3` | 1 | 10.641 | 0 | 0.000 |
| `GreaterEqual` | 6 | 10.261 | 0 | 0.000 |
| `_gather_hidden_kernel` | 4 | 10.173 | 0 | 0.000 |
| `hcom_allGather_AicpuKernel` | 0 | 0.000 | 1 | 9.745 |
| `Cast` | 5 | 8.480 | 0 | 0.000 |
| `Add` | 4 | 8.229 | 0 | 0.000 |
| `Range` | 4 | 7.358 | 0 | 0.000 |
| `Slice` | 2 | 7.269 | 0 | 0.000 |
| `LessEqual` | 3 | 6.008 | 0 | 0.000 |
| `Less` | 4 | 5.989 | 0 | 0.000 |
| `Mul` | 1 | 3.921 | 0 | 0.000 |
| `SwigluGroupQuant` | 0 | 0.000 | 1 | 3.885 |
| `MoeFinalizeRoutingV2` | 1 | 3.615 | 0 | 0.000 |
| `OnesLike` | 2 | 3.306 | 0 | 0.000 |
| `Swish` | 1 | 2.276 | 0 | 0.000 |
| `LogicalOr` | 1 | 2.269 | 0 | 0.000 |

### 7. 共享分支与 FFN 输出
| 算子类型 | A 次数 | A 耗时 | B 次数 | B 耗时 |
|---|---:|---:|---:|---:|
| `QuantBatchMatmulV3` | 2 | 22.374 | 2 | 14.062 |
| `hcom_allReduce_AicpuKernel` | 0 | 0.000 | 1 | 11.293 |
| `DynamicMxQuant` | 2 | 7.143 | 1 | 4.042 |
| `ForeachAddList` | 1 | 3.806 | 1 | 4.415 |
| `HcPost` | 1 | 3.924 | 1 | 3.628 |
| `ClipByValueV2` | 2 | 4.877 | 0 | 0.000 |
| `Muls` | 2 | 4.169 | 0 | 0.000 |
| `Mul` | 2 | 3.753 | 0 | 0.000 |
| `SwigluGroupQuant` | 0 | 0.000 | 1 | 2.608 |
| `Add` | 1 | 1.796 | 0 | 0.000 |
| `Sigmoid` | 1 | 1.638 | 0 | 0.000 |

## 7. 完整执行序列
序号从所选注意力 `HcPre` 开始；顺序为 CSV 顺序，`—` 代表导出值 `N/A` 或空值。通信行与计算行的先后不等于已验证的依赖关系。形状和类型为 profiler 原始字段；分号分隔多个输入。

### A：EP1/C16/VQ，device 7

#### 注意力准备、Q/KV 投影与首次缓存写入
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 1 | 27 | `HcPre` | 10.035 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 2 | 27 | `RmsNorm` | 2.357 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 3 | 27 | `ZerosLike` | 2.399 | `1,64,512` | `DT_BF16` |
| 4 | 27 | `DynamicMxQuant` | 3.807 | `1,4096` | `DT_BF16` |
| 5 | 27 | `QuantBatchMatmulV3` | 6.034 | `1,4096;1024,4096;1024,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 6 | 27 | `RmsNorm` | 2.036 | `1,1024;1024` | `DT_BF16;DT_BF16` |
| 7 | 27 | `DynamicMxQuant` | 2.387 | `1,1024` | `DT_BF16` |
| 8 | 27 | `QuantBatchMatmulV3` | 24.944 | `1,1024;32768,1024;32768,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 9 | 27 | `RmsNorm` | 4.018 | `1,64,512;512` | `DT_BF16;DT_BF16` |
| 10 | 27 | `InplacePartialRotaryMul` | 3.726 | `1,1,64,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 11 | 27 | `DynamicMxQuant` | 3.929 | `1,4096` | `DT_BF16` |
| 12 | 27 | `QuantBatchMatmulV3` | 4.465 | `1,4096;512,4096;512,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 13 | 27 | `RmsNorm` | 2.201 | `1,512;512` | `DT_BF16;DT_BF16` |
| 14 | 27 | `InplacePartialRotaryMul` | 2.200 | `1,1,1,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 15 | 27 | `ScatterNdUpdate` | 4.103 | `675456,1,512;1,1;1,1,512` | `DT_BF16;INT32;DT_BF16` |

#### Indexer 投影、压缩与索引
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 16 | 27 | `DynamicMxQuant` | 2.658 | `1,1024` | `DT_BF16` |
| 17 | 27 | `QuantBatchMatmulV3` | 8.429 | `1,1024;8192,1024;8192,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 18 | 27 | `InplacePartialRotaryMul` | 3.598 | `1,1,64,128;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 19 | 27 | `MatMulV3` | 3.932 | `64,128;128,128` | `DT_BF16;DT_BF16` |
| 20 | 27 | `Muls` | 2.327 | `64,128` | `DT_BF16` |
| 21 | 27 | `Compressor` | 20.708 | `1,4096;256,4096;256,4096;5277,8,512;4,256;128;1,64;1,64;1,32896;2;;1` | `DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;INT32;INT32;DT_UNDEFINED;INT32` |
| 22 | 27 | `MatMulV3` | 2.313 | `1,128;128,128` | `DT_BF16;DT_BF16` |
| 23 | 27 | `Muls` | 2.210 | `1,128` | `DT_BF16` |
| 24 | 27 | `MatMulV3` | 7.277 | `1,4096;64,4096` | `DT_BF16;DT_BF16` |
| 25 | 27 | `Muls` | 1.660 | `1,64` | `DT_BF16` |
| 26 | 27 | `DynamicQuantV2` | 5.871 | `1,64,128` | `DT_BF16` |
| 27 | 27 | `IndexerCompressEpilogV2` | 2.841 | `5277,128,1,132;1,128;1` | `UINT8;DT_BF16;INT32` |
| 28 | 27 | `Cast` | 1.409 | `1,64` | `DT_BF16` |
| 29 | 27 | `VllmAscendQuantLightningIndexerV2` | 12.643 | `1,64,128;5277,128,1,128;1,64;1,64;5277,128,1;2;;;1;1;1,514;;1024;` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;FLOAT;FLOAT;FLOAT;INT32;DT_UNDEFINED;DT_UNDEFINED;INT32;INT32;INT32;DT_UNDEFINED;INT32;DT_UNDEFINED` |

#### KV 压缩写入与稀疏注意力
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 30 | 27 | `Compressor` | 24.397 | `1,4096;1024,4096;1024,4096;5277,8,2048;4,1024;512;1,64;1,64;1,32896;2;;1` | `DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;INT32;INT32;DT_UNDEFINED;INT32` |
| 31 | 27 | `ScatterNdUpdate` | 4.448 | `675456,1,512;1,1;1,1,512` | `DT_BF16;INT32;DT_BF16` |
| 32 | 27 | `FloorDiv` | 1.666 | `1;` | `INT32;INT32` |
| 33 | 27 | `FloorMod` | 1.829 | `1;` | `INT32;INT32` |
| 34 | 27 | `SparseFlashMla` | 20.801 | `1,64,512;5277,128,1,512;5277,128,1,512;;1,1,512;1,2056;1,514;2;;;;1;1;1;;;64;1024` | `DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED;INT32;INT32;INT32;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;INT32;INT32;INT32;DT_UNDEFINED;DT_UNDEFINED;FLOAT;INT32` |

#### 注意力输出投影与残差
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 35 | 27 | `Neg` | 1.911 | `1,1,1,64` | `FLOAT` |
| 36 | 27 | `InplacePartialRotaryMul` | 3.503 | `1,1,64,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 37 | 27 | `DynamicMxQuant` | 3.838 | `1,8,4096` | `DT_BF16` |
| 38 | 27 | `TransposeQuantBatchMatMul` | 40.128 | `1,8,4096;8,4096,1024;1,8,64,2;8,64,1024,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 39 | 27 | `DynamicMxQuant` | 3.841 | `1,8192` | `DT_BF16` |
| 40 | 27 | `QuantBatchMatmulV3` | 24.627 | `1,8192;8192,4096;128,4096,2;1,128,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 41 | 27 | `HcPost` | 4.429 | `1,1,4096;1,1,4,4096;1,1,4;1,1,4,4` | `DT_BF16;DT_BF16;FLOAT;FLOAT` |

#### FFN 前处理与门控
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 42 | 27 | `HcPre` | 10.015 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 43 | 27 | `RmsNorm` | 2.539 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 44 | 27 | `Cast` | 1.748 | `1,4096` | `DT_BF16` |
| 45 | 27 | `MatMulV3` | 10.080 | `1,4096;256,4096` | `FLOAT;FLOAT` |
| 46 | 27 | `MoeGatingTopKHash` | 3.468 | `1,256;256;;;` | `FLOAT;FLOAT;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |

#### 路由专家处理与结果聚合
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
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

#### 共享分支与 FFN 输出
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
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

### B：EP2/C8，rank 0

#### 注意力准备、Q/KV 投影与首次缓存写入
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 1 | 26 | `HcPre` | 9.415 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 2 | 26 | `RmsNorm` | 2.485 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 3 | 26 | `ZerosLike` | 1.946 | `1,32,512` | `DT_BF16` |
| 4 | 26 | `DynamicMxQuant` | 4.170 | `1,4096` | `DT_BF16` |
| 5 | 26 | `QuantBatchMatmulV3` | 5.854 | `1,4096;1024,4096;1024,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 6 | 26 | `RmsNorm` | 2.323 | `1,1024;1024` | `DT_BF16;DT_BF16` |
| 7 | 26 | `DynamicMxQuant` | 2.478 | `1,1024` | `DT_BF16` |
| 8 | 26 | `QuantBatchMatmulV3` | 14.859 | `1,1024;16384,1024;16384,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 9 | 26 | `RmsNorm` | 4.989 | `1,32,512;512` | `DT_BF16;DT_BF16` |
| 10 | 26 | `InplacePartialRotaryMul` | 3.071 | `1,1,32,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 11 | 26 | `DynamicMxQuant` | 3.707 | `1,4096` | `DT_BF16` |
| 12 | 26 | `QuantBatchMatmulV3` | 4.791 | `1,4096;512,4096;512,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 13 | 26 | `RmsNorm` | 2.164 | `1,512;512` | `DT_BF16;DT_BF16` |
| 14 | 26 | `InplacePartialRotaryMul` | 2.313 | `1,1,1,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 15 | 26 | `KvCompressEpilog` | 2.685 | `83585024;1,512;1` | `UINT8;DT_BF16;INT32` |

#### Indexer 投影、压缩与索引
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 16 | 26 | `DynamicMxQuant` | 2.390 | `1,1024` | `DT_BF16` |
| 17 | 26 | `QuantBatchMatmulV3` | 8.559 | `1,1024;8192,1024;8192,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 18 | 26 | `InplacePartialRotaryMul` | 2.675 | `1,1,64,128;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 19 | 26 | `MatMulV3` | 3.006 | `64,128;128,128` | `DT_BF16;DT_BF16` |
| 20 | 26 | `Muls` | 2.558 | `64,128` | `DT_BF16` |
| 21 | 26 | `Compressor` | 15.574 | `1,4096;256,4096;256,4096;16842,8,512;4,256;128;1,64;1,64;1,32896;2;;1` | `DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;INT32;INT32;DT_UNDEFINED;INT32` |
| 22 | 26 | `MatMulV3` | 2.326 | `1,128;128,128` | `DT_BF16;DT_BF16` |
| 23 | 26 | `Muls` | 1.977 | `1,128` | `DT_BF16` |
| 24 | 26 | `MatMulV3` | 5.413 | `1,4096;64,4096` | `DT_BF16;DT_BF16` |
| 25 | 26 | `Muls` | 1.701 | `1,64` | `DT_BF16` |
| 26 | 26 | `DynamicQuantV2` | 5.119 | `1,64,128` | `DT_BF16` |
| 27 | 26 | `IndexerCompressEpilogV2` | 2.391 | `16842,128,1,132;1,128;1` | `UINT8;DT_BF16;INT32` |
| 28 | 26 | `Cast` | 1.370 | `1,64` | `DT_BF16` |
| 29 | 26 | `VllmAscendQuantLightningIndexerV2` | 10.921 | `1,64,128;16842,128,1,128;1,64;1,64;16842,128,1;2;;;1;1;1,514;;1024;` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;FLOAT;FLOAT;FLOAT;INT32;DT_UNDEFINED;DT_UNDEFINED;INT32;INT32;INT32;DT_UNDEFINED;INT32;DT_UNDEFINED` |

#### KV 压缩写入与稀疏注意力
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 30 | 26 | `Compressor` | 22.361 | `1,4096;1024,4096;1024,4096;16842,8,2048;4,1024;512;1,64;1,64;1,32896;2;;1` | `DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;INT32;INT32;DT_UNDEFINED;INT32` |
| 31 | 26 | `KvCompressEpilog` | 2.360 | `1678859264;1,512;1` | `UINT8;DT_BF16;INT32` |
| 32 | 26 | `FloorDiv` | 2.034 | `1;` | `INT32;INT32` |
| 33 | 26 | `FloorMod` | 1.694 | `1;` | `INT32;INT32` |
| 34 | 26 | `MixedQuantSparseFlashMla` | 13.967 | `1,32,512;16842,128,1,608;16842,128,1,608;;1,1,512;1,2056;1,514;2;;;;1;1;1;;;32;1024` | `DT_BF16;DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_UNDEFINED;INT32;INT32;INT32;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;INT32;INT32;INT32;DT_UNDEFINED;DT_UNDEFINED;FLOAT;INT32` |

#### 注意力输出投影与残差
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 35 | 26 | `Neg` | 1.237 | `1,1,1,64` | `FLOAT` |
| 36 | 26 | `InplacePartialRotaryMul` | 3.097 | `1,1,32,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 37 | 26 | `DynamicMxQuant` | 3.447 | `1,4,4096` | `DT_BF16` |
| 38 | 26 | `TransposeQuantBatchMatMul` | 18.007 | `1,4,4096;4,4096,1024;1,4,64,2;4,64,1024,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 39 | 26 | `DynamicMxQuant` | 3.527 | `1,4096` | `DT_BF16` |
| 40 | 26 | `QuantBatchMatmulV3` | 14.055 | `1,4096;4096,4096;64,4096,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 41 | N/A | `hcom_allReduce_AicpuKernel` | 10.898 | `—` | `—` |
| 42 | 26 | `HcPost` | 3.802 | `1,1,4096;1,1,4,4096;1,1,4;1,1,4,4` | `DT_BF16;DT_BF16;FLOAT;FLOAT` |

#### FFN 前处理与门控
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 43 | 26 | `HcPre` | 8.783 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 44 | 26 | `RmsNorm` | 2.356 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 45 | 26 | `Cast` | 1.687 | `1,4096` | `DT_BF16` |
| 46 | 26 | `MatMulV3` | 8.814 | `1,4096;256,4096` | `FLOAT;FLOAT` |
| 47 | 26 | `ConcatD` | 2.698 | `1,4096;1,4096` | `DT_BF16;DT_BF16` |
| 48 | 26 | `ConcatD` | 1.707 | `1,256;1,256` | `FLOAT;FLOAT` |
| 49 | 26 | `MoeGatingTopKHash` | 2.976 | `1,256;256;;;` | `FLOAT;FLOAT;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |

#### 路由专家处理与结果聚合
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 50 | 26 | `MoeDistributeDispatchV3` | 14.851 | `4100;1,4096;1,6;;1;;;` | `INT32;DT_BF16;INT32;DT_UNDEFINED;BOOL;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |
| 51 | 26 | `GroupedMatmul` | 23.512 | `12,4096;128,128,256,16,32;;;;128,4096,64,2;;128;12,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT4_E2M1;DT_BF16;UINT64;FLOAT;DT_FLOAT8_E8M0;DT_BF16;INT64;DT_FLOAT8_E8M0` |
| 52 | 26 | `SwigluGroupQuant` | 3.885 | `12,4096;;1` | `DT_BF16;DT_UNDEFINED;INT64` |
| 53 | 26 | `GroupedMatmul` | 14.980 | `12,2048;128,64,256,16,32;;;;128,4096,32,2;;128;12,32,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT4_E2M1;DT_BF16;UINT64;FLOAT;DT_FLOAT8_E8M0;DT_BF16;INT64;DT_FLOAT8_E8M0` |
| 54 | 26 | `MoeDistributeCombineV3` | 30.061 | `4100;12,4096;1,6;1536;256;1,6;1;1;;;;12;;;;;;;` | `INT32;DT_BF16;INT32;INT32;INT32;FLOAT;INT32;BOOL;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;FLOAT;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |
| 55 | N/A | `hcom_allGather_AicpuKernel` | 9.745 | `—` | `—` |

#### 共享分支与 FFN 输出
| 序号 | stream | 算子类型 | 耗时 | 输入形状 | 输入类型 |
|---:|---:|---|---:|---|---|
| 56 | 26 | `DynamicMxQuant` | 4.042 | `1,4096` | `DT_BF16` |
| 57 | 26 | `QuantBatchMatmulV3` | 8.497 | `1,4096;2048,4096;2048,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 58 | 26 | `SwigluGroupQuant` | 2.608 | `1,2048;;` | `DT_BF16;DT_UNDEFINED;DT_UNDEFINED` |
| 59 | 26 | `QuantBatchMatmulV3` | 5.565 | `1,1024;4096,1024;4096,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 60 | N/A | `hcom_allReduce_AicpuKernel` | 11.293 | `—` | `—` |
| 61 | 26 | `ForeachAddList` | 4.415 | `1,4096;1,4096;` | `DT_BF16;DT_BF16;FLOAT` |
| 62 | 26 | `HcPost` | 3.628 | `1,1,4096;1,1,4,4096;1,1,4;1,1,4,4` | `DT_BF16;DT_BF16;FLOAT;FLOAT` |

## 8. 原始文件
- `C:\Users\t00958607\Desktop\profiling\vq2a8\ASCEND_PROFILER_OUTPUT-ep1c16-vq\kernel_details.csv`
- `C:\Users\t00958607\Desktop\profiling\vq2a8\ASCEND_PROFILER_OUTPUT-ep2c8\ep0\kernel_details.csv`
