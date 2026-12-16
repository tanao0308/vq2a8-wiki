# EP2 基线 Ascend：单层 C4 算子流程与 MoE 详解

分析日期：2026-11-17。本文根据指定“基线ascend版本”profiling 的设备记录，展开 ep0 / device 0 上一个单 token decode 的 C4 候选层及其 MoE。C4 指注意力压缩比，不是权重位宽；“基线 Ascend”沿用采集目录名称，实际 commit、启动配置和 checkpoint 尚未核对。本文是单 rank 单样本，不代表两卡合计或整模型 TPOT。

## 1. 一图看流程

```text
[1,4,4096] → HcPre / RMSNorm → Q、KV 量化投影和 RoPE
  → indexer 投影、压缩、量化与索引 → KV 压缩 → MixedQuantSparseFlashMla
  → 输出投影 / HcPost
  → HcPre / RMSNorm → router [1,256] → top-6
  → MoeDistributeDispatchV3 → FP8 专家输入缓冲 [12,4096]
  → FP8 × FP4 GroupedMatmul（GateUp）→ SwigluGroupQuant
  → FP8 × FP4 GroupedMatmul（Down）→ MoeDistributeCombineV3
  → 与共享专家结果组合 → HcPost → [1,1,4,4096]

共享专家：DynamicMxQuant → FP8 投影 4096→2048
          → SwigluGroupQuant → FP8 投影 1024→4096
```

流程根据计算流顺序、输入输出形状归纳，不表示所有依赖和并发已通过关联 ID 证明；同一窗口的通信记录见第 5 节。

## 2. 选样和统计口径

- 原始数据：`C:\Users\t00958607\Desktop\profiling\vq2a8\基线ascend版本\ep0\kernel_details.csv`。在 device 0 / stream 26 的 CSV 顺序中，选第 11 个满足 `HcPre` 输入 `[1,4,4096]`、且到下一次符合该输入形状的 `HcPre` 前包含 `VllmAscendQuantLightningIndexerV2` 的候选层；再取到下下次同形状 `HcPre` 前的 FFN 记录。这与参考文档的选样思路一致，但不能证明两次采样对应同一物理层。
- 注意力 `HcPre` 起点 1794915431998668.036 µs，FFN `HcPre` 起点 1794915431998941.622 µs，下一层注意力 `HcPre` 起点 1794915431999126.557 µs；层间起点跨度 **458.521 µs**。
- stream 26 共 **59 条**设备记录，Duration 合计 **415.016 µs**：注意力 41 条、257.182 µs；FFN 18 条、157.834 µs。Duration 为逐记录求和，不是墙钟时间、跨流关键路径或跨卡总延迟。
- 对 ep0 完整 `kernel_details.csv` 的 Name 检索，未发现 `mixed_w2w4_moe_ffn`、`_route_metadata_kernel` 或 `_prepare_activation_kernel`。该样本中专家 GMM 的输入显示 FP8 E4M3 激活和 FP4 E2M1 权重；这只能说明可见记录，不能排除未采集或以其他名称封装的路径。

| 连续阶段 | 序号 | 条数 | Duration 和（µs） |
|---|---:|---:|---:|
| 注意力准备、Q/KV 投影与首次写入 | 1–15 | 15 | 72.984 |
| Indexer 投影、压缩与索引 | 16–29 | 14 | 79.257 |
| KV 压缩及稀疏注意力 | 30–34 | 5 | 48.531 |
| 注意力输出与残差 | 35–41 | 7 | 56.410 |
| FFN 前处理及门控 | 42–48 | 7 | 34.517 |
| 分发、本地专家与归并 | 49–53 | 5 | 90.735 |
| 共享专家与输出 | 54–59 | 6 | 32.582 |

## 3. 注意力：单 token C4

1–15：`HcPre / RmsNorm` 后，`DynamicMxQuant` 产生 FP8 E4M3 激活与 E8M0 scale，`QuantBatchMatmulV3` 使用 FP8 E4M3 权重构造投影；Q 侧可见 `[1,32,512]` 与 RoPE，KV 侧 `[1,512]` 经 `KvCompressEpilog` 写入。32 头是本 rank 导出形状，不能直接视作全模型头数。

16–29：indexer 投影和旋转后，第一处 `Compressor` 为 **18.862 µs**，`DynamicQuantV2` 与 `IndexerCompressEpilogV2` 准备索引数据，`VllmAscendQuantLightningIndexerV2` 为 **12.543 µs**。`4,256` 的 compressor 输入、indexer 和第二处 compressor 共现，支持将其选为 C4 候选；CSV 未直接标记模型层号。

30–41：第二处 `Compressor` 为 **26.222 µs**；`MixedQuantSparseFlashMla` 为 **15.842 µs**，输入显示 BF16 query 与 FP8 E4M3 KV，缓存物理形状尾维为 608。随后经 RoPE、输出投影和 `HcPost` 恢复四路 residual。缓存分配形状不能直接推算实际上下文长度。

## 4. MoE / FFN

### 4.1 前处理与门控

42–48：`HcPre`、`RmsNorm` 得到 `[1,4096]`；转 FP32 后，以 `[256,4096]` router 权重计算 `[1,256]` logits。两个 `ConcatD` 输出分别为 `[2,4096]`、`[2,256]`，仅凭形状不能确定其通信语义。`MoeGatingTopKHash` 输出 `[1,6]` 路由权重和专家 ID：6 是一个 token 的 token-expert 工作项数，不是 6 个 token。该实例未显示 hash 表输入，名称中的 Hash 不能证明实际使用了 hash 路由。

### 4.2 分发、本地专家计算与归并

49：`MoeDistributeDispatchV3` 耗时 **15.344 µs**，输出 FP8 E4M3 `[12,4096]`、E8M0 `[12,128]` 及路由元数据。12 是导出缓冲区的行数，不能据此认定本 rank 有 12 条有效路由；量化粒度和 scale 计算需结合采集版本确认。

50–52：首个 `GroupedMatmul`（**25.239 µs**）接收 FP8 激活、FP4 E2M1 权重及 E8M0 scale，产生 BF16 `[12,4096]` GateUp 结果。`SwigluGroupQuant`（**4.865 µs**）融合激活和量化，输出 FP8 `[12,2048]`；第二个 `GroupedMatmul`（**18.384 µs**）完成 Down 投影，输出 BF16 `[12,4096]`。权重物理形状首维 128 是 bank 维度，不是每个 token 选择的专家数；五维 NZ 布局不能按普通二维矩阵直接解释。

53：`MoeDistributeCombineV3`（**26.903 µs**）接收专家结果、路由 ID / 权重与 dispatch 元数据，输出 `[1,4096]`。数学上可概括为 `combine_i(p_i · Wdown[e_i] · SwiGLU(Wgateup[e_i] · x))`，再与共享专家结果组合并经 `HcPost`。具体量化舍入、有效掩码、路由权重处理及通信顺序须核对采集版本和配置。

### 4.3 共享专家

54–59：`DynamicMxQuant → QuantBatchMatmulV3` 先做 4096→2048，`SwigluGroupQuant` 产生并量化 1024 维中间结果，第二次 `QuantBatchMatmulV3` 做 1024→4096。两次投影的输入显示 FP8 E4M3 激活和权重、E8M0 scale；`ForeachAddList` 和 `HcPost` 组合结果并更新 residual。隐藏标量未导出，不能从名称还原确切缩放系数。

## 5. 通信、参考样本与局限

下表是本层时间窗口内 stream 为 N/A 的通信记录。时间相邻不能证明其对应的张量或算子；通信可能与计算重叠，不能将其与算子 Duration 直接相加作为通信净开销。其他 stream 未纳入计算流统计。

| 类型 | 开始时间（µs） | Duration（µs） | 原始名称 |
|---|---:|---:|---|
| `hcom_allReduce_AicpuKernel` | 1794915431998923.745 | 11.668 | `hcom_allReduce_AicpuKernel_503_155_1` |
| `hcom_allGather_AicpuKernel` | 1794915431999068.139 | 9.751 | `hcom_allGather_AicpuKernel_503_156_1` |
| `hcom_allReduce_AicpuKernel` | 1794915431999105.152 | 11.265 | `hcom_allReduce_AicpuKernel_503_157_1` |

与 [无 VQ2 参考样本](C4层MoE无VQ2流程详解.md) 一样，本样本可见两个 FP8 × FP4 `GroupedMatmul` 和中间融合激活；本样本多出两次 `DynamicMxQuant`（序号 11、16）。两次采集的版本、配置、实际层号及工作负载尚未完全对齐，单次耗时差不能归因于某项优化。本文只展开 ep0，未通过关联 ID 与 ep1 逐项配对，也未还原远端专家计算。确认层号、有效路由、通信关系和量化配置需采集端 commit、构建产物、checkpoint metadata、启动参数和两 rank trace。

## 6. 全部设备计算记录

按 stream 26 的原始 CSV 顺序编号，1–41 为注意力，42–59 为 FFN；Duration 单位为 µs。输入形状中的分号保留原始槽位；非计算流通信见上表。

| 序号 | 算子类型 | Duration | 输入形状 | 输入类型 |
|---:|---|---:|---|---|
| 1 | `HcPre` | 10.280 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 2 | `RmsNorm` | 2.418 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 3 | `ZerosLike` | 2.197 | `1,32,512` | `DT_BF16` |
| 4 | `DynamicMxQuant` | 3.654 | `1,4096` | `DT_BF16` |
| 5 | `QuantBatchMatmulV3` | 6.848 | `1,4096;1024,4096;1024,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 6 | `RmsNorm` | 2.135 | `1,1024;1024` | `DT_BF16;DT_BF16` |
| 7 | `DynamicMxQuant` | 2.377 | `1,1024` | `DT_BF16` |
| 8 | `QuantBatchMatmulV3` | 17.945 | `1,1024;16384,1024;16384,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 9 | `RmsNorm` | 5.292 | `1,32,512;512` | `DT_BF16;DT_BF16` |
| 10 | `InplacePartialRotaryMul` | 3.810 | `1,1,32,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 11 | `DynamicMxQuant` | 3.686 | `1,4096` | `DT_BF16` |
| 12 | `QuantBatchMatmulV3` | 5.365 | `1,4096;512,4096;512,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 13 | `RmsNorm` | 2.155 | `1,512;512` | `DT_BF16;DT_BF16` |
| 14 | `InplacePartialRotaryMul` | 2.244 | `1,1,1,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 15 | `KvCompressEpilog` | 2.578 | `2660962304;1,512;1` | `UINT8;DT_BF16;INT32` |
| 16 | `DynamicMxQuant` | 2.358 | `1,1024` | `DT_BF16` |
| 17 | `QuantBatchMatmulV3` | 10.917 | `1,1024;8192,1024;8192,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 18 | `InplacePartialRotaryMul` | 4.940 | `1,1,64,128;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 19 | `MatMulV3` | 3.331 | `64,128;128,128` | `DT_BF16;DT_BF16` |
| 20 | `Muls` | 2.710 | `64,128` | `DT_BF16` |
| 21 | `Compressor` | 18.862 | `1,4096;256,4096;256,4096;2596,8,512;4,256;128;1,64;1,64;1,32896;2;;1` | `DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;INT32;INT32;DT_UNDEFINED;INT32` |
| 22 | `MatMulV3` | 2.636 | `1,128;128,128` | `DT_BF16;DT_BF16` |
| 23 | `Muls` | 2.013 | `1,128` | `DT_BF16` |
| 24 | `MatMulV3` | 7.069 | `1,4096;64,4096` | `DT_BF16;DT_BF16` |
| 25 | `Muls` | 1.617 | `1,64` | `DT_BF16` |
| 26 | `DynamicQuantV2` | 6.459 | `1,64,128` | `DT_BF16` |
| 27 | `IndexerCompressEpilogV2` | 2.515 | `2596,128,1,132;1,128;1` | `UINT8;DT_BF16;INT32` |
| 28 | `Cast` | 1.287 | `1,64` | `DT_BF16` |
| 29 | `VllmAscendQuantLightningIndexerV2` | 12.543 | `1,64,128;2596,128,1,128;1,64;1,64;2596,128,1;2;;;1;1;1,514;;1024;` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;FLOAT;FLOAT;FLOAT;INT32;DT_UNDEFINED;DT_UNDEFINED;INT32;INT32;INT32;DT_UNDEFINED;INT32;DT_UNDEFINED` |
| 30 | `Compressor` | 26.222 | `1,4096;1024,4096;1024,4096;2596,8,2048;4,1024;512;1,64;1,64;1,32896;2;;1` | `DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;INT32;INT32;DT_UNDEFINED;INT32` |
| 31 | `KvCompressEpilog` | 1.865 | `2906855424;1,512;1` | `UINT8;DT_BF16;INT32` |
| 32 | `FloorDiv` | 2.470 | `1;` | `INT32;INT32` |
| 33 | `FloorMod` | 2.132 | `1;` | `INT32;INT32` |
| 34 | `MixedQuantSparseFlashMla` | 15.842 | `1,32,512;2596,128,1,608;2596,128,1,608;;1,1,512;1,2056;1,514;2;;;;1;1;1;;;32;1024` | `DT_BF16;DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_UNDEFINED;INT32;INT32;INT32;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;INT32;INT32;INT32;DT_UNDEFINED;DT_UNDEFINED;FLOAT;INT32` |
| 35 | `Neg` | 1.384 | `1,1,1,64` | `FLOAT` |
| 36 | `InplacePartialRotaryMul` | 3.411 | `1,1,32,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 37 | `DynamicMxQuant` | 5.867 | `1,4,4096` | `DT_BF16` |
| 38 | `TransposeQuantBatchMatMul` | 20.237 | `1,4,4096;4,4096,1024;1,4,64,2;4,64,1024,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 39 | `DynamicMxQuant` | 3.465 | `1,4096` | `DT_BF16` |
| 40 | `QuantBatchMatmulV3` | 18.187 | `1,4096;4096,4096;64,4096,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 41 | `HcPost` | 3.859 | `1,1,4096;1,1,4,4096;1,1,4;1,1,4,4` | `DT_BF16;DT_BF16;FLOAT;FLOAT` |
| 42 | `HcPre` | 11.257 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 43 | `RmsNorm` | 2.907 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 44 | `Cast` | 1.959 | `1,4096` | `DT_BF16` |
| 45 | `MatMulV3` | 10.061 | `1,4096;256,4096` | `FLOAT;FLOAT` |
| 46 | `ConcatD` | 2.963 | `1,4096;1,4096` | `DT_BF16;DT_BF16` |
| 47 | `ConcatD` | 2.147 | `1,256;1,256` | `FLOAT;FLOAT` |
| 48 | `MoeGatingTopKHash` | 3.223 | `1,256;256;;;` | `FLOAT;FLOAT;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |
| 49 | `MoeDistributeDispatchV3` | 15.344 | `4100;1,4096;1,6;;1;;;` | `INT32;DT_BF16;INT32;DT_UNDEFINED;BOOL;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |
| 50 | `GroupedMatmul` | 25.239 | `12,4096;128,128,256,16,32;;;;128,4096,64,2;;128;12,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT4_E2M1;DT_BF16;UINT64;FLOAT;DT_FLOAT8_E8M0;DT_BF16;INT64;DT_FLOAT8_E8M0` |
| 51 | `SwigluGroupQuant` | 4.865 | `12,4096;;1` | `DT_BF16;DT_UNDEFINED;INT64` |
| 52 | `GroupedMatmul` | 18.384 | `12,2048;128,64,256,16,32;;;;128,4096,32,2;;128;12,32,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT4_E2M1;DT_BF16;UINT64;FLOAT;DT_FLOAT8_E8M0;DT_BF16;INT64;DT_FLOAT8_E8M0` |
| 53 | `MoeDistributeCombineV3` | 26.903 | `4100;12,4096;1,6;1536;256;1,6;1;1;;;;12;;;;;;;` | `INT32;DT_BF16;INT32;INT32;INT32;FLOAT;INT32;BOOL;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;FLOAT;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |
| 54 | `DynamicMxQuant` | 3.952 | `1,4096` | `DT_BF16` |
| 55 | `QuantBatchMatmulV3` | 10.932 | `1,4096;2048,4096;2048,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 56 | `SwigluGroupQuant` | 2.822 | `1,2048;;` | `DT_BF16;DT_UNDEFINED;DT_UNDEFINED` |
| 57 | `QuantBatchMatmulV3` | 6.462 | `1,1024;4096,1024;4096,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 58 | `ForeachAddList` | 4.685 | `1,4096;1,4096;` | `DT_BF16;DT_BF16;FLOAT` |
| 59 | `HcPost` | 3.729 | `1,1,4096;1,1,4,4096;1,1,4;1,1,4,4` | `DT_BF16;DT_BF16;FLOAT;FLOAT` |

## 7. 参考资料

- 原始数据：第 2 节的 `ep0/kernel_details.csv`；同一采集下的 ep1、`operator_details.csv`、`communication.json` 和 `trace_view.json` 可供后续交叉验证。
- [C4 层 MoE 无 VQ2 流程详解](C4层MoE无VQ2流程详解.md)、[C4 层 MoE 带 VQ2 流程详解 feat0.3](C4层MoE带VQ2流程详解-feat0.3.md)。
