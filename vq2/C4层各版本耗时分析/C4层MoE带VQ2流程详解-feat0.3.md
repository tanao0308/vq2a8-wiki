# EP2 VQ2A8：单层 C4 算子流程与 MoE 详解

分析日期：2026-11-16。本文从现有 profiling 采集设备记录，展开一个单 token decode 的 C4 候选层及其 MoE。C4 指注意力压缩比，不是 4-bit 权重。样本来自 EP2 的 **ep0 / device 0**；不代表两卡合计，也不能直接当作整模型 TPOT。

## 1. 一图看流程

```text
[1,4,4096] → HcPre / RMSNorm → Q、KV 投影和 RoPE
  → indexer 压缩、量化、索引 → KV 压缩 → MixedQuantSparseFlashMla
  → 输出投影 / HcPost
  → HcPre / RMSNorm → router [1,256] → top-6
  → 本 rank 专家相关掩码 / MoeInitRoutingV3
  → 有效行掩码 → 路由 metadata → MXFP8 激活准备 → 计数处理
  → mixed_w2w4_moe_ffn_v4（单次完整专家 FFN）
  → 输出和有效性检查 → MoeFinalizeRoutingV2
  → 共享专家 MXFP8 投影和激活 → 分支组合 / HcPost
```

流程是按计算流记录归纳，不表示所有分支的依赖与并发已由关联 ID 证明。本窗口还有两条 `hcom_allReduce_AicpuKernel` 记录，导出 stream 为 N/A，见第 5 节。

## 2. 选样和统计口径

- 原始数据：`C:\Users\t00958607\Desktop\profiling\vq2a8\ASCEND_PROFILER_OUTPUT-ep2-vq\ep0\kernel_details.csv`。在 stream 8 按顺序选择第 11 个满足 `HcPre` 输入 `[1,4,4096]` 且到下一次 `HcPre` 前包含 `VllmAscendQuantLightningIndexerV2` 的候选层，与 [单层decodeC4差异分析](单层decodeC4差异分析.md) 使用的筛选规则一致。trace 未直接提供模型层号，不能认定与旧报告的候选是同一个物理层。
- 边界：注意力 `HcPre` 1794832211855191.802 µs，FFN `HcPre` 1794832211855464.933 µs，下一层注意力 `HcPre` 1794832211855695.754 µs。层间起点跨度 503.952 µs，时间戳精度以原 CSV 为准。
- stream 8 有 77 条设备记录，Duration 合计 **472.352 µs**：注意力 39 条 257.486 µs，FFN 38 条 214.866 µs。Duration 是逐记录求和，不是墙钟时间、关键路径或跨卡总延迟。
- `mixed_w2w4_moe_ffn_v4` 及若干自定义核的输入形状和类型为 N/A；不能从 CSV 得到本次实际专家 ID、权重类型、参与的有效行数或其内部阶段耗时。
- 本机参考源码 `D:\projects\vllm-ascend-vq2a8` HEAD `cf8b3559828756e5fd0d8e6e06efd0ff79769e26`，检查时工作区干净。尚未核对采集端 commit、二进制、checkpoint、运行参数，源码仅解释一种可核验实现，不能证明采样环境完全一致。

| 连续阶段 | 序号 | 条数 | Duration 和（µs） |
|---|---:|---:|---:|
| 注意力准备、Q/KV 投影与首次写入 | 1–14 | 14 | 71.638 |
| Indexer 投影、压缩与索引 | 15–27 | 13 | 74.265 |
| KV 压缩及稀疏注意力 | 28–32 | 5 | 52.074 |
| 注意力输出与残差 | 33–39 | 7 | 59.509 |
| FFN 前处理及门控 | 40–48 | 9 | 42.435 |
| 路由、专家计算和归并 | 49–63 | 15 | 124.345 |
| 共享专家与输出 | 64–77 | 14 | 48.086 |

## 3. 注意力：单 token C4

1–14：`HcPre / RmsNorm` 后，FP8 E4M3 激活和权重、E8M0 scale 的 `QuantBatchMatmulV3` 构造投影；Q 侧可见 `[1,32,512]` 与 RoPE，KV 侧 `[1,512]` 经 `KvCompressEpilog` 写入。形状是本 rank 实际导出形状，不应直接视为全模型头数。

15–27：indexer 投影及旋转后，第一处 `Compressor` 19.351 µs，`DynamicQuantV2` 和 `IndexerCompressEpilogV2` 准备索引数据，`VllmAscendQuantLightningIndexerV2` 11.724 µs。`4,256` 的 compressor 输入、indexer 以及第二处 compressor 共现，是该候选符合 C4 的证据，但 CSV 未直接写模型层号。

28–39：第二处 `Compressor` 27.004 µs；`MixedQuantSparseFlashMla` 17.511 µs，输入显示 BF16 query 与 FP8 E4M3 KV，缓存形状尾维为 608。后续 RoPE、`TransposeQuantBatchMatMul` 和 `QuantBatchMatmulV3` 输出并经 `HcPost` 返回四路 residual。缓存物理形状不能直接推算实际上下文长度。

## 4. MoE / FFN

### 4.1 路由与本地行

40–48：`HcPre`、`RmsNorm` 得 `[1,4096]`；转 FP32 后以 `[256,4096]` router 权重计算 256 维 logits，`MoeGatingTopKHash` 输出后续可见 `[1,6]` 路由工作项。6 是 token-expert 项数，不是 6 个 token。`Index → NotEqual → Cast → Mul` 对路由相关数据执行索引和掩码；依据形状推测涉及专家归属或有效性，但单靠 CSV 不能还原确切值或分配方式，也不能因算子名含 Hash 就断言使用了 hash 表。

49–58：`MoeInitRoutingV3` 准备专家行；`Range / ReduceSum / GreaterEqual / MaskedFill` 整理有效行，其中计数输入 `[128]`，结合 EP2 可与本 rank 专家分片相联系，但不能从计数形状确认每次选中的本地专家数。`_prefill_metadata_kernel` 在本机实现中准备和校验专家计数、有效行数及路由状态，名称含 prefill 不代表该样本是 prefill；`_prepare_activation_kernel` 准备 K32 MXFP8 输入；`_sanitize_device_counts_kernel` 整理设备计数。`ZerosLike` 与 `Fill` 为缓冲准备，`Fill` 的形状和具体用途未提供，不能仅凭名称断定其内存大小。该次 Fill 为 21.456 µs，单次记录不足以判定持续瓶颈。

### 4.2 完整混合专家 FFN

59–63：`mixed_w2w4_moe_ffn_v4` 一次耗时 **51.158 µs**；本机 ABI v4 实现为单次完整 FFN，内部处理 GateUp、激活、Down 和混合权重路径。随后 `_finish_full_ffn_kernel`、`_reduce_full_ffn_validity_kernel` 在参考实现中检查状态和非有限值、处理无效/填充行；`MoeFinalizeRoutingV2` 将专家结果按路由权重归并。

数学上，第 i 个选中专家计算 `y_i = W_D[e_i] · SwiGLU(W_GU[e_i] · x)`，再对有效项按权重 `p_i` 加权。具体裁剪阈值、精度舍入和跨 rank 归并顺序以采样配置和实际代码为准。本机文档的 VQ2 表示码本索引，MXFP4 为另一权重 bank；各专家 GateUp/Down 独立选类型，当前参考实现仅支持 VQ2/VQ2、VQ2/MXFP4、MXFP4/MXFP4。CSV 不显示本次选中专家的组合，不能将 51.158 µs 全部归因于 VQ2。

与旧 [C4层MoE带VQ2流程详解](C4层MoE带VQ2流程详解.md) 中两次 `mixed_w2w4_moe_ffn` 加两次 `GroupedMatmul` 的 staged 示例不同，本样本只显示一个 v4 完整 FFN 核。参考源码当前采用自然输入列顺序并拒绝旧 `.perm`，旧文档中的专家置换及 staged 实现不能直接套用本样本。两份记录的 EP、并行规模、版本和工作负载均未对齐，不能据此计算单一优化收益。

### 4.3 共享专家

64–77：`DynamicMxQuant → QuantBatchMatmulV3` 从 4096 投影到 2048，再经裁剪和逐元素激活，得到宽度 1024；第二次量化、投影回 4096。CSV 显示两次投影为 FP8 E4M3 激活及权重配 E8M0 scale。`Muls / ForeachAddList / HcPost` 组合结果并更新 residual。标量参数未导出，不能从算子名精确还原全部代数或系数。

## 5. 通信与局限

下表是整个层时间窗口内 stream 为 N/A 的通信记录；仅凭时间邻近不能证明其分别对应哪一次输出同步或将通信与计算直接相加。`HcclLaunchAicpuKernel` 等其他 stream 的 launch 记录未计入计算流合计。通信可能与设备计算重叠，缺少关联 ID 时不计算通信净开销。

| 类型 | 开始时间（µs） | Duration（µs） | 原始名称 |
|---|---:|---:|---|
| `hcom_allReduce_AicpuKernel` | 1794832211855447.300 | 11.067 | `hcom_allReduce_AicpuKernel_503_133_1` |
| `hcom_allReduce_AicpuKernel` | 1794832211855678.290 | 12.038 | `hcom_allReduce_AicpuKernel_503_134_1` |

本文件只分析 ep0；没有从 ep1 还原远端专家计算，也没有凭文件夹名推断通信拓扑或启动参数。要确认源码和通信关系，应核对采集端 commit、构建产物哈希、checkpoint metadata、启动参数、两 rank trace 和关联 ID。

## 6. 全部设备计算记录

以下按 stream 8 在原始 CSV 中的记录顺序编号，1–39 为注意力、40–77 为 FFN。耗时单位 µs；`—` 表示 profiler 未提供，空形状中的分号保留原始输入槽位。非计算流通信见上表。

| 序号 | 算子类型 | Duration | 输入形状 | 输入类型 |
|---:|---|---:|---|---|
| 1 | `HcPre` | 11.818 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 2 | `RmsNorm` | 2.677 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 3 | `ZerosLike` | 2.154 | `1,32,512` | `DT_BF16` |
| 4 | `DynamicMxQuant` | 3.723 | `1,4096` | `DT_BF16` |
| 5 | `QuantBatchMatmulV3` | 7.170 | `1,4096;1024,4096;1024,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 6 | `RmsNorm` | 1.960 | `1,1024;1024` | `DT_BF16;DT_BF16` |
| 7 | `DynamicMxQuant` | 2.327 | `1,1024` | `DT_BF16` |
| 8 | `QuantBatchMatmulV3` | 18.044 | `1,1024;16384,1024;16384,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 9 | `RmsNorm` | 5.499 | `1,32,512;512` | `DT_BF16;DT_BF16` |
| 10 | `InplacePartialRotaryMul` | 3.899 | `1,1,32,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 11 | `QuantBatchMatmulV3` | 5.128 | `1,4096;512,4096;512,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 12 | `RmsNorm` | 2.175 | `1,512;512` | `DT_BF16;DT_BF16` |
| 13 | `InplacePartialRotaryMul` | 2.433 | `1,1,1,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 14 | `KvCompressEpilog` | 2.631 | `4155586816;1,512;1` | `UINT8;DT_BF16;INT32` |
| 15 | `QuantBatchMatmulV3` | 10.821 | `1,1024;8192,1024;8192,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 16 | `InplacePartialRotaryMul` | 4.431 | `1,1,64,128;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 17 | `MatMulV3` | 4.251 | `64,128;128,128` | `DT_BF16;DT_BF16` |
| 18 | `Muls` | 2.519 | `64,128` | `DT_BF16` |
| 19 | `Compressor` | 19.351 | `1,4096;256,4096;256,4096;32977,2,512;4,256;128;1,64;1,64;1,131584;2;;1` | `DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;INT32;INT32;DT_UNDEFINED;INT32` |
| 20 | `MatMulV3` | 2.336 | `1,128;128,128` | `DT_BF16;DT_BF16` |
| 21 | `Muls` | 1.686 | `1,128` | `DT_BF16` |
| 22 | `MatMulV3` | 6.431 | `1,4096;64,4096` | `DT_BF16;DT_BF16` |
| 23 | `Muls` | 1.323 | `1,64` | `DT_BF16` |
| 24 | `DynamicQuantV2` | 5.949 | `1,64,128` | `DT_BF16` |
| 25 | `IndexerCompressEpilogV2` | 2.030 | `32977,32,1,132;1,128;1` | `UINT8;DT_BF16;INT32` |
| 26 | `Cast` | 1.413 | `1,64` | `DT_BF16` |
| 27 | `VllmAscendQuantLightningIndexerV2` | 11.724 | `1,64,128;32977,32,1,128;1,64;1,64;32977,32,1;2;;;1;1;1,2056;;1024;` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;FLOAT;FLOAT;FLOAT;INT32;DT_UNDEFINED;DT_UNDEFINED;INT32;INT32;INT32;DT_UNDEFINED;INT32;DT_UNDEFINED` |
| 28 | `Compressor` | 27.004 | `1,4096;1024,4096;1024,4096;32977,2,2048;4,1024;512;1,64;1,64;1,131584;2;;1` | `DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;FLOAT;FLOAT;INT32;INT32;DT_UNDEFINED;INT32` |
| 29 | `KvCompressEpilog` | 2.489 | `641514880;1,512;1` | `UINT8;DT_BF16;INT32` |
| 30 | `FloorDiv` | 2.733 | `1;` | `INT32;INT32` |
| 31 | `FloorMod` | 2.337 | `1;` | `INT32;INT32` |
| 32 | `MixedQuantSparseFlashMla` | 17.511 | `1,32,512;32977,32,1,608;32977,32,1,608;;1,1,512;1,8224;1,2056;2;;;;1;1;1;;;32;1024` | `DT_BF16;DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_UNDEFINED;INT32;INT32;INT32;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;INT32;INT32;INT32;DT_UNDEFINED;DT_UNDEFINED;FLOAT;INT32` |
| 33 | `Neg` | 2.108 | `1,1,1,64` | `FLOAT` |
| 34 | `InplacePartialRotaryMul` | 3.620 | `1,1,32,512;1,1,1,64;1,1,1,64` | `DT_BF16;FLOAT;FLOAT` |
| 35 | `DynamicMxQuant` | 4.821 | `1,4,4096` | `DT_BF16` |
| 36 | `TransposeQuantBatchMatMul` | 22.593 | `1,4,4096;4,4096,1024;1,4,64,2;4,64,1024,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 37 | `DynamicMxQuant` | 3.804 | `1,4096` | `DT_BF16` |
| 38 | `QuantBatchMatmulV3` | 18.330 | `1,4096;4096,4096;64,4096,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 39 | `HcPost` | 4.233 | `1,1,4096;1,1,4,4096;1,1,4;1,1,4,4` | `DT_BF16;DT_BF16;FLOAT;FLOAT` |
| 40 | `HcPre` | 12.498 | `1,4,4096;24,16384;3;24;` | `DT_BF16;FLOAT;FLOAT;FLOAT;DT_UNDEFINED` |
| 41 | `RmsNorm` | 2.731 | `1,4096;4096` | `DT_BF16;DT_BF16` |
| 42 | `Cast` | 1.661 | `1,4096` | `DT_BF16` |
| 43 | `MatMulV3` | 11.657 | `1,4096;256,4096` | `FLOAT;FLOAT` |
| 44 | `MoeGatingTopKHash` | 4.392 | `1,256;256;;;` | `FLOAT;FLOAT;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED` |
| 45 | `Index` | 3.053 | `256;1;2;1,6` | `INT32;INT64;INT64;INT32` |
| 46 | `NotEqual` | 2.469 | `1,6;` | `INT32;INT32` |
| 47 | `Cast` | 1.834 | `1,6` | `BOOL` |
| 48 | `Mul` | 2.140 | `1,6;1,6` | `FLOAT;FLOAT` |
| 49 | `MoeInitRoutingV3` | 10.850 | `1,4096;1,6` | `DT_BF16;INT32` |
| 50 | `Range` | 2.466 | `;;` | `INT64;INT64;INT64` |
| 51 | `ReduceSum` | 4.010 | `128;1` | `INT64;INT64` |
| 52 | `GreaterEqual` | 2.571 | `6;1` | `INT64;INT64` |
| 53 | `MaskedFill` | 3.371 | `6,4096;6,1;` | `DT_BF16;BOOL;DT_BF16` |
| 54 | `_prefill_metadata_kernel` | 6.149 | `—` | `—` |
| 55 | `_prepare_activation_kernel` | 5.399 | `—` | `—` |
| 56 | `_sanitize_device_counts_kernel` | 2.015 | `—` | `—` |
| 57 | `ZerosLike` | 2.636 | `6,4096` | `DT_BF16` |
| 58 | `Fill` | 21.456 | `—` | `—` |
| 59 | `mixed_w2w4_moe_ffn_v4` | 51.158 | `—` | `—` |
| 60 | `_finish_full_ffn_kernel` | 5.484 | `—` | `—` |
| 61 | `_reduce_full_ffn_validity_kernel` | 1.557 | `—` | `—` |
| 62 | `Cast` | 1.604 | `1,6` | `FLOAT` |
| 63 | `MoeFinalizeRoutingV2` | 3.619 | `6,4096;6;1,6` | `DT_BF16;INT32;DT_BF16` |
| 64 | `DynamicMxQuant` | 3.735 | `1,4096` | `DT_BF16` |
| 65 | `QuantBatchMatmulV3` | 11.213 | `1,4096;2048,4096;2048,64,2;1,64,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 66 | `ClipByValueV2` | 2.214 | `1,1024;;` | `DT_BF16;DT_BF16;DT_BF16` |
| 67 | `ClipByValueV2` | 1.542 | `1,1024;;` | `DT_BF16;DT_BF16;DT_BF16` |
| 68 | `Muls` | 2.355 | `1,1024` | `DT_BF16` |
| 69 | `Sigmoid` | 2.289 | `1,1024` | `DT_BF16` |
| 70 | `Mul` | 1.727 | `1024;1024` | `DT_BF16;DT_BF16` |
| 71 | `Add` | 1.933 | `1024;` | `DT_BF16;DT_BF16` |
| 72 | `Mul` | 1.371 | `1024;1024` | `DT_BF16;DT_BF16` |
| 73 | `DynamicMxQuant` | 2.273 | `1,1024` | `DT_BF16` |
| 74 | `QuantBatchMatmulV3` | 6.853 | `1,1024;4096,1024;4096,16,2;1,16,2` | `DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0` |
| 75 | `Muls` | 2.460 | `1,4096` | `DT_BF16` |
| 76 | `ForeachAddList` | 4.371 | `1,4096;1,4096;` | `DT_BF16;DT_BF16;FLOAT` |
| 77 | `HcPost` | 3.750 | `1,1,4096;1,1,4,4096;1,1,4;1,1,4,4` | `DT_BF16;DT_BF16;FLOAT;FLOAT` |

## 7. 参考资料

- 原始数据：本文第 2 节的 `kernel_details.csv`，同目录 `communication.json`、`communication_matrix.json` 和 `operator_details.csv` 可辅助后续关联。
- [原 C4 MoE VQ2 说明](C4层MoE带VQ2流程详解.md)、[单层 C4 差异分析](单层decodeC4差异分析.md)。
- [本机 GS32 集成说明](D:/projects/vllm-ascend-vq2a8/docs/vq2a8/vq2a8_gs32.md)、[混合算子说明](D:/projects/vllm-ascend-vq2a8/csrc/mixed_w2w4_moe_ffn/README.md)、[路由 metadata 实现](D:/projects/vllm-ascend-vq2a8/vllm_ascend/ops/triton/activation/vq2a8_gs32_routes.py)、[激活和有效性检查](D:/projects/vllm-ascend-vq2a8/vllm_ascend/ops/triton/activation/vq2a8_gs32.py)。
