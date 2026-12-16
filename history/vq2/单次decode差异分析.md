# DeepSeek-V4-Flash：Ascend 950 上单 token decode 与 VQ2A8 路径

> 样本：`ASCEND_PROFILER_OUTPUT-ep1c16-vq`，设备 7 / rank 0。结论只覆盖这份 trace。单位除特别注明外均为微秒（µs）。文中“观察”来自采样；“推断”是依据算子顺序、形状和参考源码的解释。采样的构建版本、量化权重配置及自定义算子源码未随数据提供，因此无法完全还原 VQ2 的位布局与内核算法。

## 1. 先看结论

- 此样本有三类 attention：纯 SWA、C4 / CSA、C128 / HCA；MoE 路由另有 hash 和普通路由两类。按 43 层模型与算子重复顺序推断，层 0、1 是 SWA + hash，层 2 是 C4 + hash，层 3 及以后为 C128/C4 交替 + 普通路由。采样内 43 层的算子模式吻合这个排列。原始模型配置还有第 44 项 `0`，不能把它当作 43 个主干层之一，也不能仅凭本采样断定 MTP 是否执行。[S1][S3]
- decode 样本在 stream 27 上，`HcPre` 输入是 BF16 `[1,4,4096]`，每个 token 产生 6 条专家路由，查询形状 `[1,64,512]`。流 61 的早期样本是 `[87,...]`，不应与所选单 token 样本混在一起。`1` 是本次该图的 token 维度，不能据此推断整次测试并发或上下文长度。[S1]
- 被测专家计算出现 `vq2a8_gs32_stage::*` 宿主算子和 `mixed_w2w4_moe_ffn` 设备核；每层两个这样的设备核，分处 SwiGLU 之前和之后。每个位置还出现一个 `GroupedMatmul`，输入显示 FP8 E4M3 激活和 FP4 E2M1 权重；随后有恢复、选择、相加。它们呈现混合精度分支的计算形态，但仅靠 trace 无法证明分支具体按专家、矩阵子块还是其他策略划分，也无法确定自定义核内部如何解码。[S1][S2]
- 例如同一轮三个样本的设备核耗时和分别是 SWA 745.464、C4 869.149、C128 770.449 µs。C4 较高主要来自额外的 indexer 和 compressor，但这是不同层的单次观察，不能直接当成同一层的受控性能对比。[S1]

## 2. 数据来源、选窗与可复现性

原始路径：`C:\Users\t00958607\Desktop\profiling\vq2a8\ASCEND_PROFILER_OUTPUT-ep1c16-vq`。本目录的 [decode_examples.csv](decode_examples.csv) 保留 5 个所选层所有设备记录及原始 CSV 行号；[extract_decode.py](extract_decode.py) 从原始 `kernel_details.csv` 按 stream 和 `HcPre` 边界重新生成。CSV 行号从 1 开始并包含表头；脚本内 stream 行号从 0 开始。

选择规则：按原始记录顺序仅保留 stream 27；每层以 attention 前的 `HcPre` 开始，到 FFN 的 `HcPost` 结束，下一次 attention `HcPre` 不含在内。该流总计 5160 个 `HcPre`，按每层两个得到 2580 个层片段，恰好是 60 × 43；第一组的 43 层压缩模式与官方配置吻合。下面把第二组的 0、2、3 号片段称为“推定层 0、2、3”；trace 不含显式层名或 step 标记，所以这是结构对齐而非直接的层号标注。两个附加样本是同组推定层 7、8，用于展示普通路由。

| 片段 | attention / 路由 | 原 CSV 行号 | 设备起点 (µs) | 核耗时之和 | attention 段核和 | FFN 段核和 | 首核到末核末尾 |
|---|---|---:|---:|---:|---:|---:|---:|
| 推定层 0 | SWA / hash | 16443–16654 | 1794448932100620.482 | 745.464 | 172.021 | 573.443 | 756.658 |
| 推定层 2 | C4 / hash | 16867–17096 | 1794448932102134.855 | 869.149 | 288.205 | 580.944 | 885.883 |
| 推定层 3 | C128 / 普通 | 17097–17308 | 1794448932103021.438 | 770.449 | 194.765 | 575.684 | 783.365 |
| 推定层 8 | C4 / 普通 | 18185–18410 | 1794448932107132.461 | 857.098 | 280.825 | 576.273 | 867.376 |

attention 段包含首个 `HcPre` 至首个 `HcPost`；FFN 段从第二个 `HcPre` 至第二个 `HcPost`。核和是所选 stream 上列出的 duration 之和；首末时间差包含该流上的间隙，但都不是端到端 token latency，也不能等同于全设备 critical path。`step_trace_time.csv` 的 Step 为空，不能利用它验证具体 decode step。[S1]

## 3. 一层的共同计算流

```mermaid
flowchart TD
  X[输入 x: 1 × 4 × 4096] --> HP1[HcPre + RMSNorm]
  HP1 --> Q[Q: 4096 → 1024 → 64 × 512]
  HP1 --> KV[KV: 4096 → 512 + RoPE + 写滑窗缓存]
  HP1 --> COMP[可选: Compressor / C4 indexer]
  Q --> AT[SparseFlashMla]
  KV --> AT
  COMP --> AT
  AT --> OP[逆 RoPE + 分组输出投影 + 输出投影]
  OP --> HS1[HcPost]
  HS1 --> HP2[HcPre + RMSNorm]
  HP2 --> ROUTE[router 4096 → 256 / top-6 / dispatch]
  ROUTE --> UP[VQ2 分支及 FP4 分支: gate/up]
  UP --> ACT[clamp + SwiGLU]
  ACT --> DOWN[VQ2 分支及 FP4 分支: down]
  DOWN --> FINAL[按路由权重合并]
  HP2 --> SHARED[共享专家 MLP]
  FINAL --> ADD[与共享专家输出组合]
  SHARED --> ADD
  ADD --> HS2[HcPost → 1 × 4 × 4096]
```

这是数据依赖示意，图中分叉不代表硬件并发。模型代码的层顺序是两次 `hc_pre → RMSNorm → 子层 → hc_post`；HcPre 将 4 路 residual 混合成 `[1,4096]` 并生成 post/comb，HcPost 用子层结果与原 residual 重新混合。此处 `hc_mult=4` 是观察值，`[1,4,4]` 是混合系数形状，不是 4 个 Transformer 层。[S1][S4]

### 3.1 Attention 公共部分：以推定层 0 为例

| 顺序 | 算子和本次输入 | 作用 / 该次耗时 |
|---|---|---|
| 1 | `HcPre`, `RmsNorm` | 4 路状态汇聚、归一化；HcPre 9.834 |
| 2 | `DynamicMxQuant` + `QuantBatchMatmulV3`: `[1,4096] × [1024,4096]` | Q 低秩投影得到 `[1,1024]`，矩阵核 6.449 |
| 3 | RMSNorm，量化，`QuantBatchMatmulV3`: `[1,1024] × [32768,1024]` | 展开为 `64 × 512`，矩阵核 25.820；随后 Q RMSNorm 与部分 RoPE |
| 4 | 量化 + `QuantBatchMatmulV3`: `[1,4096] × [512,4096]`，RMSNorm、RoPE、`ScatterNdUpdate` | 生成并写入滑窗 KV；矩阵核 4.661 |
| 5 | `SparseFlashMla`: Q `[1,64,512]` | SWA 注意力 11.216；本层没有压缩 KV 和 indexer |
| 6 | 逆 RoPE，`DynamicMxQuant` + `TransposeQuantBatchMatMul`，再量化 + `QuantBatchMatmulV3` | 分组输出投影 `[1,8,4096] → [1,8,1024]`，再 `[1,8192] → [1,4096]`；两个矩阵核 38.023、24.936 |
| 7 | `HcPost` | 与四路 residual 混合，3.940 |

所列量化矩阵核的激活/权重 dtype 是 `FLOAT8_E4M3FN`，scale 是 `FLOAT8_E8M0`；这说明该部分走 MX 格式的 FP8 计算，不能把它统称为 VQ2。算子权重形状是 trace 记录的存储/转置形式，箭头表示逻辑投影方向。[S1][S4][S5]

### 3.2 三种 attention 的差异

| 类别 | 样本 | 额外算子与具体形状 | 对注意力数据的影响 |
|---|---|---|---|
| SWA | 层 0，行 16443–16465 | 无 Compressor / indexer；`SparseFlashMla` 仅原始缓存 | 主要读取近期滑窗 KV；窗口大小以运行配置为准 |
| C4 / CSA | 层 2，行 16867–16907 | indexer `Compressor`（输出宽度 128）17.379；`VllmAscendQuantLightningIndexerV2` 12.039；attention `Compressor`（宽度 512）22.455；`SparseFlashMla` 20.820 | 滑窗 + 压缩 KV，indexer 为压缩 KV 选择稀疏索引；Q-indexer 是 `[1,64,128]` |
| C128 / HCA | 层 3，行 17097–17123 | 一个宽度 512 的 `Compressor` 16.400；无 lightning indexer；`SparseFlashMla` 11.223 | 滑窗 + 128 倍压缩 KV；该路径不输入 C4 的 top-k 索引 |

C4 样本中 `DynamicQuantV2`、`IndexerCompressEpilogV2` 和 `VllmAscendQuantLightningIndexerV2` 组成 indexer 量化及搜索相关路径；`Compressor` 的两个实例分别服务 indexer 和 attention。`SparseFlashMla` 的 C4 输入出现原始/压缩 cache 和 `[1,1,512]` 索引；C128 则有两种 cache、无该索引。源码中的 `compress_ratio == 4` 分支也对应 indexer / `cmp_sparse_indices`。[S1][S5] 压缩比是沿序列构造历史表示，不是把模型权重量化成 4/128 bit。官方配置的 `index_topk=512`、`sliding_window=128` 仅作模型参考，trace 未提供完整运行时配置。[S3]

## 4. MoE 和 VQ2：以 C4 + 普通路由的推定层 8 为例

### 4.1 先路由，再做两次专家投影

1. 第 18226 行 `HcPre` 后做 RMSNorm；`Cast` 和 `MatMulV3` 得到 `[1,256]` 路由 logits。第 18230 行 `MoeGatingTopKHash` 的输入为 `"1,256;256;;;"`，没有 hash 表；该算子名包含 Hash 不代表此实例使用 hash 表。层 0/2 的相应输入则出现 `[129280,6]` 表，符合早期 hash 路由。[S1][S4]
2. `MoeInitRoutingV3` 输入 `[1,4096]`、`[1,6]`，产生专家重排后的 6 条 token-expert 工作项；6 是选择的专家数，256 是路由候选维度，不应把两者混淆。[S1]
3. 第一次投影对应 gate/up：`_route_metadata_kernel` → `_gather_hidden_kernel` → `_prepare_activation_kernel` → 若干合法性/掩码计算 → `mixed_w2w4_moe_ffn`（37.641）→ 恢复/选择等 → 另一组准备 → `GroupedMatmul`（24.219，FP8 × FP4）→ 恢复/相加。输出随后 `Cast`、两次 `Slice` / `ClipByValueV2`、`Swish`、`Mul`：逻辑上是受限的 `SiLU(gate) × up`，把 `[6,4096]` 分成两个 `[6,2048]`。[S1]
4. 第二次投影对应 down：再次准备 → `mixed_w2w4_moe_ffn`（21.289）→ 恢复/选择 → 第二组准备 → `GroupedMatmul`（21.547，输入 `[6,2048]`，FP8 × FP4）→ 恢复/相加。`MoeFinalizeRoutingV2` 使用 `[6,4096]` 和 `[1,6]` 权重将路由结果归约回 `[1,4096]`，3.732。[S1]
5. 紧随其后的共享专家路径是 `DynamicMxQuant` / `QuantBatchMatmulV3`、受限 SwiGLU、第二次量化矩阵乘，矩阵核分别 14.005、8.197；`Muls`、`ForeachAddList` 合并后 `HcPost`。共享专家和路由专家的逻辑组合参照模型源码，trace 上这些核按 stream 27 顺序出现。[S1][S4]

每一投影之前多次出现 `_route_metadata_kernel`、`_gather_hidden_kernel`、`_prepare_activation_kernel`，前后夹杂 `Equal`、`ReduceAll`、`LogicalAnd`、`ClipByValueV2`、`SelectV2`、`GatherV2`、`IsFinite`、`Add` 等。它们的可见作用是构造/检查路由元数据、准备输入、掩码/恢复/合并；精确条件需源码证明。不能只加两个 mixed_w2w4 kernel 的耗时，就称为完整 VQ2 路径耗时。[S1]

### 4.2 VQ2 到底做了什么：证据边界

- **可直接确认**：宿主记录包括 `vq2a8_gs32_stage::prepare_device_routes`、`::device_routes_status`、`::project_grouped_device` 和 `Vq2a8Gs32StageProjectGroupedDevice`；设备侧每层在 gate/up 和 down 各看到一次 `mixed_w2w4_moe_ffn`。在选定层，两个自定义核的 Input Shapes、Input Data Types 都是 `N/A`。宿主记录见 [S2]；设备顺序和行号见 [S1] 和样本 CSV。
- **有依据但仍是推断**：`vq2a8`、`gs32` 命名提示 2-bit 权重路径、8-bit 激活和 32 粒度分组，`project_grouped_device` 提示按路由分组的投影；该命名本身不是格式规范。gate/up、down 两段各有 `mixed_w2w4_moe_ffn` 路径和 FP4 `GroupedMatmul`，并在激活前/最终路由前做恢复和相加，符合混合量化专家投影的结构。不能凭算子名断定 `mixed_w2w4_moe_ffn` 每一输入的实际位宽、量化分组维度或 FP4 分支的拆分规则。
- **尚不能确认**：权重是否采用向量量化 codebook、codebook 大小与向量维度、2-bit 打包次序、scale/zero-point 格式、激活 A8 的数值类型及缩放方式、反量化是在片上融合还是先展开、累加精度、W2/W4 分配规则，以及路由状态检查的具体含义。这些不能从 `N/A` 字段反推。泛化的“用索引查码本再乘激活”只是 VQ 的一种可能实现，不应当作本 kernel 的事实。
- **要补齐的证据**：本次实际部署的 `vq2a8_gs32_stage` 注册/调用及 `mixed_w2w4_moe_ffn` kernel 源码或编译版本；权重目录的量化配置与 tensor metadata；运行参数、模型 config、vLLM/vLLM Ascend commit、trace 对应的 host API 与 graph replay 关系。拿到这些后可逐项对照 index、codebook、scale、分组与融合顺序，补出真正的位级计算公式。

同一 stream 的这两条路径在采样中先后出现；没有证据说明它们彼此重叠。`GroupedMatmul` 的第一个权重维度如 14、58 是该调用的张量形状，不能直接说本 token 激活了 14 或 58 个专家。[S1]

### 4.3 用同一层看耗时，不把核名当整个子层

| 推定层 8 的记录 | 具体时间 (µs) | 解释 |
|---|---:|---|
| gate/up 的 mixed_w2w4 设备核 | 37.641 | 第 18270 行 |
| gate/up 的 FP8 × FP4 GroupedMatmul | 24.219 | 第 18298 行 |
| down 的 mixed_w2w4 设备核 | 21.289 | 第 18346 行 |
| down 的 FP8 × FP4 GroupedMatmul | 21.547 | 第 18374 行 |
| 两个 mixed_w2w4 核之和 | 58.930 | 仅设备核，不含准备、检查、恢复 |
| 两个 GroupedMatmul 之和 | 45.766 | 仅矩阵核，不含准备、检查、恢复 |
| 整个 FFN 段设备核之和 | 576.273 | 包括 Hc、router、两条分支、辅助算子、共享专家和合并 |

按此单样本观察，辅助小核数量很多，说明需要进一步用范围聚合与消融测量来定位其开销；这些核的名字、数量或单次耗时本身不足以证明某个检查可安全删除，也不足以证明 VQ2 对端到端吞吐的提升或下降。要比较 VQ2 与其他量化方案，需相同输入长度、batch、模型、并行、图模式和预热条件的配对测量。

## 5. 数据来源与版本说明

- **[S1] 本次原始设备记录**：`C:\Users\t00958607\Desktop\profiling\vq2a8\ASCEND_PROFILER_OUTPUT-ep1c16-vq\kernel_details.csv`；字段 `Stream ID`、`Type`、`Start Time(us)`、`Duration(us)`、输入输出形状及 dtype。所选行见 [decode_examples.csv](decode_examples.csv)，转换逻辑见 [extract_decode.py](extract_decode.py)。`ascend_pytorch_profiler_0.db` 的 `NPU_INFO` 为 `Ascend950`，`RANK_DEVICE_MAP` 为 `(0,7)`。
- **[S2] 本次 host 算子记录**：同目录 `operator_details.csv`，例如第 1044、1085、1100、1101 行；宿主记录有同名重复调用，且单独的 host timing 不能无条件与所选 graph replay 中的设备核逐一绑定。`ascend_pytorch_profiler_0.db` 的 `STRING_IDS` / `PYTORCH_API` 包含相同 VQ 名称。
- **[S3] 原厂参考模型配置**：[DeepSeek-V4-Flash 固定 revision 的 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json)。用于解释 43 层、压缩排列、头数和专家数量；不能证明采样加载了完全相同的权重或配置。
- **[S4] 本机参考模型实现**：`C:\Users\t00958607\Documents\ChatGPT\vllm-ascend-workspace\vllm-ascend\vllm_ascend\models\deepseek_v4\model.py`，检出 commit `67ff52cf1db80879a99613e899849a6314b9a575`，重点为 `DeepseekV4MoE`、`DeepseekV4Attention`、decoder layer `forward`。本机版本不一定是采集端版本，故只用来解释可能的模型语义，不证明采集端具体实现。
- **[S5] 本机参考 attention 实现**：同仓库 `vllm_ascend\attention\dsa_v1.py` 中 `_forward` 附近 `compress_ratio` 分支及 `SparseFlashMla` 参数；同样存在版本不一致限制。模型结构可参考 [DeepSeek 官方模型卡](https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf)。

本分析未运行 NPU、未修改原始 profiling；没有可用的采集端 VQ 源码或实际部署 config。MindIE Agent 本地知识服务状态检查因运行环境缺少 Python 模块而不可用，本报告使用原始 trace、可读本地源码和公开配置独立完成。
