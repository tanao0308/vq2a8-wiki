# DeepSeek V4.1 推理优化 PR 调研

[返回 VQ2A8 知识库](../VQ2A8知识库.md) · [模型结构与 Prefill 补算](../model/DeepSeek-V4.1-Flash模型.md) · [MoE 路由](../code/VQ2A8路由.md) · [专家计算](../code/VQ2A8专家计算.md)

调研日期为 2026-12-25。本文从 [vLLM-Ascend 的开放 PR](https://github.com/vllm-project/vllm-ascend/pulls?q=is%3Apr+is%3Aopen+%22V4.1%22) 中选取 84 项，覆盖标题或正文提及 DeepSeek V4.1 的工作及相关共享路径。检索时有 17 项处于 Draft，后续状态以各 PR 页面为准。本文没有在本地复现实验。重点项核对了作者的测试说明，部分条目仅按标题和状态归类，供后续读代码时定位。

**阅读建议**　先确认运行路径，再按实测瓶颈选择候选项。W4A8、FP4、DeepGEMM MegaMoE 和 VQ2A8 混合专家算子具有不同的输入、布局和通信约束。表中的百分比来自不同环境，不能叠加或直接作为 W2A8 的预期收益。

## 1. 按瓶颈选取候选项

| 实测现象 | 优先阅读 | 第一项验证 |
| --- | --- | --- |
| PCP 开启后 DSpark 辅助状态通信耗时高 | [#23279](https://github.com/vllm-project/vllm-ascend/pull/23279) | 三层辅助状态是否先全部收集再投影；核对每个 rank 的字节量和输出一致性。 |
| MoE 激活 AllGather 暴露在关键路径上 | [#28131](https://github.com/vllm-project/vllm-ascend/pull/28131) | 验证本地量化、FP8 数据和 scale 一起通信、下游直接消费，避免二次量化。 |
| 短 Prefill 时 NPU 等 CPU 或 DP 同步 | [#26103](https://github.com/vllm-project/vllm-ascend/pull/26103) | 先确认使用 MRv2 Eager DeepGEMM MegaMoE，定位 Gloo 等待和跨 rank 决策。 |
| 主存 Engram 查表时 NPU 等待明显 | [#28173](https://github.com/vllm-project/vllm-ascend/pull/28173) | 先做第 2 节的收益上限核算。HBM 驻留、TP 分片和共享主存不能混作一个基线。 |
| 混合批次的 Indexer 占用高 | [#27455](https://github.com/vllm-project/vllm-ascend/pull/27455) | 记录各形状占比，再评估 MQA 路径的 Top-K 正确性、内存和时延。 |
| 低并发 Decode 下 EP 空闲 rank 多 | [#26202](https://github.com/vllm-project/vllm-ascend/pull/26202)、[#27451](https://github.com/vllm-project/vllm-ascend/pull/27451) | 分开测试并行拓扑、内核和采样策略，保持投机参数一致。 |

## 2. Engram 查表能否让 Prefill 吞吐提高 59%～71%？

**这组数字是特定服务配置下的冷 Prefill 窗口吞吐。作者没有给出足以将全部收益归因于 Engram 查表的关键路径分解。** 如果本地同负载下查表及其引起的不可重叠等待只占 10%，消除这部分开销最多使吞吐提升约 11.1%，应先排查两边的基线差异。

### 2.1 测量条件和原始结果

依据 [#28173 的测试说明及 Cold prefill with one output token 表](https://github.com/vllm-project/vllm-ascend/pull/28173)，模型为 DeepSeek-V4.1-Flash-1017，8 张 Ascend 950DT，Prefill 与 Decode 混部，DP8/TP1/EP8。每个 rank 的调度预算为 4,096 token，启用共享主存卸载、DSpark 5、SWA bounded replay 128 和 MegaMoE。作者在同一服务进程和同一组表中切换阈值，对比的是带运行时补丁的镜像，尚未在完整 PR 分支上全新部署复测。

- **基线**　NPU 经 UVA 随机读取主存中的共享 MXFP8 表。
- **优化**　符合条件的 Eager 步将各层哈希一次性传到 CPU，在锁页内存中集中收集码值与 E8M0 scale，异步拷回 NPU 后沿用原反量化。对照阈值为 0 和每 rank 1,024 token。额外成本包括同步、CPU 和锁页内存。
- **口径**　并发 32，冷请求只生成 1 个 token。每组预热 32 个请求，测量 64 个请求，配对 3 轮取各组中位数。每卡吞吐为输入 token 总数除以 8，再除以首个请求提交到最后一个响应完成的墙钟时间。它包含调度、排队和尾部等待。

| 输入长度 | UVA 输入 tok/s/卡 | CPU 输入 tok/s/卡 | 吞吐变化 | 同工作量耗时缩短 | P95 TTFT，秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 9,777 | 15,539 | +58.9% | 37.1% | 1.900 → 1.203 |
| 8K | 10,219 | 17,114 | +67.5% | 40.3% | 3.365 → 2.070 |
| 16K | 10,664 | 17,988 | +68.7% | 40.7% | 6.320 → 3.745 |
| 32K | 10,867 | 18,563 | +70.8% | 41.5% | 12.273 → 7.197 |

**改变输出长度后，结果明显变化。** 冷请求生成 128 token、并发 32 时，4K、8K、16K 的每卡输出吞吐分别变化 +3.2%、+21.2%、+40.9%，这三组都被作者标记为波动较大。并发 8 时，4K 和 8K 分别回退 5.4% 和 7.2%。32K 并发 32 下两边都有长停顿，不宜用该点估计稳态收益。输入吞吐和输出吞吐应分别报告。

### 2.2 用关键路径占比检验收益上限

固定请求工作量，假设只有查表及其直接等待改变，其他工作、并行度与调度均保持不变。令 f 为这部分在原始墙钟关键路径中的占比，s 为它自身的加速倍数。按 Amdahl 定律：

```text
总吞吐倍数 S = 1 / (1 - f + f/s)
所需占比 f = (1 - 1/S) / (1 - 1/s)
完全消除这段耗时时，最大吞吐增幅 = f / (1 - f)
```

| 假设 | 推算结果 |
| --- | --- |
| 原有关键路径占比 5% / 10% / 20% | 极限吞吐增幅分别为 5.3% / 11.1% / 25.0% |
| 要达到表中的 4K～32K 收益，查表耗时完全消失 | 原有占比至少约 37.1%～41.5% |
| 查表及等待加速 2 倍 | 原有占比需约 74.2%～82.9% |
| 查表及等待加速 5 倍 | 原有占比需约 46.4%～51.8% |

以 32K 为例，按原表每卡吞吐折算，每处理 4,096 个输入 token 的等效墙钟时间从约 377 ms 降至 221 ms，差约 **156 ms**。其余三种输入折算的差值也在 155～162 ms 之间。这个量可以拿来核对时间线，但它并非实测单次 forward 或单个 kernel 的耗时。

如果实测阻塞远小于这个量，应检查主存随机访问、NUMA 和 CPU 绑核、流间等待、最慢 rank 拖累、调度批次变化及长尾停顿。它们是待验证的解释。不能把所有流的 Engram kernel 时间相加当作占比，也不能把已经与其他工作重叠的时间再计为收益。

### 2.3 最小复测方案

1. 在相同镜像、模型、并行拓扑和主存表上做 UVA → CPU → UVA 配对，固定 CPU 亲和性、缓存命中、请求到达顺序、调度预算、草稿长度与采样参数。记录开关命中次数及实际每步 token 数。
2. 先对比 8K 和 16K 输入，分别跑并发 8/32、输出 1/128；长上下文再补 32K。每组至少做 3 轮，保留单轮原始值和 p95，区分冷请求与前缀命中。
3. 对齐各 rank 的同一批次，抓取 UVA 读取、CPU gather、D2H/H2D、反量化、流同步和集合通信等待。按最慢 rank 的关键路径去重，分别比较服务窗口吞吐与稳态设备 step。
4. 核对相同 ID 的解码结果和模型精度，记录主存、锁页内存、HBM 峰值与 CPU 使用率。若吞吐变化无法由关键路径变化解释，保留结论为“服务窗口观察到差异，查表贡献尚未分离”。

## 3. 判断性能数据能否复用

| PR | 作者测试范围 | 结论边界 |
| --- | --- | --- |
| [#23279](https://github.com/vllm-project/vllm-ascend/pull/23279) | 16K/32K 输入，输出 32，输出吞吐分别 +3.0%/+1.0% | 约 1/3 指辅助状态 AllGather 的数据量，不代表总通信量。 |
| [#26103](https://github.com/vllm-project/vllm-ascend/pull/26103) | 950DT 八卡，Prefill 生产端每 rank 步预算 1K、2K、8K、16K | 吞吐分别 +7.89%、+7.14%、−0.04%、+0.44%。基线早于后续跳层改动，只能代表该版本和配置。 |
| [#26202](https://github.com/vllm-project/vllm-ascend/pull/26202) | TP8 相对 DP8/EP8，16K 输入、256 输出，并发 1/8 | 输出吞吐分别为 1.565 倍和 1.050 倍。低并发时 EP 有空闲 rank，不能把差值归给单个融合算子。 |
| [#27451](https://github.com/vllm-project/vllm-ascend/pull/27451) | 950DT 八卡、TP8，DSpark M=6，四组流式用例 | 其中一组 Decode 达约 1,401 tok/s。绝对值依赖接受长度与软硬件栈，不是相对主线的加速比。 |
| [#27455](https://github.com/vllm-project/vllm-ascend/pull/27455) | 950DT 单卡合成输入，C1/C2 的四组算子对比 | 局部耗时下降 21.5%～85.1%，没有完整模型服务测量。 |

## 4. 分模块 PR 索引

链接指向官方 PR。Draft 为检索时的草稿状态。最后一列包含作者报告的结果或本项目移植时建议核查的条件。

### 4.1 Attention、FlashMLA 与 Indexer（12 项）

| PR | 优化方向 | 数据或核查重点 |
| --- | --- | --- |
| [#27455](https://github.com/vllm-project/vllm-ascend/pull/27455) | A5 混合 Prefill/Decode 改用 MQA | 只测了合成输入的真实 NPU 算子，需核对 Top-K 一致性和端到端时延。 |
| [#26128](https://github.com/vllm-project/vllm-ascend/pull/26128) | A5 将局部 SWA 写入与 Q 投影重叠 | 检查辅助流等待点，作者早期集成测试收益不足 0.3%。 |
| [#24598](https://github.com/vllm-project/vllm-ascend/pull/24598) Draft | Ascend 950 Decode 输入投影 | 检查当前主线已合入的投影实现，避免覆盖模型加载和量化路径。 |
| [#27398](https://github.com/vllm-project/vllm-ascend/pull/27398) | 原生 FlashMLA 支持 TP1/2/4/8 | 适合对比不同 TP 下的本地头数和通信代价。 |
| [#25708](https://github.com/vllm-project/vllm-ascend/pull/25708) | A2/A3 大批量稀疏索引排序 | 排序微测 2.37～3.55 倍，最大测试形状多用约 384 MiB 临时显存。 |
| [#21658](https://github.com/vllm-project/vllm-ascend/pull/21658) | 跨 TP 切分 Indexer Query 行 | 8 张 910B，W4A8、关闭投机解码，并发 6/15 时 TTFT 分别下降 10.79%/16.49%。 |
| [#21526](https://github.com/vllm-project/vllm-ascend/pull/21526) | A2/A3 融合 Indexer 前处理 | 核对输入布局、量化方式和回退条件。 |
| [#20672](https://github.com/vllm-project/vllm-ascend/pull/20672) | Indexer 权重投影与其他计算重叠 | 检查是否与现有 DSA 辅助流争用。 |
| [#21183](https://github.com/vllm-project/vllm-ascend/pull/21183) | 融合 SWA KV 缓存准备 | 检查 RoPE、归一化和写入顺序。 |
| [#22569](https://github.com/vllm-project/vllm-ascend/pull/22569) Draft | A3 融合 MLA 前处理 | 仅在算子和布局匹配时评估。 |
| [#23765](https://github.com/vllm-project/vllm-ascend/pull/23765) | 小批量 Eager 下选择性使用多流 | 比较启动开销与实际掩盖时间。 |
| [#28132](https://github.com/vllm-project/vllm-ascend/pull/28132) | 启动时预编译 Indexer QW 模板 | 分别看启动时间、首请求和稳态。 |

### 4.2 MoE、FFN 与通信（15 项）

| PR | 优化方向 | 数据或核查重点 |
| --- | --- | --- |
| [#28131](https://github.com/vllm-project/vllm-ascend/pull/28131) | 非 SP 的 PCP AllGather 前量化 W4A8/W4A4 MXFP 激活 | W4A8 激活主体从 BF16 变为 FP8，另计 scale、对齐和同步；W2A8 需单独适配。 |
| [#26202](https://github.com/vllm-project/vllm-ascend/pull/26202) | A5 TP-MoE 融合 MLP、路由和反排列 | 对比 TP8 与 DP8/EP8，混有并行策略差异。 |
| [#28430](https://github.com/vllm-project/vllm-ascend/pull/28430) Draft | A5 DeepGEMM MegaMoE 接入 MoonEP | 核对通信后端和专家权重格式。 |
| [#27536](https://github.com/vllm-project/vllm-ascend/pull/27536) Draft | 950DT EP16 Decode 自适应分核 | 按负载在 20/24/28 核间选择；混合精度专家需另测。 |
| [#27895](https://github.com/vllm-project/vllm-ascend/pull/27895) Draft | 短 SWA 补算尾段走低时延 MegaMoE | TP1 且 DP/EP 组一致，关注短尾和跨 rank 一致性。 |
| [#26103](https://github.com/vllm-project/vllm-ascend/pull/26103) | Eager DeepGEMM MegaMoE 跳过部分 DP 元数据同步 | MRv2 路径，需确认实际调用后端及跳层决策。 |
| [#23864](https://github.com/vllm-project/vllm-ascend/pull/23864) | Decode 共享专家与路由专家多流重叠 | 观察共享专家结束事件是否落在主流关键路径。 |
| [#23780](https://github.com/vllm-project/vllm-ascend/pull/23780) | Fused MC2 下开启共享专家多流 | 核对 MC2 模式和工作区生命周期。 |
| [#26280](https://github.com/vllm-project/vllm-ascend/pull/26280) | DP 不均衡时减少通信与重复专家计算 | 按 rank 观察有效 token、填充和尾部等待。 |
| [#25737](https://github.com/vllm-project/vllm-ascend/pull/25737) | A2 W4A8 AllGather 的 owner routing | DP=EP、PCP=1，8 张 A2 上 8K/16K 单输出场景吞吐提升 6.7%/9.3%。 |
| [#24661](https://github.com/vllm-project/vllm-ascend/pull/24661) | A2 在 DP AllGather 前执行 Top-K | 检查路由索引、权重和 token 顺序。 |
| [#21417](https://github.com/vllm-project/vllm-ascend/pull/21417) | PCP=1 时跳过 MoE AllGather 填充 | 覆盖不同 rank 长度和空 rank。 |
| [#25741](https://github.com/vllm-project/vllm-ascend/pull/25741) | A2 W4A8 Prefill 微批次 SDMA 流水 | 检查通信是否真的与计算重叠。 |
| [#26736](https://github.com/vllm-project/vllm-ascend/pull/26736) | A3 W4A8 Fused MC2 权重预打包 | 与 VQ2/MXFP4 混合权重布局分别核对。 |
| [#25096](https://github.com/vllm-project/vllm-ascend/pull/25096) | 常驻专家池 | 评估专家分布、额外显存和跨层复用。 |

### 4.3 Engram 存储与计算（13 项）

| PR | 优化方向 | 数据或核查重点 |
| --- | --- | --- |
| [#28173](https://github.com/vllm-project/vllm-ascend/pull/28173) | 共享 MXFP8 主存表的 CPU 批量查表 | 先看上文收益核算。仅在 Host UVA 位于关键路径时优先复测。 |
| [#28163](https://github.com/vllm-project/vllm-ascend/pull/28163) Draft | Mooncake CPU 卸载 | 比较单机共享内存与跨进程访问开销。 |
| [#27896](https://github.com/vllm-project/vllm-ascend/pull/27896) Draft | 大批量未旋转 Prefill 复用 HBM Gate | 作者两实例测得 +0.71%/+0.81%，与基线波动接近。 |
| [#24019](https://github.com/vllm-project/vllm-ascend/pull/24019) | 独立 A5 服务共享原生 MXFP8 表 | 主要看主存容量、生命周期与多实例争用。 |
| [#24483](https://github.com/vllm-project/vllm-ascend/pull/24483) Draft | 用 DeepEP 按行分片高 EDP 的嵌入表 | 核对跨卡流量和热点分布。 |
| [#23575](https://github.com/vllm-project/vllm-ascend/pull/23575) | A5 CANN 独立通信组共享表 | 检查通信组创建、资源竞争与回退。 |
| [#26986](https://github.com/vllm-project/vllm-ascend/pull/26986) | Engram SSD 卸载 | 区分容量收益、冷热命中率与长尾时延。 |
| [#26164](https://github.com/vllm-project/vllm-ascend/pull/26164) Draft | A5 MemFabric 与 MFlashKV 只读 SSD 卸载 | 关注依赖和缓存策略。 |
| [#20727](https://github.com/vllm-project/vllm-ascend/pull/20727) | TP 切分 Engram WKV 投影 | 与 #19951 对照，先核对实现差异。 |
| [#19951](https://github.com/vllm-project/vllm-ascend/pull/19951) | 按 TP rank 分片 Engram WKV | 比较局部投影与集合通信的成本。 |
| [#19372](https://github.com/vllm-project/vllm-ascend/pull/19372) Draft | 多层 Engram 合并为一次 Triton Gather | 减少启动次数与改善主存访问是两类收益，分别测量。 |
| [#26106](https://github.com/vllm-project/vllm-ascend/pull/26106) Draft | A3 主存表无损 INT8 压缩 | 检查适用数据格式、还原代价与实际压缩率。 |
| [#27546](https://github.com/vllm-project/vllm-ascend/pull/27546) Draft | A2 主存表无损 INT8 压缩 | 单独验证 A2 后端。 |

### 4.4 DSpark 与投机解码（14 项）

| PR | 优化方向 | 数据或核查重点 |
| --- | --- | --- |
| [#28454](https://github.com/vllm-project/vllm-ascend/pull/28454) | 树形投机解码 | 已报告四卡裁层模型功能检查，仍需完整模型精度、接受长度与吞吐。 |
| [#26990](https://github.com/vllm-project/vllm-ascend/pull/26990) | 校准 DSpark 验证成本并在 DP 间选择共同图 | 作者未提供 NPU 吞吐结论，先评估决策成本。 |
| [#20798](https://github.com/vllm-project/vllm-ascend/pull/20798) Draft | MRv2 支持自适应验证 | 比较不同草稿长度和接受率下的每输出 token 成本。 |
| [#23279](https://github.com/vllm-project/vllm-ascend/pull/23279) | PCP AllGather 前先投影辅助隐藏状态 | 三层等宽等精度时，该部分通信量约降至 1/3。 |
| [#22341](https://github.com/vllm-project/vllm-ascend/pull/22341) | HCCL 按批分片采样 | 检查词表切分、跨 rank 采样一致性。 |
| [#21581](https://github.com/vllm-project/vllm-ascend/pull/21581) | 多层草稿 Context KV 准备融合 | A2/A3 指定 BF16 布局，局部 3.65～15.58 倍，不含 WKV GEMM。 |
| [#22805](https://github.com/vllm-project/vllm-ascend/pull/22805) | 单个 Triton 内核构造 SWA 索引 | 核对页边界与无效位置。 |
| [#21483](https://github.com/vllm-project/vllm-ascend/pull/21483) | 草稿 SWA 索引直接写持久化缓冲区 | 检查图重放时的地址和残留数据。 |
| [#20797](https://github.com/vllm-project/vllm-ascend/pull/20797) | 融合 Add 和 Argmax | 检查并列最大值、采样约束和数据类型。 |
| [#27597](https://github.com/vllm-project/vllm-ascend/pull/27597) | 避免占位词表显存分配 | 对比加载峰值与长期驻留。 |
| [#25635](https://github.com/vllm-project/vllm-ascend/pull/25635) | 加载 DSpark 时跳过未用的目标模型分片 | 启动与加载优化，单独记录加载耗时。 |
| [#24690](https://github.com/vllm-project/vllm-ascend/pull/24690) | 减少 PD 分离 Prefill 节点上的 DSpark 显存占用 | 测量可用 KV 容量与并发上限。 |
| [#21946](https://github.com/vllm-project/vllm-ascend/pull/21946) | 编译模式下避免 MTP 全容量隐藏状态拷贝 | 比较实际 token 数和物理容量差距。 |
| [#24521](https://github.com/vllm-project/vllm-ascend/pull/24521) | FULL 图重放跳过未使用的草稿 FlashMLA 元数据 | 检查各图桶和回退路径。 |

### 4.5 PCP、DCP 与 KV 缓存（13 项）

| PR | 优化方向 | 数据或核查重点 |
| --- | --- | --- |
| [#23350](https://github.com/vllm-project/vllm-ascend/pull/23350) | PCP 缓存收集与通信计算重叠 | 950DT 八卡 PCP8，131K 单请求冷 Prefill 的平均 TTFT 降幅约 0.59%。 |
| [#27687](https://github.com/vllm-project/vllm-ascend/pull/27687) | 消除重复 PCP Attention 上下文构造 | 单卡微测该步骤约减半，不能推算为端到端减半。 |
| [#27460](https://github.com/vllm-project/vllm-ascend/pull/27460) | 直接构造 PCP Attention 元数据 | 与 #27687 对照，避免重复计算收益。 |
| [#28130](https://github.com/vllm-project/vllm-ascend/pull/28130) | 限制在途 Eager PCP Prefill Attention 层数 | 比较内存峰值、排队和吞吐。 |
| [#26344](https://github.com/vllm-project/vllm-ascend/pull/26344) | 融合 PCP RoPE 的 cos/sin 读取 | 检查位置顺序与张量复用。 |
| [#24526](https://github.com/vllm-project/vllm-ascend/pull/24526) | 减少 PCP 缓存重复计算 | 验证各 rank 的缓存所有权。 |
| [#23162](https://github.com/vllm-project/vllm-ascend/pull/23162) | 跳过 PCP Prefill 的 SWA KV 重排 | 核对缓存物理布局和逻辑 token 顺序。 |
| [#25257](https://github.com/vllm-project/vllm-ascend/pull/25257) | A5 减少 DCP Gather 并稳定生产端读页 | 验证 PD 交接与读页生命周期。 |
| [#23767](https://github.com/vllm-project/vllm-ascend/pull/23767) | Ascend 950 稀疏 MLA 的 FP4 KV 缓存 | 分别测显存、精度和解包成本。 |
| [#23515](https://github.com/vllm-project/vllm-ascend/pull/23515) | A2/A3 G64 INT8 长 KV 缓存 | 长上下文检索和精度须单独验证。 |
| [#22502](https://github.com/vllm-project/vllm-ascend/pull/22502) | A3 按持有者分片 PCP KV 缓存 | 测显存节省和 TTFT 变化。 |
| [#25766](https://github.com/vllm-project/vllm-ascend/pull/25766) | 融合 SWA 补算槽位规划 | 关注前缀命中与分块边界。 |
| [#24491](https://github.com/vllm-project/vllm-ascend/pull/24491) | 有界的 Decoder SWA Prefill 补算 | 验证窗口边界、长前缀命中和输出一致性。 |

### 4.6 图执行、mHC 与框架调度（11 项）

| PR | 优化方向 | 数据或核查重点 |
| --- | --- | --- |
| [#27451](https://github.com/vllm-project/vllm-ascend/pull/27451) Draft | TP8 低时延 Decode 全链路方案 | 覆盖通信、Engram、DSpark、Attention 和 FP4 MoE，适合作为架构参考。 |
| [#23405](https://github.com/vllm-project/vllm-ascend/pull/23405) | Decoder 补算进入 ACLGraph 并裁剪 PIECEWISE 图 | 关注不可裁剪请求回退；作者报告过约 13% 回退。 |
| [#24280](https://github.com/vllm-project/vllm-ascend/pull/24280) | MRv2 减少重复补算拷贝 | 观察 TensorMove、填充和图桶。 |
| [#21896](https://github.com/vllm-project/vllm-ascend/pull/21896) | 捕获 Decode 元数据并优先准备首个 SWA 消费者 | 验证图重放事件依赖。 |
| [#21172](https://github.com/vllm-project/vllm-ascend/pull/21172) | 辅助 ACLGraph 流捕获 Decode 元数据准备 | 检查主流与辅助流的同步。 |
| [#22142](https://github.com/vllm-project/vllm-ascend/pull/22142) | A2 融合 mHC 边界并重叠系数计算 | 8 张 910B，TP8、固定 DSpark 接受率 60%，并发 6/12 时输出吞吐提升 1.64%/2.51%。 |
| [#23403](https://github.com/vllm-project/vllm-ascend/pull/23403) | A2/A3 跨层融合 mHC 和 RMSNorm | 验证残差与归一化精度。 |
| [#24163](https://github.com/vllm-project/vllm-ascend/pull/24163) | A3 融合注意力后的超连接 | 查看与其他 mHC 优化是否覆盖同一计算。 |
| [#25191](https://github.com/vllm-project/vllm-ascend/pull/25191) Draft | Prefill TP AllReduce 与 mHC 重叠 | 用时间线核实通信暴露时长。 |
| [#25496](https://github.com/vllm-project/vllm-ascend/pull/25496) | MRv2 跳过投机解码 CPU 长度同步 | 确认当前 V4.1 分支是否走共享实现。 |
| [#24188](https://github.com/vllm-project/vllm-ascend/pull/24188) | 非最终 Prefill 跳过目标模型采样 | 留意 prompt logprobs、分块和最终采样语义。 |

### 4.7 C2 投影与边界交换的关联工作（6 项）

| PR | 优化方向 | 数据或核查重点 |
| --- | --- | --- |
| [#21198](https://github.com/vllm-project/vllm-ascend/pull/21198) | 将 FP32 WKV/WGate 两次 GEMM 合并为一次 | 原方案切分后仍做连续化；检查当前 Triton 是否可直接读视图。 |
| [#24481](https://github.com/vllm-project/vllm-ascend/pull/24481) Draft | 特定 950 平台的 BF16 DeepGEMM 投影，FP32 输出 | 核对权重顺序、行数限制与已有主线实现。 |
| [#22331](https://github.com/vllm-project/vllm-ascend/pull/22331) | 直接打包 PCP 所需的 C2 边界行 | 比较独立打包内核和复用融合投影两种路径。 |
| [#24859](https://github.com/vllm-project/vllm-ascend/pull/24859) Draft | 将 PCP C2 池化与 AllGather 重叠 | 检查池化与环形缓存更新的先后依赖。 |
| [#26609](https://github.com/vllm-project/vllm-ascend/pull/26609) | 跨 Decode 步复用 PCP C2 元数据 | 验证批次、长度和槽位变化时的失效条件。 |
| [#26349](https://github.com/vllm-project/vllm-ascend/pull/26349) | 批量传输 PCP C2 元数据到设备 | 关注小块 H2D 次数与同步等待。 |

## 5. 跟踪入口

- [#24571 · Ascend 950 上的 DeepSeek V4.1 Flash 性能路线图](https://github.com/vllm-project/vllm-ascend/issues/24571)汇总主要工作与依赖关系。路线图中的状态可能晚于实际合入时间，移植前以 PR 页和目标分支为准。
- [#27894 · Prefill 端 Engram、FlashMLA 和 Decoder 补算开销](https://github.com/vllm-project/vllm-ascend/issues/27894)跟踪相关后续工作。
- [官方性能验证要求](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/contribution/testing.html#hardware-and-performance-evidence)和 [PR 模板](https://github.com/vllm-project/vllm-ascend/blob/main/.github/PULL_REQUEST_TEMPLATE.md)可用于记录复测结果。

每次复测建议记录基线和补丁 SHA、NPU 型号及卡数、CANN/vLLM 版本、量化格式、PD 拓扑、并行参数、输入输出长度、命中率、并发、单轮结果、精度与回退条件。优先在同一基线上逐项 A/B，再测组合。
