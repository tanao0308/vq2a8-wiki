# DSV4 并行调度与 MoE/FFN 实测分析

更新：2026-12-12。

本文独立保存本次新增的并行分析。带起止时间的实测数据属于 **8192-token MoE/FFN**，不是 C4 attention；第 1 节仅保留 C4 attention 的代码调度对照，第 2 节记录 MoE/FFN 的实际并行、配图和完整时间表。

## 1．并行关系：结构图、代码调度与实测的区别（2026-12-12）

### 1.1．两份样本不能拼成同一条时间线

本文复核本地 `C:\code\vllm-ascend-vq2a8` 的 `0e639b500`，原 [C4 attention 结构文档](dsv4C4attention详细结构.md) 以其注明的历史样本和版本为依据。

| 证据 | 工作量与范围 | 可以确认 | 不能据此确认 |
| --- | --- | --- | --- |
| 原 attention 文档的 132165～132230 | 40 token 的 C4 attention；只有单项耗时和部分 stream 信息 | 子流程、数据依赖、各 kernel 耗时；代码如何安排并流 | 各对 kernel 的实际重叠时长、完整 attention 跨度 |
| 本聊天新增 246770～246821、249708 和 AllReduce 行 | 输入槽位 8192 的 MoE/FFN，device 4；主 stream 61、共享专家 stream 52、启动任务 stream 27 | 所列 kernel 的起止区间及交集，HcPre→HcPost 跨度 | 不能当作同一次 40-token attention，也不能只凭 8192 判断完整 prompt/分块方式；不能确认与上述 C4 样本为同一层或同一步 |
| 当前 Python 实现 | DSA 多流和 shared-expert 多流的条件路径 | 事件依赖、共享中间结果、串行屏障、允许重叠的阶段 | 不能证明历史采集使用了此 commit，也不能代替运行时 trace |

原 attention 文档的总图 A～I 是**数据流图**：从 A 分出多条箭头不表示 B～G 全部同时执行，也不表示每个子流程有独立 stream。需区分：

- **复用**：B/C 复用 hidden 的量化数据，B/F 复用低秩 Q latent；这是减少重复计算，不是两个算子同时运行。
- **可并行调度**：把相互独立的工作排到不同 stream，并通过事件保证依赖。
- **实测重叠**：同一设备、同一时间基准上，两段区间的交集非空。区间重叠仍不证明两个 kernel 全程占满各自资源，也不等于已经测得加速收益。

### 1.2．C4 attention：哪些子流程被安排重叠

以下按 `multistream_dsv4_dsa_overlap=true`、未复用上一层 TopK、正常本地 cache 更新的路径展开。历史记录中的 stream 416/413 仅辅助理解主/辅流角色；具体编号不具有跨进程、跨采样固定含义。

| 阶段 | 主 stream 的工作 | 辅助 stream 的工作 | 对应 A～I / 历史 Task | 边界及证据 |
| --- | --- | --- | --- | --- |
| P0：hidden 量化 | hidden 动态量化，再做 wq_a | 量化方案/通信条件不兼容时，单独量化 KV 输入 | B 132168/132169；C 的可选量化 | 兼容时直接复用量化结果，没有第二次量化可供重叠；不能按注释假定一定两路量化。 |
| P1：低秩 Q 准备 | q_norm + Q latent 量化（Vector） | wkv 投影（Cube） | B 132174/132175 ∥ C 132172 | wq_a 完成后开放此阶段。主 Q 的 wq_b 还需等 wkv matmul 完成。 |
| P2：主 Q 展开 | wq_b（Cube） | KV Norm → RoPE → 写 SWA cache（Vector/搬运） | B 132182 ∥ C 132179/132180/132181 | 这里重叠的是 Q 的矩阵乘与 KV 的后处理；不是 Q/KV 两个矩阵乘同时跑。 |
| P3：主 compressor 提前启动 | 主 Q head Norm → RoPE，随后进入 indexer 准备 | 主 attention 的 Metadata → Compressor | B 132190/132191，随后 E/F；D 132187/132188 | Q/SWA 分支先 join，再启动 D。D 可与主流后续 E 的 Metadata/Compressor 等重叠；实际覆盖到哪里需起止时间。两个 Compressor 都含 Cube/Vector，可能竞争资源。 |
| P4：indexer Q 与 K 落缓存 | indexer Q 投影（Cube） | indexer K 量化及融合写 K/scale cache | F 132199 ∥ E 132198 | E 的 Compressor、K Hadamard 和缩放先完成，才有 K 可写；Q 的投影可在写入期间运行。当前实现随后有 wait_stream。 |
| P5：indexer Q Hadamard | Q RoPE、Q Hadamard 和缩放 | 非 A5 路径可能有独立 scale-cache 写入 | F 132202/132206/132209 | 原 attention 样本的 IndexerCompressEpilogV2 对应的 A5 路径已融合写 K/scale，kv_scale=None，因此**没有独立的 scale 写入可与 Q Hadamard 重叠**。 |
| P6：检索输入收尾 | indexer Q 动态量化 → 主压缩 KV 写 cache（Vector/搬运） | head 权重投影（Cube） | F 132215 → D 132216 ∥ G 132213 | 主流两项彼此串行；它们可分别覆盖辅助流的权重矩阵乘的一部分，不能把三者画成全部同时执行。 |
| P7：检索与主 attention | head 权重缩放/转 FP32 → TopK → 长度整除/取余 → 核心 attention | 此调度段没有再开放一条独立计算分支 | G 132218～132220 → H 132221～132223 | TopK 前等待 indexer cache、Q、权重；核心 attention 前还必须有主压缩 KV cache。 |
| P8：输出 | Copy → 逆 RoPE → wo_a → wo_b → HC 写回 | 未由上述 DSA 多流路径提供独立分支 | I 132224～132230；HcPost 无历史 Task 行 | 输出依赖 attention 结果；wo_b 依赖 wo_a，不能把两段输出投影并行化。 |

#### 图 1：C4 attention 双流阶段图（代码示意，非等比例实测）

图中 `par` 表示代码允许两侧工作重叠；各阶段仍受资源调度影响。P3 辅流 Compressor 可以跨越主流阶段边界，图中会在结果消费前显式 join；它不是一个与 E/F 永久独立的第三 stream。

```mermaid
sequenceDiagram
    participant M as 主stream：Q与Indexer
    participant A as 辅stream：KV与Compressor
    Note over M,A: P0：量化结果兼容时复用；否则辅流单独量化KV输入
    M->>M: hidden量化 → wq_a
    M-->>A: wq_a完成，开放wkv
    par P1：Vector与Cube
        M->>M: q_norm → latent量化
    and
        A->>A: wkv投影
    end
    A-->>M: wkv matmul完成
    par P2：Cube与Vector
        M->>M: wq_b投影
    and
        A->>A: KV Norm → RoPE → SWA cache写入
    end
    Note over M,A: join Q/SWA，然后辅流提前启动主Compressor
    M-->>A: e_tail_start
    par P3与P4主流：独立状态与输入，资源可能竞争
        M->>M: Q head Norm → RoPE
        M->>M: indexer Metadata → Compressor → K Hadamard/缩放
        M-->>A: 排队indexer K写入，不能越过辅流前序Compressor
        M->>M: indexer Q投影
    and
        A->>A: 主Metadata → 主Compressor
        A->>A: indexer K量化及cache写入
    end
    A-->>M: 等待K写入完成
    M->>M: indexer Q RoPE → Hadamard → 缩放
    Note over M,A: A5：scale已融合写入，无独立scale-cache分支
    A-->>M: 主Compressor完成事件，消费主压缩KV
    par P6：Vector/搬运与Cube
        M->>M: indexer Q动态量化
        M->>M: 主压缩KV写cache
    and
        A->>A: head权重投影
    end
    A-->>M: 权重投影完成
    M->>M: 权重缩放/FP32 → TopK
    M->>M: 长度拆分 → 稀疏attention
    M->>M: Copy → 逆RoPE → wo_a → wo_b → HcPost
```

同一辅助 stream 承载 SWA KV、主 Compressor、indexer K 写入、head 权重投影等不同阶段，因此这些辅助任务彼此也有顺序。indexer K 写入排到辅助流时，不能越过该流此前已经提交的主 Compressor。

源码依据：[主 Q/KV 三阶段](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2666)、[主 Compressor 提前启动](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2785)、[等待主压缩结果及检索计划](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2831)、[Indexer 调用顺序](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:437)、[Q 与 K-cache 并流及等待](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:548)、[A5 融合 scale 写入](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:596)、[权重与 Q 量化/主 KV 写入并流](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:623)。

### 1.3．哪些不是并行，哪些只能说“允许并行”

1. B 的 wq_a → q_norm → wq_b → head Norm/RoPE 是数据依赖链；F 的 Q 投影 → RoPE → Hadamard → 量化也是依赖链。
2. 同一主 stream 的 B、E、F 准备并非三条同时计算的独立分支；E/F 很多 kernel 在主流上交替串行。D 使用辅助流才提供另一条执行队列。
3. wkv matmul 与主 wq_b matmul 通过事件顺序执行，避免 Cube 竞争；结构图里它们分叉不等于这两个 matmul 同时执行。
4. 两个 Compressor 逻辑独立，可提交到主/辅流；但都包含矩阵乘和向量计算，区间有交集也不能据此假定耗时不变或净收益为两者较小值。
5. TopK 必须消费 indexer Q/K 和 head 权重；主 attention 必须消费主 Q、SWA KV、主压缩 KV 与 TopK，不能将 TopK 与它所服务的同一次主 attention 完整并行。
6. 当前材料没有 40-token attention 的起止时间，不能给 132xxx 算子填入实测重叠区间；以下带数值的图只用于新增的 FFN 样本。

## 2．8192-token MoE/FFN：实际发生的并行

### 2.1．数据口径与总图

数据来自本聊天粘贴的 device 4 记录；以 Task 246770 HcPre 的开始 `1797117821129452.690 μs` 为零点。末尾重复粘贴的 246805 只保留一次；共 35 条。原始 CSV 表头、rank 对应关系、完整 event/关联记录和启动配置未提供。

- HcPre 开始 → HcPost 结束：**7721.490 μs**。
- 加上 HcPost 后的 TensorMove：**8150.031 μs**，此 Copy 不计入前一个 HcPre→HcPost 口径。
- 主计算 stream 61，共享专家 stream 52；stream 27 的 HCCL launch 是 AI_CPU 任务，不是另一个 FFN 计算分支。
- AllReduce 行没有可用 Task/stream，不把它强行归到 61 或 27；它有独立的 COMMUNICATION 时间区间。
- Routed GMM 权重显示 FP4、激活 FP8；不能把本段直接当作 VQ2 自定义融合专家核的性能记录。

![8192-token FFN 实测双流时间线](../asset/dsv4_parallel_ffn_timeline.png)

[查看可缩放 SVG](../asset/dsv4_parallel_ffn_timeline.svg) · [时间表与重叠区间数据](../asset/dsv4_parallel_ffn_timeline.json)

图 2 上半部为完整窗口；下半部放大了两组并行阶段。横轴均为相对 HcPre 开始的 μs，按真实时间比例绘制。无色空档仅表示本次提供的记录里没有该 lane 的 kernel，不能解释为整卡空闲；图中细框架 kernel 可能不足一个像素，完整信息见 2.5。

### 2.2．实测是三阶段交错，不是整个 Shared MLP 无条件提前跑完

```mermaid
flowchart TB
    H["HcPre → RMSNorm"] --> R["Router matmul"]
    H --> SQ["Shared输入量化 · stream52"]
    R --> RT["TopK → 映射/掩码 → InitRouting"]
    R -. "router_output_ready：开放共享Gate/Up" .-> SG["Shared Gate/Up"]
    SQ --> SG
    RT --> RM["路由缓冲区掩码"]
    RM --> G1["Routed GMM1 → SwiGLU量化"]
    G1 --> E2["GMM2阶段开始"]
    E2 --> G2["Routed GMM2 · stream61"]
    SG --> SA["Shared SwiGLU量化 · stream52"]
    E2 -. "shared_activation_overlap_start" .-> SA
    G2 --> RC["路由权重Cast → Combine阶段开始"]
    RC --> RF["MoeFinalizeRouting"]
    RC -. "routed_combine_start：开放共享Down" .-> SD["Shared Down"]
    SA --> SD
    RF --> ADD["等待两分支 → Add"]
    SD --> ADD
    ADD --> AR["AllReduce → HcPost"]
```

图 3 中实线为数据/顺序依赖，虚线为当前代码中的阶段事件；不是从历史 CSV 提取出的 Event ID。当前 staged 实现将 shared 激活放到 routed GMM2 阶段，将 shared Down 放到 combine 阶段；本次起止时间与这种安排吻合，但不能证明采集二进制就是当前 commit。

实际发生的阶段：

| 阶段 | stream 61 的工作 | stream 52 的工作 | 实测现象 |
| --- | --- | --- | --- |
| F1：Router/路由准备 | Router → TopK → 映射/掩码 → InitRouting | hidden MX量化 → Shared Gate/Up | Shared 量化与 Router/TopK 重叠；Shared Gate/Up 与 TopK 和路由准备重叠。 |
| F2：Routed 前半段 | 路由缓冲区 Mul → GMM1 → Routed SwiGLU | 所列 Shared kernel 存在空档 | Shared Gate/Up 已结束，但 Shared SwiGLU 尚未开始；不是两个完整 MLP 从头并跑。 |
| F3：Routed Down | GMM2 → 路由权重 Cast → Finalize 开头 | Shared SwiGLU量化 | 主体是 Routed Cube 与 Shared Vector 的重叠；Shared SwiGLU 尾部还与主流 Cast/Finalize 区间相交。 |
| F4：路由归并 | MoeFinalizeRouting | Shared Down matmul | Shared Down 的 221.349 μs 全部处在 Finalize 区间内。 |
| F5：汇合与通信 | Add → AllReduce → HcPost | Shared 分支已完成 | AllReduce 没有被本段已列 Shared 计算覆盖。 |

源码依据：[Router 前提前提交共享量化](C:/code/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/shared_experts.py:1033)、[Router 后 Shared Gate/Up](C:/code/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/shared_experts.py:1101)、[Shared 激活与 Down 的阶段等待](C:/code/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/shared_experts.py:1321)、[里程碑语义](C:/code/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/dataclass/shared_experts.py:26)、[staged GMM2/Combine 事件](C:/code/vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py:164)。

### 2.3．逐对实测交集

计算：`overlap=max(0,min(endA,endB)-max(startA,startB))`。以下只列 stream 52 与 stream 61 的正交集；时间单位 μs。

| Shared Task / stream52 | 主流 Task / stream61 | 实测重叠区间 | 重叠时长 |
| --- | --- | --- | ---: |
| 246777 | 246778 | 1049.915～1113.383 | 63.468 |
| 246777 | 246782 | 1113.454～1150.561 | 37.107 |
| 246781 | 246782 | 1150.631～1229.378 | 78.747 |
| 246781 | 246784 | 1229.449～1235.085 | 5.636 |
| 246781 | 246785 | 1235.107～1240.533 | 5.426 |
| 246781 | 246786 | 1240.555～1243.112 | 2.557 |
| 246781 | 246787 | 1243.134～1246.041 | 2.907 |
| 246781 | 246788 | 1246.063～1349.561 | 103.498 |
| 246803 | 246798 | 3421.343～4127.329 | 705.986 |
| 246803 | 246800 | 4127.400～4173.411 | 46.011 |
| 246803 | 246801 | 4173.433～4173.983 | 0.550 |
| 246805 | 246801 | 4174.053～4395.402 | 221.349 |

解释与边界：

- 246777 与 Router 重叠 **63.468 μs**，随后与 TopK 重叠 **37.107 μs**。
- 246781 与 TopK 重叠 **78.747 μs**，与 Index/NotEqual/Cast/Mul 共重叠 **16.526 μs**，与 InitRouting 重叠 **103.498 μs**。
- 246803 与 Routed GMM2 重叠 **705.986 μs**；另与主流 Cast 重叠 **46.011 μs**、Finalize 开头重叠 **0.550 μs**。不是整段 752.640 μs 都在和 GMM2 重叠。
- 246805 与 Finalize 重叠 **221.349 μs**。Shared Down 结束于 4395.402，Finalize 结束于 4415.594，前者提前 **20.192 μs**；本次没有可见的 Shared Down 完成尾部拖住 Add。
- 所列 Shared kernel 的 duration 和为 **1273.565 μs**；它们与所列主流 kernel 的区间交集和为 **1273.242 μs**。本样本两条 lane 内各自没有计算 kernel 交叠，因此这里没有重复计同一 lane 的区间。这个数字是重叠量，**不是已测得的串行→并行节省时间**；没有相同条件的关闭 overlap 对照。
- stream27 的 HCCL launch 为 4198.807～4273.006，与 Shared Down 和 Finalize 都相交，三者交集 **74.199 μs**。不把它再加到上述计算重叠量里，也不把 launch 的 duration 当作实际 AllReduce 耗时。

### 2.4．实测中的串行段、空档与性能判断

1. **Shared Gate/Up→SwiGLU 空档为 2071.782 μs**：1349.561～3421.343。当前 staged 代码会等待 `shared_activation_overlap_start`，时间形态与“到 Routed GMM2 阶段才开放共享激活”一致。缺少历史 event trace，无法把该空档全部归因于某个 wait；期间主流持续执行，不能算整卡空闲。
2. **Shared SwiGLU 自身耗时 752.640 μs**，Routed SwiGLU 为 156.882 μs。二者 token 数、宽度、group 参数和同时运行的负载不同，不能按大小直接判断是哪一个内核有 bug；也不能仅凭区间重叠证明资源竞争造成了 Shared SwiGLU 变慢。
3. **AllReduce 区间为 2696.805 μs**（4580.011～7276.816），占 HcPre→HcPost 的 **34.93%**。它出现在 Add 后，所列 Shared 计算已结束；这段区间可能包含传输、跨 rank 到达偏差及协议等待，不能全部认作纯链路传输或带宽不足。
4. HcPre 与 HcPost 的 duration 合计 **1423.333 μs**，但它们分别位于 FFN 两端；本样本未显示同一窗口的 Shared 工作覆盖这两项。
5. 8192 槽位的 FFN 行为不能代表 40-token decode 的 DSA 行为。DSA overlap 改 attention 内部调度；shared-expert overlap 改 FFN 内部调度；两者开关独立，当前材料不能证明“双开时这两个模块同时争抢资源”。
6. “开启 DSA 稍慢”尚需同配置、同负载的开关对照：分别比较 attention HcPre→HcPost、FFN HcPre→HcPost、AllReduce 各 rank 到达及结束、稳定 decode TPOT/吞吐。不要将每个 kernel duration 简单相加当作层延迟，也不要将新增 stream 的工作量视作额外串行延迟。

### 2.5．完整实测时间表

开始、结束均相对本次 FFN HcPre；单位 μs。该表只还原粘贴的记录，不补造可能未采集/未粘贴的 event、wait、通信细节。Range、掩码等功能标签按形状及上下文归纳，没有历史调用栈时不作为唯一源码定位。

| Task | Stream | 算子／环节 | 相对开始 | Duration | 相对结束 |
| --- | --- | --- | ---: | ---: | ---: |
| 246770 | 61 | HcPre | 0.000 | 979.470 | 979.470 |
| 246771 | 61 | RmsNorm | 979.492 | 67.727 | 1047.219 |
| 246772 | 61 | sk_scope_kernel_begin | 1047.241 | 0.659 | 1047.900 |
| 246773 | 61 | sk_placeholder | 1047.922 | 0.587 | 1048.509 |
| 246774 | 61 | sk_placeholder | 1048.531 | 0.530 | 1049.061 |
| 246778 | 61 | MatMulV3（Router） | 1049.132 | 64.251 | 1113.383 |
| 246777 | 52 | DynamicMxQuant（Shared） | 1049.915 | 100.646 | 1150.561 |
| 246782 | 61 | MoeGatingTopKHash | 1113.454 | 115.924 | 1229.378 |
| 246781 | 52 | QuantBatchMatmulV3（Shared Gate/Up） | 1150.631 | 198.930 | 1349.561 |
| 246784 | 61 | Index | 1229.449 | 5.636 | 1235.085 |
| 246785 | 61 | NotEqual | 1235.107 | 5.426 | 1240.533 |
| 246786 | 61 | Cast | 1240.555 | 2.557 | 1243.112 |
| 246787 | 61 | Mul | 1243.134 | 2.907 | 1246.041 |
| 246788 | 61 | MoeInitRoutingV3 | 1246.063 | 257.309 | 1503.372 |
| 246789 | 61 | Range | 1503.394 | 4.730 | 1508.124 |
| 246790 | 61 | ReduceSum | 1508.146 | 3.567 | 1511.713 |
| 246791 | 61 | GreaterEqual | 1511.735 | 4.132 | 1515.867 |
| 246792 | 61 | LogicalNot | 1515.889 | 2.505 | 1518.394 |
| 246793 | 61 | Cast | 1518.416 | 1.923 | 1520.339 |
| 246794 | 61 | Mul（路由缓冲区掩码） | 1520.361 | 386.497 | 1906.858 |
| 246795 | 61 | GroupedMatmul（Routed Gate/Up） | 1906.880 | 1356.794 | 3263.674 |
| 246796 | 61 | SwigluGroupQuant（Routed） | 3263.696 | 156.882 | 3420.578 |
| 246798 | 61 | GroupedMatmul（Routed Down） | 3420.649 | 706.680 | 4127.329 |
| 246803 | 52 | SwigluGroupQuant（Shared） | 3421.343 | 752.640 | 4173.983 |
| 246800 | 61 | Cast（路由权重） | 4127.400 | 46.011 | 4173.411 |
| 246801 | 61 | MoeFinalizeRoutingV2 | 4173.433 | 242.161 | 4415.594 |
| 246805 | 52 | QuantBatchMatmulV3（Shared Down） | 4174.053 | 221.349 | 4395.402 |
| 249708 | 27 | HcclLaunchAicpuKernel | 4198.807 | 74.199 | 4273.006 |
| 246808 | 61 | sk_placeholder | 4415.664 | 0.647 | 4416.311 |
| 246809 | 61 | sk_placeholder | 4416.333 | 0.549 | 4416.882 |
| 246810 | 61 | sk_scope_kernel_end | 4416.904 | 0.763 | 4417.667 |
| 246811 | 61 | Add（合并 Shared/Routed） | 4417.689 | 161.610 | 4579.299 |
| — | — | hcom_allReduce_AicpuKernel | 4580.011 | 2696.805 | 7276.816 |
| 246820 | 61 | HcPost | 7277.627 | 443.863 | 7721.490 |
| 246821 | 61 | TensorMove（Post 后） | 7721.512 | 428.519 | 8150.031 |
