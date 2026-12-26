# VQ2A8 动态 EPLB 逐层错峰异步更新设计

目标：DeepSeek-V4.1-Flash W2A8 / Ascend 950DT。通过逐层统计、错峰重排和后台整层 Bank 替换降低推理尾延迟，同时保留紧凑混精权重和现有融合 FFN 算子。本方案待实机验证。

## 1. 设计流程

```mermaid
flowchart LR
    A["逐层负载统计"] --> B["本层到期"]
    B --> C["冻结最新窗口"]
    C --> D["STAIR 单层求解"]
    D --> E["后台迁移"]
    E --> F["后台重建 Bank"]
    F --> G["EP 一致 Ready"]
    G --> H["前台提交 Bank 与路由"]
```

全模型共享一组单层迁移工作区，每个 EP group 默认仅允许一个在途层。每次更新对该层全部物理专家槽位重新求解，后台为所有本地专家构建完整新 Bank，待全部 Rank 就绪后，在共同推理步边界整层原子替换 Bank 与路由。跨卡通信仅搬运发生跨卡变化的专家，未迁移专家直接从旧 Bank 读取。

## 2. 逐层错峰与独立统计

设 MoE 层数为 L，每层目标更新周期为 T 步，初始错峰间隔为 T/L。

| 模型执行步（L=10，T=1000） | 更新层 |
| ---: | --- |
| 100 | Layer 0 |
| 200 | Layer 1 |
| 300 | Layer 2 |
| ... | ... |
| 1000 | Layer 9 |
| 1100 | Layer 0 下一轮 |

40 层 DSV4.1、T=1000 时初始间隔为 25 步。

每层持续采集有效 Token 的逻辑专家负载，独立维护滑动统计窗口。当本层到期且工作区空闲时，才冻结最近 W 步的统计并执行 Policy，确保求解使用该层最新负载。

- 使用采样时生效的 placement 将物理专家计数归并为逻辑专家负载。
- 复用 AllGather/MC2 有效 Token 统计机制，过滤无效及 padding Token。
- EP 组使用一致的执行步序号和到期层，空闲 Rank 同样参与必要控制通信。
- 工作区忙时推迟任务，同层积压任务合并，实际开始时重新冻结统计。
- 无有效新负载或重排无收益时跳过。PD 分离场景分别统计 P/D 节点负载。

## 3. 单层混精 EPLB Policy

采用 **STAIR 副本搜索 + 容量约束 LPT（Longest Processing Time first）专家分配**，每次输出该层完整的 Rank×物理槽位布局。VQ2A8 三种精度组合 W2/W2、W2/W4、W4/W4 的实际字节数不同，复制和迁移均保留 Checkpoint 精度。

### 3.1 输入和目标

以 384 个逻辑专家、16 个冗余专家、EP8 为例，输入为最近 W 步的专家负载、每个专家的原生存储字节 b[e]、实测估计计算成本 c[e]、当前布局和可用显存预算，输出为 8×50 的完整专家 ID 矩阵及每个槽位的源 Rank/槽位。

```text
有效专家负载[e,t] = Token 数[e,t] × c[e]
Rank 预测负载[t] = Σ 本卡专家的分配负载[e,t]
Rank 新 Bank 字节数 = Σ 本卡物理专家的 b[e]
```

c[e] 初期可统一为 1（按 Token 数平衡），后续按精度组合和实际 Batch Size 标定。W4 不应仅因为字节更多就被假定计算更慢。

### 3.2 副本分配和完整布局求解

1. **确定全部 400 个物理专家实例**。每个逻辑专家至少保留 1 个实例，再使用 16 个额外槽位分配热点副本。复用 STAIR 的风险统计及 incremental_replica_candidates()，按负载风险/已有副本数提出多个副本数量候选，限制同一专家副本数不超过 EP8。
2. **逐个分配物理专家**。对每个候选，按副本的预计负载由高到低进行 LPT 分配。选择预测负载增加最小且满足槽位、存储容量、同卡无重复专家及迁移限制的 Rank；在分配阶段检查混精字节预算。
3. **局部回溯和联合调整**。遇到热门 W4 专家无法落位时，回溯先前 Rank 选择，尝试交换低负载 W2/W4 专家或调整副本数，仍需覆盖所有逻辑专家。允许 W2/W4 比例变化，固定的是每卡 50 个物理槽。
4. **对多个完整布局评分**。用窗口样本预测每卡实际副本路由负载，比较平均及 p95 峰均比、预计通信字节、单层 Bank 重建成本及峰值显存。候选需满足收益门限并避免负载回归；优先选择净收益最大的可行方案。没有可行方案则保持当前布局。

```text
eligible(rank, expert):
    rank.slots < 50
    expert 不在本卡其他槽位
    rank.bytes + b[expert] <= rank.BankCapacity
    迁移和拓扑限制满足
```

目标 Bank 容量同时受旧 Bank、新 Bank 并存及迁移工作区的显存预算约束。比如一张卡原来 40 个 W2/W2、10 个 W4/W4，通过求解可改为 38 个 W2/W2、12 个 W4/W4，只要峰值显存满足预算。

### 3.3 输出和执行

Policy 直接返回该层全部物理槽位的新逻辑专家 ID，并根据当前布局确定每个实例的来源，优先同卡已有副本、其次同节点、再选择跨节点来源。根据新旧布局生成差量通信清单；后台始终按照新 ID 顺序为全部本地专家构建完整紧凑 Bank。

业务实现复用 [STAIR plan_layer()、incremental_replica_candidates()、lpt_placement()](../../vllm-ascend-vq2a8/vllm_ascend/distributed/eplb/policy/stair.py)。调整 lpt_placement() 的 Rank 可行性判定和回溯状态，以及候选布局的混精字节/计算成本评分；通过单层入口调度。现有 STAIR 的源 Rank、源槽位输出可以直接复用。

### 3.4 现有 STAIR 复用与最小改造

当前 STAIR 已具备完整的单层副本搜索、协方差感知 LPT、有限回溯和源槽位匹配能力，因此直接扩展现有求解器。

| 现有函数 | 复用/改造 |
| --- | --- |
| weighted_moments() / expert_risk() | 复用滑动窗口均值、方差、协方差及风险计算。可在输入样本上应用精度计算成本 |
| incremental_replica_candidates() | 复用副本数候选搜索，保持冗余专家总量约束 |
| lpt_placement() | 保留排序、风险评分和回溯，增加 rank_weight_bytes 状态及实际字节上限 |
| _has_feasible_migration_sources() / _migration_sources() | 复用原有源副本可行性、跨节点/同节点迁移限制 |
| _align_target_slots() / _source_slots() | 复用目标槽位与源槽位匹配，减少移动 |
| plan_layer() | 保留均值和 p95 峰均比筛选，增加混精字节、迁移及整层重建成本比较 |

容量约束 LPT 的最小改动为：初始化每卡已分配字节数；在现有 Rank 候选过滤中加入容量检查；暂时放置时增加字节数，撤销放置时扣回相同字节数。这样现有的有限回溯同时处理槽位数和容量约束，容量较紧时可尝试不同副本候选。旧布局始终作为可回退的候选，避免不可行计划生效。

单层调用直接沿用 plan_layer() 的负载样本及当前 Rank×槽位布局输入，增加 expert_bytes、rank_bank_capacity；复用 PlacementPlan 的 rank_expert_ids、source_rank_ids、source_slot_ids 三个矩阵。异步 worker 使用同一结构传输和提交完整新 Bank。无需新增独立负载均衡求解器。

## 4. 后台整层重建与原子替换

```mermaid
sequenceDiagram
    participant F as 前台
    participant M as 迁移流
    participant P as Bank 重建流
    F->>M: 单层新旧布局
    par 前台推理
        F->>F: Bank A + 旧路由
    and 后台准备
        M->>M: 仅传输变化专家
        M->>P: Transfer Done Event
        P->>P: 重建完整 Bank B + 新路由
        P-->>F: Ready Event
    end
    F->>F: EP 一致确认并提交新版本
    F-->>M: 回收旧 Bank / 复用工作区
```

后台执行步骤：

1. 比较新旧 placement，确定整层新物理槽位映射，从当前紧凑 Bank 提取需要跨卡迁移的专家原生字节。
2. 利用 HIXL/Gloo 通过共享单层工作区传输变化的专家。本地保留专家直接读取当前 Bank。
3. 在后台 NPU 流，重新计算全部本地专家的 Weight/Scale/Codebook 目的偏移和大小，按新物理槽位顺序构建完整 Bank B，并生成精度 Bitmap 与新路由表。未迁移专家同样写入新 Bank B。采用原生字节搬运，无需反量化。
4. 记录 Ready Event，覆盖所有通信、打包和路由准备依赖。
5. 全部 EP Rank 就绪后，在安全推理步边界一次性替换整层 Bank、精度 Bitmap 与路由；旧 Bank 等待计算及后台读取完成后回收。

常驻显存保持各层紧凑 Bank。增量峰值来自一个完整待提交 Bank、一组共享迁移工作区和必要元数据。由于单层全部专家被重新拼接，重建工作量与该层完整权重大小相关；即使只更换一个不同精度专家，也执行完整 Bank 替换。通信接口需要适配单层源/接收视图及地址注册生命周期。

前台不得在后台数据尚未就绪时强制等待大规模迁移。每层使用 placement_version 保证 Bank、Bitmap、专家路由一致；任务失败时保留当前有效版本，统一处理 EP 组的通信状态。

优先支持 Eager Prefill；ACLGraph Decode 需额外验证固定地址、捕获引用和图回放参数更新。

## 5. 性能控制及实现

后台传输和重建仍会竞争 HBM、通信及计算资源，根据前台延迟动态调整错峰间隔、收益阈值和后台执行力度。每次只重建有实际布局变化的层，通过设备侧批量拷贝降低拼接开销。

| 模块 | 改造 |
| --- | --- |
| [eplb_state.py](../../vllm-ascend-vq2a8/vllm_ascend/distributed/eplb/eplb_state.py) | 逐层 deadline、窗口冻结、EP 就绪协调 |
| [patch_eplb.py](../../vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_eplb.py) | 逐层异步任务、迁移、后台准备及安全提交 |
| [stair.py](../../vllm-ascend-vq2a8/vllm_ascend/distributed/eplb/policy/stair.py) | 单层 Policy 入口及容量、收益约束 |
| [w2a8.py](../../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/w2a8.py) | Bank 准备与提交分离、版本与生命周期 |
| [w2a8_layout.py](../../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/w2a8_layout.py) | 原生专家提取、后台紧凑 Bank 拼接 |

验收重点：

- **推理性能**：吞吐、TTFT p99、对应执行模式的 TPOT p99。
- **负载均衡**：逐层专家负载峰均比、迁移次数。
- **异步收益**：后台迁移与重建耗时、前台提交耗时、HBM 竞争。
- **显存**：临时峰值、共享工作区复用率、KV Cache 容量。
- **正确性**：迁移前后精度、路由映射一致性、异常恢复与长期运行。

错峰降低瞬时开销，异步隐藏后台准备耗时，独立统计提高布局决策时效性。实际性能上限由单层迁移重建耗时、后台可用带宽和服务负载共同决定。
