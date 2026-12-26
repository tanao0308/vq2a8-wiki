# DeepSeek V4.1-Flash 的 DSpark 模型结构与计算流程

[返回 VQ2A8 知识库](../VQ2A8知识库.md) · [主模型结构](../model/DeepSeek-V4.1-Flash模型.md) · [Engram 与 MTP 协同原理](./DeepSeek-V4.1的Engram与MTP协同原理.md)

**DSpark 把一次草拟拆成两段。三层 Transformer 一次算出五个位置的基础分数，Markov Head 根据上一个实际采到的 token，逐位修正分数并采样。** 主模型随后验证候选，只保留连续通过的前缀。这就是 DSpark 的半自回归生成方式。

本文以 [DeepSeek-V4.1-Flash-1017 的配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json)和[官方参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py)为准，层号从 0 开始。示例采用 5 个草稿位置、单条文本请求和贪心验证。第 6 节单独说明 vLLM-Ascend 的执行方式。

## 1．三层网络为什么能预测五个 token？

沿用前篇的例子。主模型已读入 `A B C D`，在 D 位置预测出 E。**D 是已有主模型隐藏状态的最后一个位置，E 是已确定、尚待主模型读入的起始 token（anchor）。** DSpark 同时用到这两类信息。

```mermaid
flowchart TD
    T["主模型已读入 A B C D"] --> H["取 L37、L38、L39 的层输入"]
    T --> E["D 位置的输出预测出 E"]
    H --> P["各层对 4 条残差流取均值<br/>拼接后投影 15360 → 5120，再做 RMSNorm"]
    P --> K["每层分别投影出自己的历史 KV"]
    E --> Q["E 加 4 个噪声占位符<br/>共享词嵌入，展开为 4 条残差流"]
    Q --> B0["mtp.0 · 同时处理 5 个位置"]
    B0 --> B1["mtp.1 · 同时处理 5 个位置"]
    B1 --> B2["mtp.2 · 同时处理 5 个位置"]
    K --> B0
    K --> B1
    K --> B2
    B2 --> X["合并残差流，得到 5 个隐藏向量"]
    X --> L["RMSNorm 与共享 LM Head<br/>并行生成 5 组基础分数"]
    L --> M["Markov Head 逐位修正并采样"]
    E -->|"首步条件"| M
    M --> D["候选 F G H I J"]
    X --> C["Confidence Head 估计各位置置信度"]
    M -->|"前一个 token 的 Markov 向量"| C
    C -.->|"可选，确定送验长度"| V["主模型因果验证"]
    D --> V
    E -->|"验证起点"| V
    classDef target fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef draft fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef verify fill:#dcfce7,stroke:#16a34a,color:#14532d
    class T,H,E,P target
    class B0,B1,B2,M draft
    class C,V verify
```

| 配置 | 主模型 | DSpark |
| --- | --- | --- |
| 网络深度 | 40 层，L0～L39 | 3 层，权重前缀 `mtp.0`、`mtp.1`、`mtp.2` |
| 隐藏维度与 mHC 残差流 | 5120 维，4 条流 | 5120 维，4 条流 |
| 注意力 | 64 个查询头、1 个 KV 头，头维度 512 | 头配置相同，历史窗口 128，块内双向可见 |
| MoE | 384 个路由专家选 6 个，另有 1 个共享专家 | 128 个路由专家选 3 个，另有 1 个共享专家 |
| 专家中间维度 | 2304 | 2304 |
| 输出 | 词表大小 129280 | 复用主模型词嵌入和 LM Head，另有秩 256 的 Markov Head 和置信度头 |

`num_nextn_predict_layers=3` 决定网络深度，`dspark_block_size=5` 决定草稿块宽度。五个位置依次通过同样的三层。相较于每次调用一次草稿网络、连续调用五次的串行方案，DSpark 省掉了位置之间重复启动 Transformer 的依赖，仍需计算五个位置的 Attention 和 MoE。

## 2．主模型向草稿网络传什么？

令 `B` 为请求数，`S` 为本次需要投影的有效上下文位置数。下文给出未做并行切分的逻辑形状，实际框架可将同批请求的有效位置展平。

### 2.1 上下文特征决定历史 KV

在主模型进入 L37、L38、L39 **之前**，分别取出隐藏状态。每个位置有 4 条 mHC 残差流，先对这 4 条流取算术平均，再沿特征维拼接三个层的结果。三份特征共同送给所有草稿层。

```text
L37 输入 [B,S,4,5120] ── 均值 ── [B,S,5120] ──┐
L38 输入 [B,S,4,5120] ── 均值 ── [B,S,5120] ──┼─ 拼接 → [B,S,15360]
L39 输入 [B,S,4,5120] ── 均值 ── [B,S,5120] ──┘              │
                                                 main_proj + RMSNorm
                                                             ↓
                                                  main_x [B,S,5120]
```

每个草稿层用自己的 `Wkv` 对 `main_x` 做投影，再做 KV 归一化和旋转位置编码（RoPE），写入该层的滑动窗口。**复用的是主模型特征，草稿层各自维护 KV。** 主模型已把长上下文信息编码进隐藏状态，草稿层直接可见的历史 KV 最多只有最近 128 个位置。

在官方参考实现中，`forward_spec(start_pos=0)` 仅初始化三层历史 KV，返回 `None`。后续草拟时才执行查询块的完整前向。服务框架可以把上下文 KV 写入和查询块计算安排在同一轮调度中。

### 2.2 起始 token 决定查询块

E 已经确定，后续四个输入填入相同的噪声 token `128799`，各位置使用不同的位置编码。每个位置预测它的下一个 token，所以一个起始 token 加四个占位符能得到五组预测。

| 查询位置 | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| Transformer 输入 | E | 噪声 | 噪声 | 噪声 | 噪声 |
| 该位置负责预测 | F | G | H | I | J |
| Markov Head 使用的前一个 token | E | F | G | H | I |

查询块经词嵌入得到 `[B,5,5120]`，展开为 `[B,5,4,5120]`。这时 F 到 J 都还没有生成。表中最后一行的 F 到 I 要等到第 4 节的逐位采样才能获得。

## 3．一个 DSpark Block 怎么算？

每个 Block 顺序执行 Attention 和 MoE。每个子层先用 mHC 的混合系数将 4 条残差流合成一个 5120 维输入，归一化后执行子层，再把输出混回 4 条残差流。**这里的加权合并与第 2 节提取主模型特征时的算术平均是两种操作。**

```text
[B,5,4,5120]
  → mHC 合并 → RMSNorm → DSpark Attention → mHC 残差混合
  → mHC 合并 → RMSNorm → MoE FFN          → mHC 残差混合
[B,5,4,5120]
```

### 3.1 五个查询能看到哪些位置？

当前层从查询块生成 Q 和块内 KV，将块内 KV 与历史窗口拼起来。每个查询都能访问相同的历史窗口和全部 5 个块内位置。以下以历史只有 A 到 D 为例。

```text
                  已读历史          当前草稿块
                  A B C D       E  M1 M2 M3 M4
预测 F 的查询      ✓ ✓ ✓ ✓       ✓  ✓  ✓  ✓  ✓
预测 G 的查询      ✓ ✓ ✓ ✓       ✓  ✓  ✓  ✓  ✓
预测 H 的查询      ✓ ✓ ✓ ✓       ✓  ✓  ✓  ✓  ✓
预测 I 的查询      ✓ ✓ ✓ ✓       ✓  ✓  ✓  ✓  ✓
预测 J 的查询      ✓ ✓ ✓ ✓       ✓  ✓  ✓  ✓  ✓
```

M1～M4 都是噪声占位符。块内双向注意力允许各位置交换信息，但看不到未来真实 token。主模型验证时仍使用因果注意力。

| 张量 | 满窗口时的逻辑形状 | 来源 |
| --- | --- | --- |
| Q | `[B,5,64,512]` | 当前块的 5 个位置生成 64 个查询头 |
| 历史 KV | `[B,128,512]` | 本层对主模型特征的投影 |
| 块内 KV | `[B,5,512]` | 本层对查询块的投影 |
| 可见 KV | `[B,133,512]` | 单个 KV 头供各查询头使用，历史不足 128 时有效长度更短 |
| 输出投影后 | `[B,5,5120]` | 注意力输出经分组投影回隐藏维度 |

### 3.2 MoE 处理多少个位置？

把 `[B,5,5120]` 展平为 `[5B,5120]`。路由器为每个位置选出 3 个专家，分发后各专家执行 Gate/Up、SwiGLU 和 Down 投影。按路由权重合并后，加上共享专家输出，再恢复块维度。

例如 32 个请求同时草拟，每层处理 160 个查询位置，产生 **480 个路由专家分配**，另有 160 个共享专家输入。这是整批的逻辑工作量，各 EP rank 收到的分配数还取决于路由分布。

## 4．五组并行分数如何变成一串相关的 token？

### 4.1 Markov Head 保留相邻 token 的依赖

第三层结束后，mHC 将 4 条流合并成 `h [B,5,5120]`。经过 RMSNorm 和共享 LM Head，一次得到 `base [B,5,129280]`。此时预测 G 的基础分数已经算完，但尚不知道 F 实际采到了什么。

Markov Head 用上一个 token 的 ID 查出 256 维向量，再将它投影到词表，作为当前位置的分数偏置。下列伪代码按官方全词表路径书写，省略批内重排和并行切分。

```python
base = lm_head(rms_norm(h))                   # [B, 5, 129280]
prev = anchor_ids                             # [B]，本例为 E
draft, markov_inputs = [], []
for i in range(5):
    m = markov_embedding(prev)                # [B, 256]
    logits = base[:, i, :] + markov_proj(m)  # [B, 129280]
    prev = sample(logits)
    draft.append(prev)
    markov_inputs.append(m)
```

例如 F 由 `base[0] + bias(E)` 采出，G 由 `base[1] + bias(F)` 采出。若第一步改采了另一个 token，第二步的偏置就会改变，五组基础分数仍可复用。**串行依赖保留在 Markov 投影和采样中，Attention 与 MoE 无需为每个新候选重跑一遍。**

### 4.2 Confidence Head 估计送验价值

将每个位置合并残差流后的 5120 维向量与该步的 256 维 Markov 输入拼接，得到 5376 维向量。线性层输出一个置信度分数，经过 sigmoid 得到估计值。官方 `forward_head` 返回原始分数，使用时应核对调用方是否已做 sigmoid。

验证只能保留连续前缀。假设每个位置在此前候选都通过的条件下，接受概率估计为 `pᵢ`，则保留到该位置的估计概率为 `p₁ × … × pᵢ`。

| 候选 | F | G | H | I | J |
| --- | ---: | ---: | ---: | ---: | ---: |
| 条件置信度（示意） | 0.98 | 0.95 | 0.90 | 0.50 | 0.20 |
| 前缀累计概率 | 0.980 | 0.931 | 0.838 | 0.419 | 0.084 |

若批内验证预算有限，调度器可以优先给更可能通过的前缀分配计算量。**置信度影响送验长度，主模型决定是否接受。** 固定长度策略也可以直接送验全部 5 个候选。具体调度方式取决于推理框架、版本和配置。

## 5．一次验证后，下一轮从哪里开始？

假设五个候选全部送验。主模型将 `E F G H I J` 一次并行读入，用因果注意力计算六个位置的输出。每个位置预测下一位。下图给出贪心验证时第三个候选被拒绝的例子。

```text
主模型读入       E      F      G      H      I      J
                 ↓      ↓      ↓      ↓      ↓      ↓
主模型首选       F      G      X      ·      ·      ·
草稿候选         F      G      H      I      J      —
判定            接受   接受   拒绝   作废   作废   作废
```

**判断 H 是否接受，用的是 G 的输出。** 主模型在 G 后选择 X，故本轮新增 `F G X`。E 是上一轮已经确认的 token，不再重复计数。

| 状态 | 本例的值 |
| --- | --- |
| 本轮结束时已确认的序列 | `A B C D E F G X` |
| 可作为有效上下文复用的主模型状态 | 到 G 为止，H、I、J 对应的计算不能进入下一轮历史 |
| 需要补给草稿历史窗口的有效位置 | E、F、G 对应的主模型特征 |
| 下一轮查询块 | `[X, M, M, M, M]`，X 的主模型隐藏状态要等主模型读入 X 后才有 |

把**草拟数 K、送验数 V、接受数 A** 分开统计。本例 `K=5，V=5，A=2`，主模型计算了 `V+1=6` 个位置，实际新增 `A+1=3` 个 token。若五个全通过，J 位置的输出还能提供一个额外 token，一轮最多新增 6 个。这里假设未遇到停止符或生成长度上限。随机采样需要按框架的投机采样算法验收，不能直接套用表中的贪心比对。

## 6．在 vLLM-Ascend 里如何跟代码？

以下按 V2 Runner 路径定位。官方参考代码的 `forward_spec` 展示草稿网络前向，完整的请求调度、验证和有效长度管理由推理框架负责。不同版本的函数拆分可能变化，排查时优先按类名和函数名搜索。

| 关注点 | 源码入口 | 观察什么 |
| --- | --- | --- |
| 主模型采集特征和草稿输入 | [官方 model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py#L1157-L1179) 中的 `Transformer.forward`、`forward_spec` | 取特征发生在调用对应主干层之前，起始 token 单独传入 |
| 可见范围和两类预测头 | [官方 DSparkAttention 与 DSparkBlock](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py#L938-L1063) | `get_dspark_topk_idxs` 构造窗口与块内索引，`forward_head` 逐位加入 Markov 偏置 |
| 昇腾侧上下文 KV 与三层前向 | [vllm_ascend/models/deepseek_v41/dspark.py](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/deepseek_v41/dspark.py) | `combine_hidden_states`、`precompute_and_store_context_kv`、`DeepseekV41DSparkModel.forward` |
| 昇腾侧请求与注意力元数据 | [AscendDSparkSpeculator.propose](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/spec_decode/dspark/speculator.py) | 关注 `aux_hidden_states`、`num_rejected`、本轮草稿请求数和 KV 槽位映射 |
| 并行基础分数与逐位采样 | [vLLM DSparkSpeculator](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py) | 从 `_sample_sequential` 跟踪起始 token、上一步采样结果和置信度输入 |

**三层 KV 可以合并投影。** 昇腾实现中，三个草稿层接收相同的 `main_x`。将三组不同的投影权重拼成 `context_wkv_proj`，可以用一次矩阵乘法得到 `[N,3,512]`，其中 N 是本次要写入的上下文位置总数。随后按层拆分，分别做归一化、RoPE 和缓存写入。这里只合并了投影计算，三层各有自己的 KV 值和写入位置。

### 性能分析时先核对位置数

假设有 128 条纯解码请求，每条草拟并送验 5 个候选，不计 padding、并行切分和其他请求。

| 阶段 | 整批逻辑位置数 | 对应的计算 |
| --- | ---: | --- |
| 普通逐 token 解码 | 128 | 主模型每请求读入 1 个位置 |
| DSpark 草拟 | 640 | 每个草稿层处理 128 × 5 个查询位置 |
| 主模型验证 | 768 | 每条请求读入 1 个起始 token 和 5 个候选 |
| 若每条只送验 3 个 | 512 | 验证位置减少，已经完成的五位置草拟开销仍在 |

这几行分别描述不同阶段或不同方案。实际 MoE 通信选择还要看各 rank 的输入、并行配置、补齐长度和算子支持范围，不能仅凭整批位置数推断 MC2 路径。

评估收益时，在相同请求分布、并发和采样参数下比较开启前后的输出吞吐与每输出 token 耗时。把草稿 KV 投影、三层 Attention/MoE、词表投影与 Markov 采样、主模型验证分开计时，同时记录 K、V、A 的分布。若 V 已降低但耗时几乎没变，应检查验证批次是否仍补齐到同一张图，以及耗时是否集中在草拟阶段。

更多实现优化见 [DeepSeek V4.1 推理优化 PR 调研](./DeepSeek-V4.1推理优化PR调研.md)。本文的位置数与概率均为计算示例，未给出 NPU 实测加速比。
