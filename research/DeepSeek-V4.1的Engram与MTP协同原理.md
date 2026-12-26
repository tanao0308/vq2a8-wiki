# DeepSeek V4.1-Flash 的 Engram 与 MTP（DSpark）协同原理

[返回 VQ2A8 知识库](../VQ2A8知识库.md) · [模型结构](../model/DeepSeek-V4.1-Flash模型.md)

**Engram 给当前 token 补充特征，DSpark 用主模型的特征预测未来 token。** 在 V4.1-Flash 中，权重名 `mtp.0～2` 对应 3 层 DSpark 草稿网络。它从主模型接收隐藏状态和一个已确定的 token，向主模型送回最多 5 个候选 token。Engram 查表只发生在主模型内。

## 1．一轮推理中，数据怎么走？

假设主模型已读到 `A B C D`，刚预测出 `E`。图中层号按配置从 **0** 开始，`L1` 和 `L14` 对应主干的第 2 层和第 15 层。

```mermaid
flowchart TD
    P["已读入 A B C D"] --> T["词嵌入与主干计算"]
    P --> N["局部 token ID 构造 2/3/4-gram"]
    N --> M["Engram 多头哈希查表"]
    M -->|"记忆向量"| G["主模型 L1、L14 入口分别门控融合"]
    T -->|"当前隐藏状态"| G
    G --> R["后续主干层继续计算"]
    R -->|"L37、L38、L39 的输入特征"| F["拼接、投影、归一化"]
    R -->|"末层输出经 LM Head 采样"| E["已确定的 E"]
    F -->|"作为历史 KV 的来源"| S["DSpark 三层草稿网络"]
    E -->|"E 加 4 个噪声占位符"| S
    S --> B["5 组 logits 经 Markov Head 逐位修正"]
    B -->|"候选 ID 为 F G H I J"| V["主模型并行处理 E F G H I J"]
    E -->|"验证起点"| V
    V --> W["各位置按自己的前缀查 Engram、跑主干"]
    W --> A["用前一位置的输出验证下一候选"]
    A -->|"接受 F G，在 H 处改为 X"| U["下一轮使用 G 位置的特征和新 token X"]
    U -.->|"下一轮草拟"| S
    classDef memory fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef draft fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef verify fill:#dcfce7,stroke:#16a34a,color:#14532d
    class N,M,G memory
    class F,S,B draft
    class V,W,A,U verify
```

**看图时抓住两条数据流。** 主模型传给 DSpark 的隐藏状态包含 Engram 已经融入的上下文信息。DSpark 回传的候选 ID 决定了主模型验证时要查哪些表项。草稿网络不用再读一遍 Engram 表。

## 2．主模型如何把 Engram 的信息传给 DSpark？

**先看 D 位置。** 在 L1、L14 入口，Engram 分别用 `C D`、`B C D`、`A B C D` 查各自的表。每种长度有 8 个哈希头，每个头取 256 维。每层将 24 个向量拼成 6144 维，再投影得到键和值。当前隐藏状态与键的匹配程度决定门控权重，控制有多少值向量加回隐藏状态。同一个短语在不同语境下，查到的向量可以相同，实际加回的信息量可以不同。

**再看 DSpark 的两个输入。**

| 输入 | 从哪里来 | 在草稿网络中做什么 |
| --- | --- | --- |
| 上下文特征 | 主模型取 L37、L38、L39 **进入该层前**的隐藏状态，各自在 4 条残差分支上取均值 | 每个位置的 3 份 5120 维特征拼成 15360 维，投影回 5120 维并归一化，供各草稿层生成历史 KV |
| 起始 token | 主模型在 D 位置预测出的 E | 构造 `[E, 噪声, 噪声, 噪声, 噪声]`，让 3 层草稿网络并行算出 5 组候选分数 |

DSpark 的 Markov Head 再按前一个 token 修正下一位置的分数。例如先根据 E 修正 F 所在位置的分数，采样得到 F 后，再用 F 修正下一位置。这样，较重的网络计算可以并行完成，逐位依赖留给轻量预测头。

## 3．验证时会不会先看到答案？

**判断 H 是否接受，用的是 G 位置的输出。** 即使验证时整批 ID 都已知，主模型仍遵守因果顺序。下表用贪心解码举例，只列出 4-gram。

| 主模型输入位置 | 当前位置的 Engram 窗口 | 用该位置输出验证谁 | 验证结果 |
| --- | --- | --- | --- |
| E | `B C D E` | F | 接受 F |
| F | `C D E F` | G | 接受 G |
| G | `D E F G` | H | 主模型选 X，拒绝 H |
| H | `E F G H` | I | 依赖已拒绝的 H，结果作废 |

本轮确认的序列为 `A B C D E F G X`。主模型可复用到 G 为止的状态，下一轮草拟用 G 位置的特征和 X 起步。等主模型处理 X 时，4-gram 是 `E F G X`。被拒绝的 H、I、J 不得进入后续有效历史。**回退的是请求的有效前缀，Engram 参数表始终只读。**

## 4．Engram 是简化版 MTP 吗？

两者都会利用局部规律，区别在于它们产出的东西和节省的工作。

| 对比 | Engram | MTP（DSpark） |
| --- | --- | --- |
| 读到 D 时的任务 | 用以 D 结尾的短语补充 D 的表示 | 利用主模型特征和已生成的 E，猜测 F 到 J |
| 输出 | 融入当前位置的向量 | 等待验证的候选 token 及分数 |
| 主要作用 | 让主干通过查表获得常见局部模式的表示 | 候选被接受时，一次主模型前向可推进多个位置 |
| 关闭后 | 跳过已训练的模块会改变主模型计算，可能改变输出分布 | 仍可用包含 Engram 的完整主模型逐 token 生成 |

如果让 Engram 查到 `A B C D` 后直接返回后续文本，那就更接近 **N-gram 投机解码**。V4.1-Flash 的 Engram 返回特征向量，只有经过后续主干和输出头，才得到下一 token 的分布。

## 5．源码定位

- [模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) 中的 `engram_layer_ids`、`dspark_target_layer_ids`、`dspark_block_size` 决定查表位置、特征来源和候选长度。
- [官方 model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py) 中的 `Engram.forward`、`Transformer.forward`、`forward_spec` 和 `DSparkAttention.forward` 展示门控、取特征和草拟过程。[官方示例](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/README.md) 只演示前向与普通自回归生成。
- vLLM 的 [DSpark 实现](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/nvidia/dspark.py) 和 [Engram 实现](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/common/engram.py) 分别展示草稿网络、批内 token 与历史窗口的拼接。
