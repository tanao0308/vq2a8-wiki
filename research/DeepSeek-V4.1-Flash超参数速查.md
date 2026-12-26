# DeepSeek V4.1-Flash 超参数速查

## 1．推理采样超参数

**`temperature=0` 走贪心解码，每步取分数最高的 token。`temperature=1` 保留原始分数尺度，仍然会随机采样。** [DeepSeek-V4.1-Flash-1017 官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#how-to-run-locally)推荐 `temperature=1.0`、`top_p=1.0`。

| 参数 | 控制什么 | 怎么选 |
| --- | --- | --- |
| `temperature` | 调整候选概率的集中程度 | 对比量化前后输出时可先用 0。随机采样时，越接近 0 越偏向高分词，超过 1 则分布更平坦 |
| `top_p` | 按概率从高到低保留累计概率达到阈值的最小候选集合 | 1.0 关闭此项截断。0.9 表示保留至少 90% 的概率质量 |
| `top_k` | 限制候选数量 | 在 vLLM 中，0 关闭此项截断，1 只保留最高分候选 |
| `seed` | 指定采样随机种子 | 随机采样对比时固定种子，便于复测。跨硬件、批次或实现仍可能出现差异 |
| `max_tokens` | 限制本次最多新生成多少个 token | 按任务设置。遇到结束符或停止条件可以提前结束 |

### 温度和 top_p 怎么配合？

假设 A、B、C 的原始概率分别为 60%、30%、10%。当温度 `T > 0` 时，用 `softmax(logits / T)` 计算概率。下表只改变温度，关闭其他截断和惩罚。

| 温度 | A | B | C |
| ---: | ---: | ---: | ---: |
| 0（贪心） | 100% | 0% | 0% |
| 0.5 | 78.3% | 19.6% | 2.2% |
| 1.0 | 60.0% | 30.0% | 10.0% |
| 2.0 | 47.3% | 33.4% | 19.3% |

固定 `temperature=1`，再把 `top_p` 调到 0.85。A 单独只有 60%，加上 B 就达到 90%，因此只保留 A、B。重新归一化后，抽到 A 的概率约为 66.7%，B 约为 33.3%。**`top_p` 控制保留的概率质量，`top_k` 控制候选个数。**

### 两种常用设置

- **复现官方采样方式**时，先用 `temperature=1.0, top_p=1.0`。官方列出的上下文窗口为 1M，建议长输出任务预留至少 256K 的生成上限。实际请求的输入与生成总长度受服务端 `max_model_len` 限制。
- **排查 W2A8 精度差异**时，先固定输入 token、聊天模板和生成上限，用 `temperature=0` 找到首次输出分歧。再用相同前缀比较两边的 logits 和前两名分差，避免把后续输入不同造成的偏差算到量化上。

开启 DSpark 后，主模型与草稿模型的采样设置要分开核对。[官方参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py#L1044-L1063)在加入 Markov 偏置后再按温度采样。服务框架可以单独选择草稿采样策略。各参数的运行时语义见 [vLLM SamplingParams](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py)。

## 2．GPQA Diamond 评测怎么设？

**对齐 DeepSeek V4.1-Flash 的 GPQA Diamond 评测，显式设置 `temperature=1.0, top_p=1.0`。** [技术报告 §5.3.1 与表 3](https://arxiv.org/html/2609.19969v1#S5.SS3)给出的原版 Flash 成绩为 **90.9%（Pass@1）**。这个成绩对应原版 Flash。Flash-1017 模型卡也推荐相同采样参数，评测时仍需记录所用权重版本。

### 不填参数时，默认值从哪里来？

GPQA Diamond 没有统一的采样默认值。评测工具可能已经替你填了请求参数，服务端只会为未指定的字段补默认值。

| 配置来源 | 温度 | 还要注意什么 |
| --- | ---: | --- |
| [AISBench 的 GPQA 零样本 CoT 任务](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/gpqa/gpqa_gen_0_shot_cot_chat_prompt.py) | 未指定 | 选择 Diamond 子集，定义提示词和答案提取方式。采样参数看模型配置 |
| [AISBench 的 vllm_api_stream_chat 模板](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py) | 0.01 | 未显式设置 `top_p`，`max_out_len=512`。低温采样仍可能随机，长推理可能在给出选项前被截断 |
| [lm-evaluation-harness 的 GPQA 零样本 CoT 模板](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gpqa/cot_zeroshot/_gpqa_cot_zeroshot_yaml) | 0.0 | `do_sample=false`，采用贪心解码 |
| [vLLM SamplingParams](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py) | 1.0 | 类默认 `top_p=1.0`。若模型仓库提供 `generation_config.json`，[vLLM 默认加载其中的生成配置](https://docs.vllm.ai/en/stable/getting_started/quickstart/)，实际服务值还要结合启动参数核对 |

### W2A8 对比建议

1. **排查分歧**。基线与 W2A8 都设置 `temperature=0, top_p=1`，每题先跑一次。固定题目、选项顺序、提示模板、思考强度和答案提取规则，单独统计截断及未提取到选项的题数。
2. **评估采样精度**。两侧都改用 `temperature=1, top_p=1`，使用相同的一组不同种子重复评测，报告各轮 Pass@1、均值和波动。每次作答独立计分，多次采样后只要答对一次就算对会改变指标。
3. **核对长度预算**。先抽样查看生成长度和结束原因，再给两侧设置相同且足够的输出上限。技术报告的 GPQA 设置段没有列出专用的 `max_tokens`、种子或每题重复次数。模型卡的 256K 是通用长输出建议，不能据此推断 GPQA 实际使用的上限。

## 3．其他模型超参数一览

以下按 [Flash-1017 权重配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json)整理，层号从 0 开始。这些值描述模型结构和权重格式，通常随检查点固定。

| 模块 | 关键参数 |
| --- | --- |
| 主干与 mHC | 40 层，隐藏维度 5120，4 条残差流，词表 129280 |
| Attention 与 CSA2 | 64 个 Q 头、1 个 KV 头，头维度 512，滑窗 128，全局检索 Top-512 |
| MoE | 384 个路由专家选 6 个，另有 1 个共享专家，中间维度 2304 |
| Engram | L1、L14，使用 2～4-gram，每种长度 8 个哈希头，每头 256 维 |
| DSpark | 取 L37～L39 的输入特征，3 层草稿网络，块宽 5，128 个路由专家选 3 个 |
| 官方量化与视觉 | FP8 权重块 32 × 32，专家 FP4。视觉编码器 32 层，隐藏维度 1024 |

[返回 Wiki 首页](../VQ2A8知识库.md) · [主模型结构](../model/DeepSeek-V4.1-Flash模型.md) · [DSpark 计算流程](./DeepSeek-V4.1的DSpark模型结构与计算流程.md)
