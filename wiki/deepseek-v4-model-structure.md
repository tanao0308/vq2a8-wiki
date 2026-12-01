# DeepSeek-V4 模型结构与类关系

本文以 `C:\code\vllm-ascend-vq2a8` 的 `vllm_ascend/models/deepseek_v4/model.py` 为主，梳理 `AscendDeepseekV4ForCausalLM` 的继承、内部组件和前向流程，作为 [VQ2A8 总 wiki](../vq2a8-wiki.md) 的补充。文中主要类链接指向当前工作树；总 wiki 的对比快照是 `166a61cd1`，当前检出可能不同。

首先区分：**继承**是 `class A(B)` 的父子关系；**组合**是 `self.xxx = 某个对象` 的包含关系。例如 `DeepseekV4Model` 不是 `AscendDeepseekV4ForCausalLM` 的父类，而是它的 `self.model` 成员。

## 模型如何被选中

[models/__init__.py](../../vllm-ascend-vq2a8/vllm_ascend/models/__init__.py) 向 vLLM 的 `ModelRegistry` 注册：

```text
模型架构名 "DeepseekV4ForCausalLM"
  → vllm_ascend.models.deepseek_v4.model:AscendDeepseekV4ForCausalLM
```

因此，加载匹配的架构时，vLLM 可以构建 Ascend 的模型实现。多模态和 DSpark 还有独立注册入口；本文主要看文本主模型。

## 继承关系

下图只展示主要类的直接继承；右侧备注表示职责，不表示所有能力在所有配置下都可用。

```text
torch.nn.Module
  ├─ AscendDeepseekV4ForCausalLM
  ├─ DeepseekV4Model
  ├─ DeepseekV4DecoderLayer
  ├─ DeepseekV4Attention
  ├─ DeepseekV4MoE
  └─ DeepseekV2MLP

vLLM MixtureOfExperts（接口协议）
  └─ DeepseekV2MixtureOfExperts
       └─ AscendDeepseekV4ForCausalLM（多重继承之一）

vLLM SupportsPP / SupportsLoRA / SupportsEagle3（接口协议）
  └─ AscendDeepseekV4ForCausalLM（多重继承）

vLLM EagleModelMixin
  └─ DeepseekV4Model（与 nn.Module 多重继承）

vLLM DeepseekV4SWACache
  └─ AscendDeepseekV4SWACache
```

外层类源码实际写法：

```python
class AscendDeepseekV4ForCausalLM(
    nn.Module, SupportsPP, DeepseekV2MixtureOfExperts,
    SupportsLoRA, SupportsEagle3
):
    model_cls = DeepseekV4Model
```

`nn.Module` 提供 PyTorch 模块机制；`SupportsPP`、`SupportsLoRA`、`SupportsEagle3` 是 vLLM 的能力接口协议；`DeepseekV2MixtureOfExperts` 提供 MoE 元数据相关实现。**类声明能力不等于 VQ2A8 支持所有组合**：GS32 配置另有 PP、LoRA、推测解码等限制。

## 模型对象的组成

```text
AscendDeepseekV4ForCausalLM                    [F1]
├─ config / quant_config                      模型和量化配置
├─ model: DeepseekV4Model                     [F2]
│  ├─ embed_tokens: VocabParallelEmbedding    token → embedding
│  ├─ layers: 多个 DeepseekV4DecoderLayer     [F3]
│  │  ├─ self_attn: DeepseekV4Attention       [F4]
│  │  │  ├─ wq_a / q_norm / wq_b              Q 投影和归一化
│  │  │  ├─ wkv / kv_norm                     KV 投影和归一化
│  │  │  ├─ wo_a / wo_b                       输出投影
│  │  │  ├─ compressor                        压缩层时存在
│  │  │  ├─ indexer                           compress_ratio=4 时创建
│  │  │  └─ dsa_attn                          Ascend DSA 执行对象
│  │  ├─ mlp: DeepseekV4MoE                   [F5]
│  │  │  ├─ gate: ReplicatedLinear            router gate
│  │  │  ├─ shared_experts: DeepseekV2MLP     [F6]，按配置可能为 None
│  │  │  └─ experts: AscendMoERunner           [F7]，由工厂创建
│  │  │     ├─ router                         Top-K / hash 路由
│  │  │     └─ routed_experts: AscendRoutedExperts [F8]
│  │  │        └─ quant_method: AscendFusedMoEMethod [F9]
│  │  │           └─ quant_method: AscendGS32FusedMoEScheme [F10]（VQ 路径）
│  │  ├─ input_layernorm / post_attention_layernorm
│  │  └─ HC 参数与 hc_pre / hc_post
│  ├─ hc_head / hc_norm                       聚合 HC 流
│  └─ norm: RMSNorm                           最终归一化
├─ lm_head: ParallelLMHead                    hidden states → 词表投影
└─ logits_processor: LogitsProcessor          组织 logits 输出
```

图中只列关键成员，不是完整的 `nn.Module` 树。`DSAModules` 将 attention 的投影、cache、compressor 等提供给 `AscendDeepseekSparseAttention`，不是另一套权重。PP 模式下非所属 stage 的 embedding、norm 或 lm_head 会使用 `PPMissingLayer`；VQ GS32 的支持边界仍由量化配置校验决定。

| 标记 | 类 / 文件 | 主要作用 |
| --- | --- | --- |
| F1 | [AscendDeepseekV4ForCausalLM](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py) | vLLM 语言模型外壳：构建主体和 lm_head、加载权重、提供 forward / logits 接口 |
| F2 | `DeepseekV4Model`，同一 [model.py](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py) | embedding、多层 Decoder、HC head 和最终 norm |
| F3 | `DeepseekV4DecoderLayer`，同上 | 一层 Attention 与 MoE，配合 norm、HC 前后处理 |
| F4 | `DeepseekV4Attention`，同上 | 构造 Q/KV/O 投影、cache、可选 compressor / indexer，接入 DSA |
| F5 | `DeepseekV4MoE`，同上 | 创建 gate、可选共享专家和 MoE runner；组织 routed/shared 输出 |
| F6 | `DeepseekV2MLP`，同上 | 本模型中的共享专家 MLP：GateUp、SwiGLU、Down |
| F7 | [AscendMoERunner](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/fused_moe.py) | gate、路由专家、共享专家、输出合并的前向编排 |
| F8 | [AscendRoutedExperts](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/routed_experts.py) | 路由专家的 Top-K、通信和量化方法调用 |
| F9 | [AscendFusedMoEMethod](../../vllm-ascend-vq2a8/vllm_ascend/quantization/method_adapters.py) | 统一 MoE 量化方法包装，委托给具体 scheme |
| F10 | [AscendGS32FusedMoEScheme](../../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py) | VQ 专家的权重加载、打包及前向接入 |

`AscendRoutedExperts` 中的 `quant_method` 是通用包装；包装里的 `quant_method` 才是 VQ scheme。VQ 执行所用 `GS32ExpertWeights` 是加载后挂在 routed experts 层上的对象，负责组织 bank 与 FFN 调用，详见[专家计算文档](vq2a8-expert-compute-wiki.md)。

## 主要前向调用

```text
上游 ModelRunner 执行模型
  └─ AscendDeepseekV4ForCausalLM.forward()
       └─ self.model(...) → DeepseekV4Model.forward()
            ├─ 首个 PP stage：input_ids → embed_tokens
            │  其他 stage：接收 intermediate_tensors
            ├─ 遍历本 stage 的 DeepseekV4DecoderLayer
            │    ├─ HC pre → norm → DeepseekV4Attention
            │    ├─ HC post
            │    ├─ HC pre → norm → DeepseekV4MoE
            │    │    ├─ gate / router → 选择路由专家
            │    │    ├─ routed experts（VQ 时使用 GS32 FFN）
            │    │    └─ 共享专家及结果合并（按配置）
            │    └─ HC post
            ├─ 非末 stage：返回 intermediate_tensors
            └─ 末 stage：hc_head → norm → hidden_states

随后由 runner 的采样流程调用模型 compute_logits(hidden_states)
  └─ logits_processor(lm_head, hidden_states) → logits → 采样
```

重点：外层 `forward()` 返回模型主体的 hidden states，**不是在该方法内直接完成 token 采样**；`compute_logits()` 是单独入口。是否启用特定并行、共享专家、推测解码分支由运行配置决定。

## VQ 在模型结构中的接入点

1. 外层模型初始化取得 `vllm_config.quant_config`；如果名称为 `vq2a8`，构建参数前先调用 `bind_checkpoint()` 建立 source-v3 库存。
2. `DeepseekV4DecoderLayer` 把量化配置传给 Attention 和 `DeepseekV4MoE`；具体 Linear 和专家层由配置的 `get_quant_method()` 选择方法。
3. `DeepseekV4MoE.gate` 自身传 `quant_config=None`；VQ 情况下为保留 router 权重精度指定 FP32 参数。路由专家的计算则使用 VQ scheme。
4. 外层 `load_weights()` 检测到 VQ 后调用 `_load_vq2a8_weights()`，将专家字段和普通参数分流加载；加载后 scheme 建立完整 FFN bank。

因此 `AscendDeepseekV4ForCausalLM` 并不是一套只给 VQ 使用的模型类，VQ 是通过量化配置、权重加载和专家计算方案接入其中。Attention、共享专家和其他组件的 dtype / 方法由各自配置与 checkpoint 决定。

## 展开：VQ 与普通模型路径如何分流

以下对照本地 `c301affb4` 的框架入口；完整路由和计算条件分别见[路由](vq2a8-routing-wiki.md)及[专家计算](vq2a8-expert-compute-wiki.md)。

```text
AscendDeepseekV4ForCausalLM 构建
  ├─ quant_config 名称为 vq2a8 → bind_checkpoint() 建立专家库存
  └─ 其他配置 → 继续对应的既有建模路径
       ↓
创建 Decoder / Attention / MoE 并传递量化配置
  ├─ 普通 Linear → 按权重规格选择既有 FP8 / 非量化方法
  ├─ router gate → 不使用 VQ 专家 scheme
  └─ routed experts → 创建 VQ scheme 并包装成 MoE method
       ↓
load_weights()
  ├─ VQ → _load_vq2a8_weights() 分流专家、普通参数、MTP 字段
  └─ 其他 → 既有模型加载路径
       ↓
前向：Attention → MoE 路由与专家计算 → 合并 → 后续模型层
```

图中 Linear 方法和 routed experts 的选择针对 VQ 配置；不表示其他量化配置均采用同样的方法。

## 建议阅读顺序

1. `AscendDeepseekV4ForCausalLM.__init__()`、`forward()`、`compute_logits()`：先看外壳。
2. `DeepseekV4Model.__init__()`、`forward()`：看 embedding、layers、HC head 和 norm。
3. `DeepseekV4DecoderLayer.forward()`：看一层 Attention / MoE 与 HC 的先后关系。
4. `DeepseekV4MoE.__init__()`、`forward()`：看 gate、共享专家与 `experts`。
5. `AscendMoERunner` → `AscendRoutedExperts` → VQ scheme：沿[路由](vq2a8-routing-wiki.md)和[专家计算](vq2a8-expert-compute-wiki.md)继续阅读。
