# VQ2A8 权重加载数据与接口细节

[模块汇总](../vq2a8-module-summary-wiki.md) · [分支总览](../vq2a8-wiki.md)

启动、建模、加载和后处理的完整调用图，以及配置类、scheme 的职责和关键属性，统一见模块汇总。本文保留库存实例、参数槽位和公共适配器接口细节。示例沿用原文的 `166a61cd1` / `c301affb4` 记录；上游接口曾对照本地 vLLM 归档 `ced6857afa0ea7b2e3f0846a62e1394e90f15607`。

```text
模型 checkpoint（逻辑结构；点分隔的 Tensor 名称不代表磁盘目录）
├─ config.json                              模型结构与量化配置
│  ├─ num_hidden_layers = 43                 主模型层数
│  ├─ hidden_size = 4096                     隐藏维度
│  ├─ moe_intermediate_size = 2048           专家中间维度
│  ├─ n_routed_experts = 256                 每层专家数
│  └─ quantization_config
│     ├─ quant_method = "vq2a8"
│     ├─ format = "vq2_mixed_gs32_source"
│     └─ format_version = 3
├─ model.safetensors.index.json              权重索引
│  └─ weight_map: dict[str, str]             完整 Tensor 名称 → 分片路径
└─ *.safetensors                             实际权重分片
   ├─ 主模型普通参数
   │  ├─ embed.weight                       Embedding 权重
   │  ├─ head.weight                        输出头权重
   │  ├─ norm.weight                        最终归一化权重
   │  └─ layers.{L}                         L 为层号
   │     ├─ attn.*                          Attention 权重与辅助参数
   │     ├─ ffn.shared_experts.*             共享专家权重
   │     ├─ ffn.gate.*                       Router 权重及路由参数
   │     ├─ attn_norm.weight / ffn_norm.weight
   │     └─ hc_*                            HC 参数
   ├─ 路由专家：layers.{L}.ffn.experts.{E}    E 为全局专家编号
   │  ├─ w13                                GateUp，逻辑权重 [N,K]=[4096,4096]
   │  │  ├─ VQ2（三字段）
   │  │  │  ├─ packed_indices               U8；shape=[128,256,16,8]
   │  │  │  ├─ codebooks                    FP8 E4M3FN；shape=[128,128,16,2]
   │  │  │  └─ out_dim_scale                U64；shape=[4096]；逐行 scale 编码
   │  │  └─ 或 MXFP4（两字段）
   │  │     ├─ weight                       U8；shape=[4096,2048]；打包 FP4
   │  │     └─ scale                        FP8 E8M0；shape=[4096,128]
   │  └─ w2                                 Down，逻辑权重 [N,K]=[4096,2048]
   │     ├─ VQ2（三字段）
   │     │  ├─ packed_indices               U8；shape=[128,128,16,8]
   │     │  ├─ codebooks                    FP8 E4M3FN；shape=[128,64,16,2]
   │     │  └─ out_dim_scale                U64；shape=[4096]
   │     └─ 或 MXFP4（两字段）
   │        ├─ weight                       U8；shape=[4096,1024]
   │        └─ scale                        FP8 E8M0；shape=[4096,64]
   └─ mtp.{阶段编号}.*                      MTP / draft 权重；主模型识别后跳过

上述尺寸为当前模型示例；逻辑权重尺寸与压缩 Tensor shape 不同。
同一投影只保存 VQ2 或 MXFP4 的一套字段。
GateUp/Down 支持：VQ2/VQ2、VQ2/MXFP4、MXFP4/MXFP4。

从分片 header 收集的元数据（此处不是实际权重数值）
└─ tensors: dict[str, dict]
   └─ "layers.0.ffn.experts.5.w13.codebooks"
      ├─ dtype: str = "F8_E4M3"              safetensors 类型标识
      ├─ shape: tuple = (128,128,16,2)       header 中的列表转换为元组
      ├─ data_offsets: list[int]            相对分片数据区的字节范围 [start,end]
      ├─ source_name: str                   完整源名称
      └─ shard: str                         分片相对路径

分类后的库存
├─ inventory                               路由专家字段索引
│  └─ (0,5,"w13")                          (layer, eid, projection) 元组键
│     ├─ packed_indices → 对应元数据
│     ├─ codebooks → 对应元数据
│     └─ out_dim_scale → 对应元数据
├─ roots                                   普通参数原始名称 → 元数据
├─ canonical_roots                         普通参数标准化名称 → 元数据
└─ mtp_tensors                             MTP 字段名称集合

库存记录名称、类型、尺寸和位置；实际权重数值在后续 load_weights() 阶段读取。
```

## 权重加载类关系

```text
图例：A(B) 表示 A 继承 B；属性树表示持有；--创建/调用--> 表示依赖。
范围：覆盖 VQ 主模型从配置创建、建模、参数分配到权重复制与后处理；省略方法参数。

VllmConfig
├─ model_config: ModelConfig
│  └─ hf_config: 模型配置对象                 层数、维度、专家数等
└─ quant_config: AscendVQ2A8Config(QuantizationConfig)
   ├─ layers: dict[int, VQ2A8LayerSpec]        每层专家清单与量化类型
   │  └─ specs: GS32ProjectionSpec            GateUp / Down 的尺寸规格
   ├─ _startup_state: GS32StartupState        运行配置校验状态，未建立时为 None
   └─ get_quant_method() --创建--> AscendFusedMoEMethod + GS32 Scheme

NPUWorker(WorkerBase)
└─ model_runner: NPUModelRunner(GPUModelRunner)
   ├─ 持有上述 VllmConfig
   └─ load_model() --调用--> DefaultModelLoader(BaseModelLoader)
      ├─ create_model() --创建--> AscendDeepseekV4ForCausalLM(nn.Module, ...)
      │  ├─ quant_config --------------------> 上述 AscendVQ2A8Config
      │  ├─ model: DeepseekV4Model(nn.Module, EagleModelMixin)
      │  │  ├─ embed_tokens: VocabParallelEmbedding
      │  │  ├─ layers: 多个 DeepseekV4DecoderLayer(nn.Module)
      │  │  │  ├─ self_attn: DeepseekV4Attention(nn.Module)
      │  │  │  │  └─ 普通 Linear 层 --选择--> 已有 FP8 / 非量化方法
      │  │  │  ├─ mlp: DeepseekV4MoE(nn.Module)
      │  │  │  │  ├─ gate: ReplicatedLinear                Router 参数
      │  │  │  │  ├─ shared_experts: DeepseekV2MLP(nn.Module)（按配置可无）
      │  │  │  │  │  └─ 普通 Linear 层 --选择--> 已有 FP8 / 非量化方法
      │  │  │  │  └─ experts: AscendMoERunner(MoERunner)
      │  │  │  │     └─ routed_experts: AscendRoutedExperts(RoutedExperts)
      │  │  │  │        ├─ quant_config ------> 上述 AscendVQ2A8Config
      │  │  │  │        ├─ quant_method: AscendFusedMoEMethod(FusedMoEMethodBase)
      │  │  │  │        │  └─ quant_method: AscendGS32FusedMoEScheme(AscendMoEScheme)
      │  │  │  │        │     ├─ layer_spec --> 上述 VQ2A8LayerSpec
      │  │  │  │        │     ├─ moe_config --> 框架共享的 FusedMoEConfig
      │  │  │  │        │     └─ expert_map --> 框架 ExpertMapManager 的映射
      │  │  │  │        ├─ 加载期 Parameter               由 method.create_weights() 注册
      │  │  │  │        ├─ vq2a8_full_ffn_bank: dict       加载后生成的 Tensor 集合
      │  │  │  │        └─ vq2a8_weights: GS32ExpertWeights
      │  │  │  │           └─ ops: _GroupedFullFFNOps      原生融合算子封装
      │  │  │  └─ input_layernorm / post_attention_layernorm: RMSNorm
      │  │  └─ norm: RMSNorm
      │  └─ lm_head: ParallelLMHead
      ├─ load_weights() --调用--> model.load_weights()
      │  └─ _load_vq2a8_weights() --调用--> scheme.load_expert_tensor()
      │     └─ scheme.weight_loader() --复制--> 上述加载期 Parameter 的本地槽位
      └─ 加载后处理 --调用--> method.process_weights_after_loading()
         └─ scheme.process_weights_after_loading()
            └─ 构建 bank、释放源 Parameter，创建上述 GS32ExpertWeights

基类补充（与上图对应，不表示对象持有）
├─ QuantizationConfig(ABC)
├─ BaseModelLoader(ABC)
├─ GPUModelRunner(LoRAModelRunnerMixin)
├─ RoutedExperts(PluggableLayer) → PluggableLayer(nn.Module)
├─ FusedMoEMethodBase(QuantizeMethodBase) → QuantizeMethodBase(ABC)
├─ AscendMoEScheme(ABC)
├─ AscendFusedMoEMethod 与 Scheme 是持有关系，不是继承关系
├─ 普通 Linear 的方法
│  ├─ AscendLinearMethod(LinearMethodBase) → LinearMethodBase(QuantizeMethodBase)
│  │  └─ 持有 AscendW8A8MXFP8DSDynamicLinearMethod（已有 ds_linear Scheme）
│  │     └─ 继承 AscendW8A8MXFP8DynamicLinearMethod(AscendLinearScheme)
│  │        └─ AscendLinearScheme(ABC)
│  └─ AscendUnquantizedLinearMethod(WeightSwitchMixin, UnquantizedLinearMethod)
├─ nn.Parameter(torch.Tensor)              权重张量类型，不是量化 Scheme
└─ AscendDeepseekV4ForCausalLM 的其他直接基类
   ├─ SupportsPP / SupportsLoRA / SupportsEagle3           上游能力接口
   └─ DeepseekV2MixtureOfExperts(MixtureOfExperts)          MoE 元数据接口

说明：数据类及 GS32ExpertWeights 未显式继承业务基类，直接继承 object。
图中不展开原有 Linear、Embedding、Norm 的内部实现与全部祖先；量化接口和专家容器的基类已列出。
```

## 上游加载接口

上游调用方位于 vLLM 包中，不在当前 vLLM-Ascend 仓库内：

| 上游类或函数 | 所属模块 | 作用 |
| --- | --- | --- |
| `register_quantization_config()`、`get_quantization_config()` | `vllm.model_executor.layers.quantization` | 注册、查找量化配置类 |
| `VllmConfig._get_quantization_config()` | `vllm.config.vllm` | 创建配置对象，供 `vllm_config.quant_config` 使用 |
| `get_quant_config()` | `vllm.model_executor.model_loader.weight_utils` | 根据量化名称找到配置类，调用 `from_config()` |
| `BaseModelLoader.load_model()` | `vllm.model_executor.model_loader.base_loader` | 组织模型构建、权重加载和加载后处理 |
| `DefaultModelLoader.load_weights()` | `vllm.model_executor.model_loader.default_loader` | 用标准权重迭代器调用模型的 `load_weights()` |
| `process_weights_after_loading()` | `vllm.model_executor.model_loader.utils` | 遍历模块，调用量化方法的加载后处理 |

## 库存结构示例

以下为**示意结构，不是实际模型的权重清单，也不是可直接运行的完整配置**；路径、尺寸、专家编号及量化类型仅用于说明索引方式，省略的专家和字段并不表示真实 checkpoint 可以缺失。

```python
quant_config = vllm_config.quant_config

# checkpoint 的量化配置字典，实际值由其 config.json 决定。
quant_config.source_config  # 例如包含 quant_method、format、format_version
quant_config.checkpoint_root  # Path("/models/example")

quant_config.weight_map = {
    "<第 0 层专家字段的完整源名称>": "vq2_mixed_gs32/shard-001.safetensors",
    "<普通参数的完整源名称>": "rest/shard-001.safetensors",
    # ...其余源名称
}

quant_config.layers = {
    0: VQ2A8LayerSpec(
        layer_index=0,
        expert_ids=(0, 1),  # 示例假设此模型只有两个逻辑专家
        specs={
            "gate_up": GS32ProjectionSpec(rows=4096, columns=4096),
            "down": GS32ProjectionSpec(rows=4096, columns=2048),
        },
        quant_types={
            "gate_up": {0: "vq2", 1: "mxfp4"},
            "down": {0: "vq2", 1: "mxfp4"},
        },
    ),
    # ...其余模型层
}

layer = quant_config.layers[0]
layer.specs["gate_up"].rows       # 4096
layer.quant_types["down"][1]     # "mxfp4"
```

`root_tensors` 以 checkpoint 中的源名称为键，`root_by_name` 以标准化后的模型名称为键；值是同一类 tensor 元数据，包括 `dtype`、`shape`、`source_name` 和 `shard` 等。它们用于检查普通权重并选择 Linear 的加载与执行方式，不等于实际权重数值。

这些状态分阶段填充：`__init__()` 保存 `source_config` 并初始化空库存；`bind_checkpoint()` 读取索引及 safetensors header，填充 `weight_map`、`layers` 等；构建专家层时 `validate_runtime_config()` 校验并创建 `_startup_state`。LayerSpec 的 `expert_ids` 是全局库存；EP 下 scheme 根据框架映射过滤本地专家，不再自行计算专家归属。

### 与其他配置对比

| 选择 | `vllm_config.quant_config` | 主要记录和使用方式 |
| --- | --- | --- |
| 未启用量化 | 通常为 `None` | 使用对应层的非量化路径；具体模型仍可有自己的数据类型和加载逻辑 |
| 普通 HF FP8 | [AscendFp8Config](../../vllm-ascend-vq2a8/vllm_ascend/quantization/configs/fp8_config.py) | 继承上游 `Fp8Config`，使用如 `weight_block_size`、`activation_scheme`、`ignored_layers` 等配置，为 Linear 或 MoE 选择已有 FP8 scheme；跳过的层可走非量化方法 |
| VQ2A8 GS32 | `AscendVQ2A8Config` | 除格式声明外，还绑定 source-v3 的权重库存，记录每层每个专家的 GateUp/Down 类型，按库存创建和加载混合专家参数 |

两种量化配置都接入上游量化注册体系，并通过 `get_quant_method()` 为模型层选择方法。普通 HF FP8 的字段以其父类 `Fp8Config` 的实现和具体 checkpoint 为准；DeepSeek-V4 的 `deepseek_v4_fp8` 在同一文件里还有独立的 `AscendDeepseekV4FP8Config`，不能把它与通用 HF FP8 的配置完全等同。

## `AscendFusedMoEMethod` 的结构与作用

[`AscendFusedMoEMethod`](../../vllm-ascend-vq2a8/vllm_ascend/quantization/method_adapters.py) 继承上游 `FusedMoEMethodBase`，是 Ascend 量化方案与标准 MoE 层接口之间的适配器。它用于多种 Ascend MoE 量化方案；VQ2A8 使用它包装 `AscendGS32FusedMoEScheme`，由后者负责具体的专家权重格式和计算。

`AscendFusedMoEMethod.quant_method` 保存具体 scheme；`tid2eid` 是构造时传入并保存的映射信息。method 还通过 `super().__init__(moe_config)` 初始化上游基类。它不保存整个 checkpoint 库存，也不直接持有最终 FFN bank：前者由配置对象管理，后者由专家层保存。

| 接口 | 适配器的职责 | VQ2A8 下的实际处理 |
| --- | --- | --- |
| `create_weights()` | 调用 scheme 获取参数张量，将其包装为不参与梯度计算的 `Parameter` 并注册到专家层；合并公共属性及 scheme 提供的逐参数属性 | `get_weight()` 按本地专家及投影精度分配参数；`get_weight_attrs()` 提供对应的加载器和参数名称 |
| `process_weights_after_loading()` | 若 scheme 提供后处理方法，则转交该方法 | 校验加载完整性，构建最终 FFN bank，释放源参数并建立执行对象 |
| `apply()` | 转发输入、TopK 路由及共享专家相关参数 | scheme 接入公共 MoE 通信和专家计算流程 |
| `supports_eplb` | 读取 scheme 声明的能力，缺省为 `False` | GS32 scheme 明确声明不支持 EPLB |
| `maybe_make_prepare_finalize()` | 返回 `None`，保留 Ascend 自己的 MoE 通信与执行路径 | 不由上游 modular-kernel 初始化替换该路径 |

加载阶段，适配器负责把 scheme 分配的张量注册为模型参数，并为参数设置加载属性；具体字段校验、专家定位和数据复制由 scheme 的加载方法完成。运行阶段，适配器的 `apply()` 同样只转发调用，具体计算路径由 scheme 决定。

## 本地参数槽位示例

以下是结构示意，不代表真实模型的专家分布或权重数据。假设本 rank 负责全局专家 0、1，且 GateUp 均为 VQ2：

```python
# get_weight() 之后：一个参数的各本地专家占据不同槽位。
scheme.parameter_experts["w13_packed_zn"]  # {0: 0, 1: 1}
scheme.loaded_experts["w13_packed_zn"]     # set()

# 专家 0 的 packed_indices 加载成功后，数据复制到槽位 0。
scheme.loaded_experts["w13_packed_zn"]     # {0}
# 专家 1 的同一字段也完成后：
scheme.loaded_experts["w13_packed_zn"]     # {0, 1}
```

这些映射记录的是专家身份、槽位和加载状态，不是权重数值。源字段名到内部参数名的对应关系由 `SOURCE_TO_NATIVE` 定义；各投影和量化类型分别分配对应字段。

## 专家归属与参数分配

每张 EP 卡加载自己负责的完整专家，专家矩阵不做 TP 切分。构建专家层时，框架已经建立 `ExpertMapManager`；VQ 直接使用其中全局到本地编号的映射，过滤远端专家并组织本地参数。原 `GS32ExpertPlacement` 与独立的 `vq2a8_gs32_ep.py` 已删除。

| 修改文件（相对代码仓库） | 加载侧职责 |
| --- | --- |
| `vllm_ascend/quantization/configs/vq2a8_config.py` | 校验整专家 EP 等配置边界；创建 scheme 时传入框架专家映射和共享 `moe_config`。 |
| `vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py` | `_validate_expert_layout()` 校验 GS32 所需布局；`get_weight()` 按框架归属与量化类型分配参数；加载时使用 `parameter_experts` 定位类型专属槽位。 |
| `vllm_ascend/quantization/method_adapters.py` | 将 scheme 分配的张量注册为 Parameter，并附加加载器等属性。 |

`parameter_experts` 保存全局专家到某个量化参数槽位的映射。例如本地专家 0、2 使用 VQ2，1 使用 MXFP4，则 VQ2 参数槽位可为 `{0: 0, 2: 1}`，MXFP4 参数槽位为 `{1: 0}`。这些槽位与框架的本地专家编号含义不同，需要保留。

本地容量和 EP 规模直接复用 `moe_config.num_local_experts`、`moe_config.ep_size`。SwiGLU limit 取框架层的 `swiglu_limit`，打包结果保存对应算子配置；改变专家归属或打包配置需要重新加载和捕获图。

## DSpark draft 配置与基变换权重

VQ target 使用独立的原始 DeepSeek-V4 FP8/FP4 draft。加载前检查 draft 的配置、模型几何、辅助层和权重索引，并构造独立量化身份，避免 draft 继承 target 的 VQ 配置。结构检查不能证明两个 checkpoint 的来源一致。

| 修改文件（相对代码仓库） | 加载侧职责 |
| --- | --- |
| `vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_dspark.py` | `validate_vq2a8_dspark_config()` 校验兼容性；`prepare_vq2a8_dspark_config()` 准备独立 draft 配置及适用的图桶。 |
| `vllm_ascend/models/deepseek_v4/draft_basis.py`（新增） | 校验并读取 `dspark_draft_basis` 指定的基变换数据，提供辅助状态恢复函数。 |
| `vllm_ascend/models/deepseek_v4/dspark.py` | 构建 draft 模型时加载可选逆变换并注册 `target_basis_inverse` buffer；draft 投影使用恢复后的辅助状态。 |

仅在显式配置相应基变换数据时启用恢复；它解决 VQ target 辅助状态与原始 draft 投影的基不一致问题。运行入口见[运行时文档](vq2a8-runtime-wiki.md#5-dspark-的运行入口)。
