# VQ2A8 权重加载数据与接口细节

[模块汇总](../vq2a8-module-summary-wiki.md) · [分支总览](../vq2a8-wiki.md)

启动、建模、加载和后处理的完整调用图，以及配置类、scheme 的职责和关键属性，统一见模块汇总。本文保留库存实例、参数槽位和公共适配器接口细节。示例沿用原文的 `166a61cd1` / `c301affb4` 记录；上游接口曾对照本地 vLLM 归档 `ced6857afa0ea7b2e3f0846a62e1394e90f15607`。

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

这些状态分阶段填充：`__init__()` 保存 `source_config` 并初始化空库存；`bind_checkpoint()` 读取索引及 safetensors header，填充 `weight_map`、`layers` 等；构建专家层时 `validate_runtime_config()` 校验并创建 `_startup_state`。LayerSpec 的 `expert_ids` 是全局库存；EP 下各 rank 的本地专家选择在 scheme 中完成。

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
