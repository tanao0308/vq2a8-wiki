# VQ2A8 专家计算接口细节

[模块汇总](../vq2a8-module-summary-wiki.md) · [分支总览](../vq2a8-wiki.md)

专家计算的调用图、类职责和融合技术方案统一见模块汇总。本文保留输入输出契约、字节视图及图资源边界，细节沿用 `c301affb4` 的诊断开启路径；后续版本的 `enable_quantization_checks` 开关说明见汇总中的关键类章节。

## 原生算子注册边界

`load_grouped_operator()` 准备自定义算子环境并导入扩展，`verify_registered_operator()` 检查 schema、PrivateUse1 和 Meta 注册；该检查不执行 NPU 计算，注册成功不代表设备数值或性能通过。源码见 [vq2a8_gs32_runtime.py](../../vllm-ascend-vq2a8/vllm_ascend/quantization/vq2a8_gs32_runtime.py)。

`fused_experts()` 是 Python 编排入口，dispatch、FFN 与 combine 可分别调用设备算子，不应将整个编排等同于一次完整 FFN 调用。

## GS32ExpertWeights 内部步骤

### 1. 输入与路由 metadata

`prepare_identity_metadata()` 接受 counts 或 prefix 格式的 `group_list`，返回安全 counts、路由状态及 `[live_rows, valid]` 摘要。

当前要求本 rank 的专家 bank 按本地逻辑编号连续排列，因此该路径不再构造额外的专家行重排。空输入单独返回空的 BF16 输出并检查计数。

### 2. 两种激活输入

| 来源 | 分发结果 | GS32 处理 |
| --- | --- | --- |
| AllGather | BF16；VQ 路径不提供量化 scale | `prepare_unchecked()` 对有效行准备 MXFP8 激活与 scale，并产生检查标志 |
| MC2 融合量化 | E4M3 激活和 dynamic scale | `prepare_quantized()` 检查、清洗有效数据和 scale，生成标志，不重新量化 |

代码依据是 `dynamic_scale is None` 分支。已量化输入要求 E4M3，scale 按每 32 个激活值一组；padding 不作为有效 token 参与计算。

### 3. 调用完整 FFN

`_GroupedFullFFNOps.full_ffn()` 将激活、scale、专家 counts 和权重 bank 传给已注册的 Torch 算子。传入的 `.view()` 是字节视图适配，并非数值重新量化。

| 入参类别 | 主要内容 |
| --- | --- |
| 激活 | E4M3 `x`、E8M0 `x_scale` |
| 专家计数 | 每个本地专家处理的 token 数 `counts` |
| GateUp / Down bank | 分别传入打包权重、辅助表、row scale |
| 精度与激活配置 | Gate/Down 的 W4 bitmap、`swiglu_variant` |

一次算子调用完成 `GateUp → SwiGLU → 中间 MXFP8 量化 → Down`，返回 BF16 专家输出和中间 scale。低层实现位于 [csrc 算子目录](../../vllm-ascend-vq2a8/csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz)，不在本文展开。

### 4. 有效性检查与图生命周期

`finish_full_ffn()` 结合输入、路由、中间 scale 和输出状态，处理 padding / 非有限值并写入每层 validity。`GS32ExpertWeights` 在没有延迟检查的情况下同步检查；runner 初始化后可把各层标志绑定为整模型状态，按 runner 路径统一检查。

图捕获时，`capture_owners` 持有本次捕获使用的输入、输出和中间 Tensor；捕获期还会检查路由行容量。普通 eager 的输入和中间对象按当前流的异步生命周期管理。`graph_row_capacity` 是 decode 图捕获容量约束，不是普通 eager prefill 的固定行数上限。
