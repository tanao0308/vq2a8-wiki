# VQ2A8 专家计算接口细节

[模块汇总](../vq2a8-module-summary-wiki.md) · [分支总览](../vq2a8-wiki.md)

专家计算的整体调用图和融合技术方案见模块汇总。本文展开算子适配类、输入输出契约、字节视图及图资源边界，对照 `d9da7cf1a`。

## 原生算子注册边界

`load_grouped_operator()` 准备自定义算子环境并导入扩展，`verify_registered_operator()` 检查 schema、PrivateUse1 和 Meta 注册；该检查不执行 NPU 计算，注册成功不代表设备数值或性能通过。源码见 [vq2a8_gs32_runtime.py](../../vllm-ascend-vq2a8/vllm_ascend/quantization/vq2a8_gs32_runtime.py)。

`fused_experts()` 是 Python 编排入口，dispatch、FFN 与 combine 可分别调用设备算子，不应将整个编排等同于一次完整 FFN 调用。

## _GroupedFullFFNOps：完整 FFN 算子适配类

`_GroupedFullFFNOps` 是 VQ 需求新增的内部类，定义在 [ops/fused_moe/vq2a8_gs32.py](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32.py)。它绑定原生完整 FFN，并集中处理输入校验、已量化数据清洗和输出收尾；专家权重 bank、路由计数及图资源仍由 `GS32ExpertWeights` 管理。原 activation 文件中的包装方法已合并进此类，设备侧清洗和收尾 kernel 则并入 [Triton 路由文件](../../vllm-ascend-vq2a8/vllm_ascend/ops/triton/activation/vq2a8_gs32_routes.py)，此类不再执行 BF16 → FP8 量化。

下面的类型根据当前实现归纳；`M` 为路由缓冲区行数（含 padding），`K` 为输入 hidden size，`D` 为输出宽度，`E` 为本地专家数。

```text
_GroupedFullFFNOps
├─ 实例属性
│  ├─ device: torch.device
│  │    显式带编号的 NPU 设备，如 npu:0；构造时校验。
│  └─ operator: Callable[..., torch.Tensor]
│       从 torch.ops._C_ascend 取得的完整 FFN 算子入口。
│       本类不保存专家权重；每次调用通过 bank 传入。
│
├─ __init__(device) -> None
│  ├─ 输入：device，torch.device 或可被 torch.device() 解析的设备表示。
│  ├─ 功能：校验为显式 NPU index，在该设备上下文加载算子扩展，绑定 operator。
│  └─ 异常：CPU 或未指定 index 的设备抛 ValueError；扩展加载失败向上传播。
│
├─ full_ffn(data, scales, counts, bank) -> Tensor
│  ├─ 输入
│  │  ├─ data: Tensor [M,K]，已量化 E4M3 数据或其 uint8 字节载体。
│  │  ├─ scales: Tensor，每 K32 一项 E8M0 scale；允许对应 uint8 字节载体。
│  │  ├─ counts: Tensor[int64] [E]，本次原生调用的 launch counts，合计为 M。
│  │  └─ bank: dict，完整专家常驻权重与计算配置。
│  │     ├─ fields: dict[str, Tensor]
│  │     │    gate/down 的 weight、table、row_scale。
│  │     ├─ gate_w4 / down_w4: Tensor，投影采用 VQ2 或 MXFP4 的位图。
│  │     └─ swiglu_variant: int，原生算子的 SwiGLU 变体编号。
│  ├─ 功能：将 data 解释为 E4M3、row_scale 解释为 uint64，
│  │        将 scales 解释为 E8M0 并整理成 [M,K/64,2]，调用 operator。
│  └─ 输出：Tensor[BF16] [M,D]；中间激活和 scale 留在原生算子内部。
│
├─ check_eager() -> None                                  [静态方法]
│  ├─ 输入：无显式参数，读取当前 NPU stream 的图捕获状态。
│  ├─ 功能：防止 eager 专家路径在图捕获过程中执行。
│  └─ 异常：检测到捕获时抛 RuntimeError；不负责开启或关闭图模式。
│
├─ prepare_quantized(hidden, scales, *, route_flags,
│                    route_metadata, enable_quantization_checks) -> tuple
│  │                                                      [静态方法]
│  ├─ 输入
│  │  ├─ hidden: Tensor[E4M3] [M,K]，Dispatch 已量化的激活。
│  │  ├─ scales: Tensor[E8M0 | uint8]，共 M*K/32 个元素。
│  │  ├─ route_flags: Tensor[int32] [1]，路由状态。
│  │  ├─ route_metadata: Tensor[int64] [2]，即 [live_rows, valid]。
│  │  └─ enable_quantization_checks: bool，统一接口参数；当前清洗始终执行。
│  ├─ 功能：校验输入位于同一显式 NPU、连续且 dtype/shape 合法，
│  │        调用 prepare_routed_quantized() 清洗数据；不重新量化。
│  │        无效行写零激活和中性 scale，异常编码被替换并产生无效标志。
│  └─ 输出：(data, scales, flags)
│       ├─ data: Tensor[uint8] [M,K]，安全的 E4M3 字节。
│       ├─ scales: Tensor[uint8] [M,K/32]，安全的 E8M0 字节。
│       └─ flags: Tensor[int32] [M]，各行输入有效性标志。
│
└─ finish_full_ffn(output, input_flags, route_flags, route_metadata,
                  validity, *, enable_quantization_checks) -> Tensor | None
                                                         [静态方法]
   ├─ 输入
   │  ├─ output: Tensor[BF16] [M,D]，原生 FFN 输出，原地处理。
   │  ├─ input_flags: Tensor[int32] [M]，输入清洗产生的标志。
   │  ├─ route_flags / route_metadata: 同上，本次路由的状态与有效行摘要。
   │  ├─ validity: Tensor[bool] 标量，当前层或 runner 绑定的状态存储。
   │  └─ enable_quantization_checks: bool，是否执行数值检查与状态归约。
   ├─ 功能：始终清零无效输出行；开启检查时，校验缓冲区及不允许的存储重叠，
   │        检查输入/路由/最终输出状态，清洗非有限输出并写入 validity。
   └─ 输出：开启检查返回 Tensor[int32] 分块检查标志，供捕获资源持有；
            关闭检查返回 None，仅处理输出 padding，不更新 validity。
```

`GS32ExpertWeights` 通过 `self.ops` 的实例执行原生 FFN；`self.io` 默认引用 `_GroupedFullFFNOps` 的静态输入输出方法。`full_ffn()` 内的 `.view(dtype)` 只解释已有字节，输入格式必须由上游保证，不能依靠它转换 E5M2 或 BF16 数据。`prepare_quantized()` 即使关闭数值诊断也会执行安全清洗，`finish_full_ffn()` 不读取原生算子未公开的中间 scale。

## GS32ExpertWeights 内部步骤

### 1. 输入与路由 metadata

`prepare_identity_metadata()` 接受 counts 或 prefix 格式的 `group_list`，返回安全 counts、路由状态及 `[live_rows, valid]` 摘要。

当前要求本 rank 的专家 bank 按本地逻辑编号连续排列，因此该路径不再构造额外的专家行重排。空输入单独返回空的 BF16 输出，按诊断开关检查计数。

### 2. 统一的已量化激活输入

| 来源 | 分发结果 |
| --- | --- |
| AllGather | init-routing 模式 3 输出 E4M3 + K32 E8M0 scale |
| MC2 | Dispatch 模式 4 输出 E4M3 + K32 E8M0 scale |

两条路径都进入 `prepare_quantized()`，完成清洗后调用完整 FFN；当前专家入口要求附带 `dynamic_scale`，已删除 `dynamic_scale is None` 的独立量化分支。详细的量化配置见 [路由接口细节](vq2a8-routing-wiki.md)。

### 3. 调用完整 FFN

`_GroupedFullFFNOps.full_ffn()` 将激活、scale、专家 counts 和权重 bank 传给已注册的 Torch 算子。传入的 `.view()` 是字节视图适配，并非数值重新量化。

| 入参类别 | 主要内容 |
| --- | --- |
| 激活 | E4M3 `x`、E8M0 `x_scale` |
| 专家计数 | 每个本地专家处理的 token 数 `counts` |
| GateUp / Down bank | 分别传入打包权重、辅助表、row scale |
| 精度与激活配置 | Gate/Down 的 W4 bitmap、`swiglu_variant` |

一次算子调用完成 `GateUp → SwiGLU → 中间 MXFP8 量化 → Down`，仅返回 BF16 专家输出，中间 scale 不通过原生接口返回。低层实现位于 [csrc 算子目录](../../vllm-ascend-vq2a8/csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz)，不在本文展开。

### 4. 可选量化诊断与图资源

量化诊断是默认关闭的附加检查，设置 `additional_config.vq2a8.enable_quantization_checks=true` 后启用。专家路径检查可观察的输入、路由状态和最终输出，失败写入布尔标记；原生 FFN 未暴露的中间 scale 不在该接口的检查范围内。`finish_full_ffn()` 始终定义输出 padding，关闭诊断也保留必要的输入清洗。

| 修改文件（相对代码仓库） | 专家侧改动 |
| --- | --- |
| `vllm_ascend/ops/fused_moe/vq2a8_gs32.py` | `_GroupedFullFFNOps.prepare_quantized()` 清洗已量化输入；`finish_full_ffn()` 定义输出 padding 并按开关检查状态；`GS32ExpertWeights` 管理每层标记，未交给 runner 延迟检查时自行检查。`initialize_quantization_validity()` 为各层绑定 runner 提供的状态视图，`check_quantization_validity()` 读取聚合结果。 |
| `vllm_ascend/ops/triton/activation/vq2a8_gs32_routes.py` | 执行设备端输入清洗、输出 padding 和可选数值检查，将检查结果写入设备状态。 |

这里的“检查”用于发现异常并抛错，不评估答案语义，也不修复量化精度。runner 在什么位置重置和消费这些标记，以及 MRV2 怎样随异步输出交付，见[运行时文档](vq2a8-runtime-wiki.md#1-可选量化诊断runner-在交付结果前处理检查结果)。

图捕获时，`capture_owners` 持有本次捕获使用的输入、输出和中间 Tensor；捕获期还会检查路由行容量。普通 eager 的输入和中间对象按当前流的异步生命周期管理。`graph_row_capacity` 是 decode 图捕获容量约束，不是普通 eager prefill 的固定行数上限。

该资源持有逻辑修改于 `vllm_ascend/ops/fused_moe/vq2a8_gs32.py`。运行时对象引用框架 `moe_config`，通过只读属性取得本地容量和是否允许 EP padding；不再保存对应标量副本。调用时的 SwiGLU limit 直接与已加载 `full_ffn_bank["swiglu_limit"]` 比较，防止调用配置与打包结果不一致；bank 的算子配置在加载后保持不变。
