# VQ2A8 路由数据与量化接口细节

[模块汇总](../vq2a8-module-summary-wiki.md#2-路由接入) · [分支总览](../vq2a8-wiki.md)

整体调用顺序和 AllGather / MC2 接入流程统一见模块汇总。本文保留类关系、参数语义及量化接口约定；代码细节以 `vllm-ascend-vq2a8` 的 `d9da7cf1a` 为参照，与汇总中的历史快照存在版本差异。

## 通信选择与修改文件

GS32 EP 以 AllGather 为回退路径。满足硬件、并行配置、非 draft 等条件且 `0 < num_tokens <= mc2_tokens_capacity` 时选择 MC2；token 容量不再额外用 `max_num_seqs` 截断。各 rank 根据框架协调后的 token 规模做一致选择。该选择发生在路由通信准备阶段。

| 修改文件（相对代码仓库） | 路由侧改动 |
| --- | --- |
| `vllm_ascend/ascend_forward_context.py` | `is_gs32_ep_enabled()`、`gs32_mc2_enabled()` 和 `select_moe_comm_method()` 判断 GS32 通信路径及 MC2 容量。 |
| `vllm_ascend/ops/fused_moe/moe_comm_method.py` | 编排 Dispatch、专家计算与 Combine，传递量化类型、scale 和 padding 能力。 |
| `vllm_ascend/ops/fused_moe/token_dispatcher.py` | GS32 的 MC2/AllGather 融合量化分支、scale 传递及 BF16 Combine 特判。 |
| `vllm_ascend/ops/fused_moe/dataclass/moe_quant.py` | 定义量化参数与通用 `dispatch_with_quant` 判定；VQ2A8 使用 dispatcher 的专属分支。 |

## 路由类关系与职责

```text
继承关系：子类列在基类下面；持有关系：用 --> 表示。

功能：编排 MoE 通信与专家计算，统一 prepare → dispatch → FFN → combine → finalize 流程。
MoECommMethod (ABC)                                  [moe_comm_method.py]
│  moe_config: FusedMoEConfig
│  token_dispatcher: MoETokenDispatcher               --> 下方三个实现之一
│  prepare_finalize: PrepareAndFinalize               --> 通信前后处理对象
│  prepare()/finalize()                               委托前后处理对象
│  fused_experts(input, quant_method)                 编排 dispatch → MLP → combine
│
├─ AllGatherCommImpl
│    ├─ token_dispatcher --> TokenDispatcherWithAllGather
│    └─ prepare_finalize --> PrepareAndFinalizeWithAllGather
│                          通信准备阶段按并行配置 gather，结束阶段归约/恢复
├─ MC2CommImpl
│    ├─ token_dispatcher --> TokenDispatcherWithMC2
│    └─ prepare_finalize --> PrepareAndFinalizeWithMC2
│                          准备 TP/DP 对齐的输入、有效 token mask，结束时恢复
├─ AlltoAllCommImpl
│    ├─ token_dispatcher --> TokenDispatcherWithAll2AllV
│    └─ prepare_finalize --> PrepareAndFinalizeWithAll2All
└─ FusedMC2CommImpl
     ├─ token_dispatcher --> TokenDispatcherWithMC2
     └─ 重写 fused_experts()，走融合 dispatch/FFN/combine 或 MegaMoE
        GS32 当前不选择该实现；不要与分阶段执行的 MC2CommImpl 混淆

功能：按专家路由分发 token，并利用分发时保存的元数据恢复顺序、加权合并专家结果。
MoETokenDispatcher (ABC, Generic[TMoECombineMetadata]) [token_dispatcher.py]
│  top_k / num_experts: int
│  ep_rank / ep_size: property                        从当前 EP group 取得
│  token_dispatch(MoETokenDispatchInput)
│      -> MoETokenDispatchOutput[TMoECombineMetadata]
│  token_combine(Tensor, TMoECombineMetadata, bias=None)
│      -> Tensor                                     恢复 token 顺序并合并 TopK 结果
│
├─ TokenDispatcherWithAllGather
│    ├─ num_experts_local: int                        本 rank 专家范围
│    ├─ token_dispatch()                             本地专家分组、保存行映射
│    ├─ token_combine()                              unpermute + 路由加权
│    └─ TMoECombineMetadata = MoEAllGatherCombineMetadata
├─ TokenDispatcherWithMC2
│    ├─ ep_world_size / ep_rank_id / global_bs         通信规模、rank、容量参数
│    ├─ get_dispatch_mc2_kwargs()                     含 GS32 quant_mode=4 特判
│    ├─ token_dispatch()                             distribute_dispatch_v2
│    ├─ get_combine_mc_kwargs()                       含 GS32 BF16 combine 特判
│    ├─ token_combine()                              distribute_combine_v2
│    └─ TMoECombineMetadata = MoEMC2CombineMetadata
└─ TokenDispatcherWithAll2AllV
     ├─ num_local_experts / local_expert_indices      本地连续专家集合
     ├─ token_dispatch()                             重排 → AllToAll → 本地专家分组
     ├─ token_combine()                              逆重排 → AllToAll → 加权恢复
     └─ TMoECombineMetadata = MoEAllToAllCombineMetadata
        框架公共实现；当前 GS32 通信选择不进入此分支
```

## Dispatch 量化与专家输入约定

`quant_mode` 决定激活如何量化，`y_dtype` 指定量化后的数据类型，二者组合须受底层支持。**当前 VQ 专家完整 FFN 要求 E4M3 激活 + K32 分组 E8M0 scale，无论权重采用 VQ2 还是 MXFP4，最终都输出 BF16。** 因此 MC2 Dispatch 固定使用：

```python
quant_mode = 4                       # MXFP：每 32 个激活共享一个 E8M0 scale
y_dtype = torch.float8_e4m3fn          # 激活采用 FP8 E4M3
```

它在一次调用中完成 hidden_states 量化和分发，减少独立量化调用与通信数据量。当前默认输入 BF16；FP16 使用同一配置也输出相同类型，但数值不保证相同。已有 FP8 输入不能直接视为透传：当前分支传 `scales=None`，未适配原 scale 的传递。

AllGather 接收 BF16，在 `npu_moe_init_routing()` 中通过 VQ 专属的 `quant_mode=3` 融合分组与 MXFP8 量化，并返回 scale；该编号与 MC2 Dispatch 的模式 4 分属不同接口。两条路径均向专家传递 E4M3 激活及 K32 E8M0 scale。`_GroupedFullFFNOps.full_ffn()` 将激活按 E4M3 视图、scale 按 E8M0 视图及 `[M,K/64,2]` 布局传入。**`view(dtype)` 不做数值转换，不能只把 `y_dtype` 改成 E5M2。**

其他 Dispatch 模式仅作对照，支持范围取决于硬件和 CANN/torch_npu 版本；这些编号不能套用于 Combine 或 `npu_moe_init_routing()`。

| `quant_mode` | 量化方式 |
| --- | --- |
| `0` | 不量化；已有量化数据须按接口约定携带 scale |
| `1` | 静态量化，使用预设系数，不一定只有一个 scale |
| `2` | Per-token 动态量化 |
| `3` | K128 分组动态量化，FP32 scale |
| `4` | K32 MXFP 量化，E8M0 scale，当前 VQ 使用 |
| `5` | K32 MXFP8 clip 量化，较新版本支持 |

VQ MC2 返回 count（`expert_token_nums_type=1`、`group_list_type=1`）；`global_bs=0` 时以 `x_active_mask=mc2_mask` 标记有效 token。

参考：[Dispatch V2 接口](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_moe_distribute_dispatch_v2.md#quant_mode相关约束)、[专家算子包装](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32.py)、[专家计算细节](vq2a8-expert-compute-wiki.md)。

## Combine 通信量化、类型与精度边界

Combine 的实际参数叫 `comm_quant_mode`；本地代码的局部变量虽然叫 `quant_mode`，最终通过 `stage3_kwargs["comm_quant_mode"]` 传入。它控制专家结果回传时的内部通信量化，与 Dispatch 为专家计算生成低精度激活的作用不同，编号也不能混用。

`npu_moe_distribute_combine_v2` 的输入 `expand_x` 支持 BF16、FP16，输出 dtype 与输入一致，**不能直接输入 INT8/FP8**。已有量化结果需使用对应 scale 反量化后传入，修改模式或 Tensor 视图不能代替反量化。Dispatch 的 `dynamic_scale` 描述 FFN 输入，不能用于解释 FFN 输出。

| `comm_quant_mode` | 通信内部处理 | 接口输入 → 输出 |
| --- | --- | --- |
| `0` | 不量化 | BF16 → BF16；FP16 → FP16 |
| `2` | INT8 通信量化 | 同上 |
| `3` | MXFP8 E5M2 通信量化 | 同上 |
| `4` | MXFP8 E4M3 通信量化 | 同上 |

官方文档中模式 3、4 列于 Ascend 950 支持范围；A2/A3 列出 0、2，模式 2 另有通信配置约束。实际可用范围以安装版本为准。

`get_combine_mc_kwargs()` 的选择优先级为：VQ2A8 固定 0 → 非零 `combine_quant_mode` 配置 → 非 None 的 `comm_quant_mode` 配置 → W8A8MXFP 默认 4 → 其他默认 0。**VQ 的模式 0 是当前实现选择，不是 BF16 输入只能使用模式 0**；若启用量化回传，还需适配配置检查并验证精度和性能。

当前 VQ 以 BF16 回传，**不增加通信量化误差，但不代表全流程无损**：权重量化和 MXFP8 激活量化已有误差，专家计算及 Combine 的 TopK 加权求和也可能有舍入误差。`expert_scales=topk_weights.float()` 是合并使用的路由权重，不是激活量化系数。

接口依据：[Ascend 官方 Combine V2 说明](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_moe_distribute_combine_v2.md)。

Combine 复用本次 Dispatch 保存的辅助映射和接收计数，将 `ep_recv_counts` 作为 `ep_send_counts` 原路回传；这些元数据用于恢复路由，不是激活量化 scale。

## AllGather 的分组范围与 padding

[TokenDispatcherWithAllGather](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py) 根据 `expert_map` 屏蔽非本地专家的路由权重，并根据 EP rank 和本地专家数确定 `active_expert_range`。`npu_moe_init_routing()` 输出分组 token、`expanded_row_idx` 和专家 count，count 随后转换为 int64；Combine 使用保存的行索引和路由权重调用 unpermute。

VQ2A8 不在通用 `dispatch_with_quant` 集合中，但 AllGather 仍通过 `is_vq2a8` 专属分支设置 `quant_mode=3` 并返回 `dynamic_scale`；MC2 则通过自身特判设置 Dispatch 模式 4。不能从通用 `with_quant=False` 推断 VQ 不量化。属性定义见 [moe_quant.py](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/dataclass/moe_quant.py)。

Dispatch 是否清零未使用行取决于本次调用的 `mlp_ignores_dispatch_padding`，而不是 dispatcher 的永久状态，因为 target 和 draft 可能共享 dispatcher。只有下游声明能够跳过无效输入行并定义输出 padding 时，才跳过此清零；普通路径对 FP8 使用字节视图处理，避免标量 masked-fill 的 dtype 限制。

## Dispatch 与专家计算的接口边界

`prepare_identity_metadata()` 在 Dispatch 完成后、专家 FFN 之前执行，消费已有分组信息，并非重新选择专家。它依赖本地完整专家 bank 按逻辑顺序排列，生成安全 counts、路由状态和有效行摘要，因此不需要额外构造行 gather/inverse。输入与输出契约见 [专家计算细节](vq2a8-expert-compute-wiki.md)。

修改文件为 `vllm_ascend/ops/fused_moe/vq2a8_gs32_routes.py`（Python 接口、形状和类型约束）及 `vllm_ascend/ops/triton/activation/vq2a8_gs32_routes.py`（设备端 counts、有效行和状态计算）。数值诊断受 `enable_quantization_checks` 控制，元数据构造和安全输入准备仍是计算路径的一部分。
