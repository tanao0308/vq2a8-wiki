# VQ2A8 路由数据与 Dispatch 参数细节

[模块汇总](../vq2a8-module-summary-wiki.md) · [分支总览](../vq2a8-wiki.md)

路由完整调用图、通信选择及 Scheme 接入统一见模块汇总。本文保留 Router 输出含义、Dispatch 参数差异和合并元数据约束；以下细节对照原文的 `c301affb4`，量化诊断及 padding 的后续版本行为需结合汇总中的版本说明阅读。

## Router 输出与专家计数

外部 router 分支先计算 `router_logits`；内部 router 分支将 router 输入传给专家模块。`_select_experts()` 返回的 `topk_ids` 是每个 token 的专家编号，`topk_weights` 是相应专家结果的路由权重；正常选择由模型 router 承担，profiling 的模拟专家选择另有适配。代码见 [routed_experts.py](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/routed_experts.py)。

`group_list` 是分发后的专家计数或前缀计数，须与 `group_list_type` 一起解释；它不是 `topk_weights`。当前两条 GS32 Dispatch 路径返回 count 模式，即 `group_list_type=1`。后续路由 metadata 接口也接受 prefix 格式，但不代表当前 Dispatch 正在使用该格式。

## MC2 参数与返回值

[TokenDispatcherWithMC2](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py) 在 `get_dispatch_mc2_kwargs()` 中单独处理 VQ2A8：`quant_mode=4`，`_get_expert_token_nums_type()` 返回 count；硬件支持扩展参数时传入 `y_dtype=E4M3`。专家总数根据 `expert_map` 和冗余专家数量确定；当 `global_bs=0` 时还传入 `x_active_mask`。

`npu_moe_distribute_dispatch_v2()` 返回的 `expand_x`、`dynamic_scale` 和 `expert_token_nums` 分别进入 Dispatch 输出的激活、scale 和计数字段。`ep_recv_counts`、`tp_recv_counts`、`assist_info_for_combine`、`expand_scales` 与 TopK 信息保存在 `MoEMC2CombineMetadata`，供后续合并使用。

Combine 参数构造对 VQ2A8 优先设置 `quant_mode=0`，因为 FFN 返回 BF16；该特判优先于通用通信量化配置。VQ2A8 路径还按接口要求准备 `tp_recv_counts` 占位张量，必要的 TP 参数由硬件能力分支补充。

## AllGather 的分组范围与 padding

[TokenDispatcherWithAllGather](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py) 根据 `expert_map` 屏蔽非本地专家的路由权重，并根据 EP rank 和本地专家数确定 `active_expert_range`。`npu_moe_init_routing()` 输出分组 token、`expanded_row_idx` 和专家 count，count 随后转换为 int64；Combine 使用保存的行索引和路由权重调用 unpermute。

VQ2A8 不在通用 `dispatch_with_quant` 集合中，因此 AllGather 的 `with_quant=False`、`quant_mode=-1`，返回的 `dynamic_scale=None`；MC2 的融合量化由其独立特判决定，不能从此属性推断 MC2 行为。属性定义见 [moe_quant.py](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/dataclass/moe_quant.py)。

Dispatch 是否清零未使用行取决于本次调用的 `mlp_ignores_dispatch_padding`，而不是 dispatcher 的永久状态，因为 target 和 draft 可能共享 dispatcher。只有下游声明能够跳过无效输入行并定义输出 padding 时，才跳过此清零；普通路径对 FP8 使用字节视图处理，避免标量 masked-fill 的 dtype 限制。

## Dispatch 与专家计算的接口边界

`prepare_identity_metadata()` 在 Dispatch 完成后、专家 FFN 之前执行，消费已有分组信息，并非重新选择专家。它依赖本地完整专家 bank 按逻辑顺序排列，生成安全 counts、路由状态和有效行摘要，因此不需要额外构造行 gather/inverse。输入与输出契约见 [专家计算细节](vq2a8-expert-compute-wiki.md)。
