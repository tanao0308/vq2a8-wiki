# VQ2A8 v0.3 dispatch 调用链与 DispatchV3 替换评估

更新时间：2026-11-17。代码范围：`C:\code\vllm-ascend-vq2a8`，分支 `feat/vq2a8_v0.3`，提交 `5acd88f6c`。这里的 v0.3 是 VQ2A8 功能分支版本，底座是 vLLM Ascend v0.30.0。

**当前 VQ2A8 确实绕过了 MC2 分发，但复用了通用 AllGather dispatcher；并非在 GS32 内重新实现了完整的跨卡 dispatch。** 专家计算前看到的操作来自三段：输入收集与路由选择、`npu_moe_init_routing_v2` 本地专家排序、GS32 的路由校验及 K32 MXFP8 激活准备。

**可以评估复用现有 MC2 的 BF16 dispatch/combine，同时保留 GS32 完整 FFN；不能直接把一个算子名换成 DispatchV3。** 这需要一起切换 prepare、token dispatcher、combine、finalize 和图容量。进一步利用 DispatchV3 融合 MXFP8 量化有接口基础，但需验证量化字节、scale 布局和异常值语义。收益应由目标 950 软件栈的实测决定。

## 基线和算子版本的含义

仓库的 [baseline 说明](../vllm-ascend-vq2a8/docs/vq2a8/baseline_batch_throughput.md) 指原始 DeepSeek-V4-Flash-0731 checkpoint：Attention 主矩阵为 MXFP8，routed MoE 为 MXFP4/W4A8；它不是 BF16 基线。说明中标注的代码分支是 `test/vq2a8-perf-20261024`，本地远端引用为 `f49c473bb`。

该基线分支与当前 v0.3 中的 MC2 dispatcher 都在 [token_dispatcher.py:232](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py#L232) 调用：

```python
torch_npu.npu_moe_distribute_dispatch_v2(**kwargs_mc2)
```

Python 的 `_v2` 与 profiler 中的 `MoeDistributeDispatchV3` 不矛盾。Ascend 官方 op-plugin 的 `MoeDistributeDispatchV2KernelOpApi.cpp` 会检测 CANN 接口可用性，再选择 ACLNN V4、V3 或 V2。因此应区分 Python API、ACLNN API 和设备任务名。当前公开源码可解释该映射；基线环境实际加载的 torch_npu/CANN 版本仍以目标机和 trace 为准。[官方桥接源码](https://github.com/Ascend/op-plugin/blob/255eb455f9e569df3a617eb39685d91400400299/op_plugin/ops/opapi/MoeDistributeDispatchV2KernelOpApi.cpp#L279)

基线也不保证每次 forward 都用 DispatchV3：小 batch 可走 MC2，大 token 数可按硬件策略走 AllGather/AlltoAll，启用融合专家时还可走 FUSED_MC2。分析 baseline trace 时需记录 token 数、硬件策略和 `enable_fused_mc2`，不能将某个 decode trace 推广到全部 prefill。

## 代码位置

下表代码链接均指向本地仓库 `C:\code\vllm-ascend-vq2a8`，采用相对于本文的路径，代码行号使用 `#L行号` 格式。基线入口链接指向本地同一接口；基线版本仍以前述分支和提交为准。

| 职责 | 位置与入口 |
| --- | --- |
| GS32 强制选择 AllGather | [ascend_forward_context.py:366](../vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py#L366)，`gs32_ep_uses_allgather`；[408 行](../vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py#L408)，选择优先于一般硬件策略 |
| GS32 只创建 AllGather 通信实现 | [moe_comm_method.py:70](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py#L70)，`setup_moe_comm_method` |
| MoE 模型入口 | [model.py:397](../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py#L397)，`DeepseekV4MoE.forward`；[fused_moe.py:161](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/fused_moe.py#L161)，`AscendMoERunner.forward` |
| prepare 和专家选择 | [routed_experts.py:698](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/routed_experts.py#L698)，`AscendRoutedExperts.forward_impl` |
| AllGather 输入准备 | [prepare_finalize.py:351](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/prepare_finalize.py#L351)，`PrepareAndFinalizeWithAllGather` |
| 当前 token dispatch | [token_dispatcher.py:345](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py#L345)，`TokenDispatcherWithAllGather.token_dispatch` |
| 通用 dispatch 到 MLP 的连接 | [moe_comm_method.py:141](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py#L141)，`MoECommMethod.fused_experts` |
| VQ2A8 量化方案入口 | [vq2a8_gs32.py:209](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py#L209)，`AscendGS32FusedMoEScheme.apply` |
| VQ2A8 MLP 分支 | [moe_mlp.py:37](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_mlp.py#L37)，`apply_moe_mlp` |
| GS32 专家计算前的准备 | [vq2a8_gs32.py:224](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32.py#L224)，`GS32ExpertWeights._apply_full_ffn` |
| 基线 MC2 dispatch | [基线 token_dispatcher.py:232](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py#L232)；[当前同一入口](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py#L232) |
| MC2 prepare 与 finalize | [prepare_finalize.py:231](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/prepare_finalize.py#L231)，`PrepareAndFinalizeWithMC2` |
| 基线专家 GateUp 计算 | [w4a8_mxfp4.py:465](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py#L465)，`apply_gmm1_act_quant`；[547 行](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py#L547)，`apply_gmm1` |

## 类的继承和组合关系

以下关系对应当前 GS32 和原始 DeepSeek V4 FP4 专家的普通执行路径。`<|--` 表示继承，`--持有-->` 表示对象组合或属性引用。

```text
继承关系（父类 <|-- 子类）

MoERunner <|-- AscendMoERunner
RoutedExperts <|-- AscendRoutedExperts
FusedMoERouter <|-- BaseRouter <|-- AscendGroupedTopKRouter
                                      <|-- AscendFusedTopKRouter
AscendMoEScheme <|-- AscendGS32FusedMoEScheme
                <|-- AscendW4A8MXFPDynamicFusedMoEMethod
                       <|-- AscendW4A8MXFPDSDynamicFusedMoEMethod
MoECommMethod <|-- AllGatherCommImpl / MC2CommImpl / AlltoAllCommImpl
              <|-- FusedMC2CommImpl
MoETokenDispatcher <|-- TokenDispatcherWithAllGather
                   <|-- TokenDispatcherWithMC2
                   <|-- TokenDispatcherWithAll2AllV

对象组合和引用关系

AscendMoERunner --持有--> AscendRoutedExperts
AscendRoutedExperts --引用--> router（如 AscendFusedTopKRouter）
                    --持有--> quant_method（AscendFusedMoEMethod 适配器）
AscendFusedMoEMethod --持有--> quant_method / scheme
                               即 GS32 scheme 或原模型 W4A8 scheme

_EXTRA_CTX.moe_comm_method --引用--> 当前 MoECommMethod 实例
AllGatherCommImpl --持有--> PrepareAndFinalizeWithAllGather
                  --持有--> TokenDispatcherWithAllGather
MC2CommImpl       --持有--> PrepareAndFinalizeWithMC2
                  --持有--> TokenDispatcherWithMC2

layer.vq2a8_weights --引用--> GS32ExpertWeights             [仅 VQ2A8]
```

`AscendW4A8MXFPDSDynamicFusedMoEMethod` 是 `AscendW4A8MXFPDynamicFusedMoEMethod` 的子类，继承其 `apply` 和普通 MLP 计算方法。Router 工厂会根据条件选择融合 Router、Grouped Router 或其他路由实现。`_EXTRA_CTX.moe_comm_method` 是 forward 时选择的当前通信实现，并非 scheme 的固定父类或字段。[原模型 scheme](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py#L604) · [Router 工厂](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/router/router_factory.py#L36) · [通信上下文绑定](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/routed_experts.py#L716)

## 两种量化从 Top-K 到专家计算的流程

下图中 `=>` 表示调用或数据流。量化方案由各自的 Config 在模型初始化时选定；通信方法按运行时配置选择。图中的原模型 MC2 分支对应选中了普通 MC2 的情况。

```text
                       初始化阶段：选择量化方案

  quantization=vq2a8                  原始 DeepSeek V4，expert_dtype=fp4
          |                                        |
  AscendVQ2A8Config                    AscendDeepseekV4FP8Config
          |                                        |
  get_scheme_class                     get_scheme_class
  (VQ2A8_GS32, moe)                    (FP8_METHOD, ds_w4a8_moe)
          |                                        |
  AscendGS32FusedMoEScheme             AscendW4A8MXFPDSDynamicFusedMoEMethod
          |                                        |
          +----------- AscendFusedMoEMethod --------+
                       每层适配器持有各自的 scheme


                       每次 forward：共同入口

  DeepseekV4MoE.forward => self.experts(...)
       => AscendMoERunner.forward => _forward_entry(...)
       => 上游 moe_forward / moe_forward_shared custom op
       => AscendMoERunner._forward_impl
       => AscendRoutedExperts.forward_impl
             |
             +=> moe_comm_method.prepare(...)       # 路径由通信策略决定
             |
             +=> self._select_experts(...)
                    => self.router._select_experts(...)
                    => BaseRouter._select_experts(...)
                    => Ascend Router._compute_routing(...)
                    => topk_weights, topk_ids
             |
             +=> self.quant_method.apply(...)
                    => AscendFusedMoEMethod.apply
                            |
                 +----------+----------+
                 |                     |
             VQ2A8 scheme          原模型 W4A8 scheme
                 |                     |
                 +----------+----------+
                            |
                            v
             _EXTRA_CTX.moe_comm_method.fused_experts(...)
                            |
             +--------------+-------------------------------+
             |                                              |
       VQ2A8 当前 GS32 EP                             原模型选择普通 MC2
       AllGatherCommImpl                              MC2CommImpl
             |                                              |
       TokenDispatcherWithAllGather                    TokenDispatcherWithMC2
             |                                              |
       npu_moe_init_routing_v2                        npu_moe_distribute_dispatch_v2
       quant_mode=-1                                  底层依环境可调用 DispatchV3
       BF16 按本地专家排列                             输出专家排列的 token 和 counts
             |                                              |
             +---------------------+------------------------+
                                   |
                            apply_moe_mlp(...)
                                   |
                  +----------------+------------------+
                  |                                   |
             QuantType.VQ2A8                    QuantType.W4A8MXFP
                  |                                   |
       GS32ExpertWeights.apply                 W4A8 scheme MLP 方法
                  |                                   |
       identity metadata 校验                 准备或接收 MXFP8 激活和 scale
       BF16 -> K32 MXFP8 量化                  根据激活条件选择 GMM1 路径
       prepare_device_routes                           |
                  |                                   |
       full_ffn_device                         apply_gmm1_act_quant
       原生完整 FFN 开始专家计算                或 apply_gmm1
```

两条 scheme 的 `apply` 都调用当前通信对象的 `fused_experts`。在普通路径中，该方法先执行 dispatcher，再调用统一的 `apply_moe_mlp`，因此图中的汇合表示复用同一个编排函数，不表示共享同一个通信对象或数据缓冲。 [普通编排](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py#L141) · [MLP 分支](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_mlp.py#L28)

原模型实际也可能选择 AllGather 或 AlltoAll。若选中 `FusedMC2CommImpl`，它覆盖 `fused_experts` 并进入 MegaMoE 或 `dispatch_ffn_combine`，需根据运行时通信类型单独追踪。 [融合入口](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py#L568)

### Top-K 和调用跳转位置

| 步骤 | 代码位置 |
| --- | --- |
| `_forward_entry` 进入 Ascend runner | [fused_moe.py:193](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/fused_moe.py#L193)，经上游 custom op 回调 `_forward_impl` |
| runner 调用 routed experts | [fused_moe.py:529](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/fused_moe.py#L529)，有共享专家的分支；无共享专家见同文件第 510 行 |
| prepare 和 Top-K 入口 | [routed_experts.py:722](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/routed_experts.py#L722)、[routed_experts.py:736](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/routed_experts.py#L736) |
| Router 入口 | [routed_experts.py:647](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/routed_experts.py#L647)，上游 `BaseRouter._select_experts` 再调用子类 `_compute_routing` |
| DeepSeek V4 融合 Top-K | [fused_topk_router.py:205](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/router/fused_topk_router.py#L205)，调用 `moe_gating_top_k_hash`；hash 层可通过 `tid2eid` 查专家 |
| 两种 scheme 汇合 | [VQ2A8 apply](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py#L209) 和 [原模型 W4A8 apply](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py#L205) 都调用当前通信方法的 `fused_experts` |

## 当前 VQ2A8 到专家计算前的调用链

```mermaid
flowchart TD
    A[DeepseekV4MoE.forward] --> B[AscendMoERunner]
    B --> C[AscendRoutedExperts.forward_impl]
    C --> D[AllGather prepare]
    D --> E[Router 生成 topk_ids 和 topk_weights]
    E --> F[VQ2A8 scheme.apply]
    F --> G[MoECommMethod.fused_experts]
    G --> H[AllGather token_dispatch]
    H --> I[npu_moe_init_routing_v2 本地分组]
    I --> J[apply_moe_mlp 的 VQ2A8 分支]
    J --> K[identity route metadata]
    K --> L[K32 MXFP8 激活准备]
    L --> M[prepare_device_routes 和 counts sanitizer]
    M --> N[full_ffn_device]
    N --> O[原生 GateUp 开始专家计算]
```

### 输入准备与专家选择

`AscendRoutedExperts.forward_impl` 先调用当前通信实现的 `prepare`，再执行 `_select_experts`，最后进入量化方案的 `apply`。AllGather 策略下有三个常见情况：

| 拓扑 | prepare 阶段行为 |
| --- | --- |
| TP 多卡、DP1、非 sequence parallel | 保留各 TP rank 已复制的 token；不必先做一次跨卡 hidden-state AllGather |
| TP1、DP 多卡 | 将各 DP engine 的 hidden states 与 router 输入按统一长度 padding 后 AllGather，再由每卡筛选本地专家 |
| MoE sequence parallel | 走 `maybe_all_gather_and_maybe_unpad`，恢复与路由一致的 token 集合 |

DeepSeek V4 hash/vision 路由还依赖 `input_ids`。`AscendFusedTopKRouter._compute_routing` 根据通信类型选择 `all_gather_input_ids` 或 `pad_and_split_input_ids`，它必须与 hidden states 和 router 行一一对应。换通信路径时漏改这一项，会出现专家 ID 对应了错误 token 的问题。[路由实现](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/router/fused_topk_router.py#L141)

### 通用 AllGather dispatcher

`TokenDispatcherWithAllGather.token_dispatch` 的主要工作是：

1. 通过 `expert_map[topk_ids]` 生成本地专家 mask，将非本地路由权重置零。
2. 根据 EP rank 和本地专家数计算 `active_expert_range`。
3. 调用 `DeviceOperator.npu_moe_init_routing`，最终进入 `torch_npu.npu_moe_init_routing_v2`；按专家排列 BF16 token，并生成本地专家计数和 `expanded_row_idx`。
4. 返回 `group_list_type=1`，即每专家 count，以及供后续 unpermute 使用的元数据。

VQ2A8 的 `dispatch_with_quant=False`，因此这里 `quant_mode=-1`，分发结果保持 BF16。注意 init-routing 的 `-1` 与 MC2 dispatch 的非量化值 `0` 属于不同 API 的枚举，不能原样搬用。[量化开关](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/dataclass/moe_quant.py#L72)、[950 设备封装](../vllm-ascend-vq2a8/vllm_ascend/device/device_op.py#L1176)

这段代码已经用了现成的 init-routing 算子。AllGather 名称描述整条通信策略，不能据此认为 `token_dispatch` 函数内部必然另有一次 AllGather。

### GS32 进入原生 FFN 前

`apply_moe_mlp` 要求 VQ2A8 的 `dynamic_scale is None`，并拒绝 EPLB/LoRA，然后调用 `GS32ExpertWeights.apply`。后者接受 BF16 `[R,H]` 和每个**本地逻辑专家槽位**的 count 或 prefix；这些槽位不是全局 256 专家，也不是压紧后的 resident bank 长度。以 256 专家、EP4 为例，每 rank 的逻辑计数长度为 64；稀疏 hash 层的实际驻留专家可能少于 64。[本地编号和 bank 构造](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py#L130)

| 操作 | 实现 | 是否重新做跨卡 dispatch |
| --- | --- | --- |
| `prepare_identity_metadata` | [Python 契约](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32_routes.py#L21) 和 [Triton metadata kernel](../vllm-ascend-vq2a8/vllm_ascend/ops/triton/activation/vq2a8_gs32_routes.py#L112)；验证计数、bank 顺序、非驻留槽位为零，输出 resident counts 和 live-row summary | 否，也不再构造 token gather/inverse |
| `prepare_unchecked` → `prepare_activation` | [Triton 激活准备](../vllm-ascend-vq2a8/vllm_ascend/ops/triton/activation/vq2a8_gs32.py#L15)；K32、BF16 舍入、E4M3 FP8 字节、E8M0 scale、有限性标记 | 否，是专家输入格式转换 |
| `prepare_device_routes` | [Torch bridge](../vllm-ascend-vq2a8/csrc/vq2a8_gs32_stage/torch_binding.cpp#L358) 调用 [counts sanitizer](../vllm-ascend-vq2a8/vllm_ascend/ops/triton/activation/vq2a8_gs32_counts.py#L41)，持有安全 counts 和状态 | 否，是原生 ABI 的设备元数据准备 |
| `device_routes_status` | 导出路由有效性状态副本 | 否 |
| `full_ffn_device` | [Torch bridge 的 FullFFNDevice](../vllm-ascend-vq2a8/csrc/vq2a8_gs32_stage/torch_binding.cpp#L523) 提交 ABI v4 完整 FFN | 这里开始 GateUp 专家计算 |

常规非空 resident bank 的 GS32 前处理包含三个明确的 Triton launch：identity metadata、activation preparation、counts sanitizer；另有状态复制等操作。上游 expert-map 索引、比较、乘法、cast 也可能成为独立任务。实际设备任务数依赖后端与图模式，不能直接按 Python 行数计数。

`full_ffn_device` 后的 `finish_full_ffn` 与 validity reduction 属于专家计算后的校验和 padding 清理，不应算进“专家计算前 dispatch”耗时。当前原生入口见 [mixed_w2w4_moe_ffn_aic.cce:53](../vllm-ascend-vq2a8/csrc/mixed_w2w4_moe_ffn/mixed_w2w4_moe_ffn_aic.cce#L53)。

## 为什么固定使用 AllGather

有两道明确限制：`select_moe_comm_method` 优先把 GS32 EP 选为 `ALLGATHER`；`setup_moe_comm_method` 对 GS32 只创建 `AllGatherCommImpl`，不初始化 MC2 communicator 或融合缓冲。因此单改 selector 会找不到已构造的 MC2 实现。相关行为还被 [EP 通信单测](../vllm-ascend-vq2a8/tests/ut/quantization/test_vq2a8_gs32_ep_comm.py) 固定。

当前路径让每个 rank 处理本地完整专家，用本地 init-routing 得到与 resident bank 顺序一致的有效前缀，接入独立原生 FFN 比较直接。代码注释将 MC2/AlltoAll 的 token 分区和 native weight ABI 一并列为差异，但需要分开理解：

- **普通 `MC2CommImpl`** 通过 `MoECommMethod.fused_experts` 先 dispatch、再调用统一 `apply_moe_mlp`。它没有直接消费 GS32 权重；从架构看可以接入现有 VQ2A8 分支，主要适配对象是 token 分区及元数据。
- **`FusedMC2CommImpl`、MegaMoE、`dispatch_ffn_combine`** 直接消费特定权重与融合计算契约。它们不能因为通信也叫 MC2 就直接接受 GS32 混合 W2/W4 bank。

因此，“完整专家 EP”本身并不构成禁止 DispatchV3 的理由；“基线融合 FFN 不支持 GS32 权重”也不能推出“独立 DispatchV3 不支持 GS32”。[普通 MC2 类](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py#L244)、[融合 MC2 分支](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/moe_comm_method.py#L579)

另外，`moe_quant.py` 的注释仍以 expert-specific permutations 解释 BF16 dispatch；当前 source-v3 已明确拒绝 `.perm`，生产激活按自然输入列顺序执行。替换分析应依据当前实现，不能沿用旧 perm 前提。[当前格式契约](../vllm-ascend-vq2a8/docs/vq2a8/vq2a8_gs32.md)

## 基线 MC2 到专家计算前的调用链

以下针对实际选择了普通 MC2 的 forward：

```text
DeepseekV4MoE.forward
  → AscendMoERunner → AscendRoutedExperts.forward_impl
  → MC2CommImpl.prepare
    → PrepareAndFinalizeWithMC2.prepare
      padding / active mask / 按 TP rank 切分 token
  → router 生成当前 rank 的 topk_ids、topk_weights
    hash 路由同步 pad/split input_ids
  → 基线 MoE quant_method.apply
  → MoECommMethod.fused_experts
  → TokenDispatcherWithMC2.get_dispatch_mc2_kwargs
  → torch_npu.npu_moe_distribute_dispatch_v2
    → op-plugin → 当前安装栈对应的 ACLNN DispatchV3 等接口
  → MoETokenDispatchOutput
    expand_x / dynamic_scale / expert_token_nums / combine metadata
  → build_mlp_compute_input → apply_moe_mlp
  → 基线 quant_method.apply_gmm1_act_quant 或 apply_gmm1
    开始 GateUp 专家计算
```

基线 W4A8MXFP 等方案可令 `dispatch_with_quant=True`，950 分支可使用 `quant_mode=4` 与 FP8 输出，把初次激活量化放进 dispatch。VQ2A8 当前则走 BF16 分发后单独量化，这也是两种 profile 在专家前任务数量不同的原因之一。具体 baseline 配置是否启用了这一能力，应核对 trace 和实际入参。

## 替换方案与可行性

### 方案 A 使用 BF16 MC2 dispatch 和 combine

这是建议优先验证的方案。保留 GS32 的 `apply`、量化、路由有效性和 native FFN，复用普通 MC2 的 prepare/dispatch/combine/finalize。输入 BF16，dispatch `quant_mode=0`，不设置 FP8 `y_dtype`，VQ2A8 MLP 继续接收 `dynamic_scale=None`。

官方接口返回按本地专家组织的 `expand_x` 和长度为 `local_expert_num` 的专家计数，并支持 count/prefix 两种表示。从接口看，它们具备接入 GS32 的基础；需要在目标栈验证专家主序、有效前缀及 padding。**同一专家内部的 token 行可以换序，但 FFN 输出必须维持 dispatch 输出的行序，供配套 combine 还原。** [官方接口说明](https://github.com/Ascend/op-plugin/blob/255eb455f9e569df3a617eb39685d91400400299/docs/zh/custom_APIs/torch_npu/torch_npu-npu_moe_distribute_dispatch_v2.md)

| 改动点 | 具体要求 |
| --- | --- |
| 通信选择与构造 | 同时调整 GS32 强制 AllGather 和只构造 AllGather 的限制；保留 EP1 和超出能力范围的回退 |
| 输入分区 | TP 复制 token 先分配给不同 sender；DP 输入只发送各 engine 自己的行；替换原 AllGather prepare，避免全量收集后又重复发送 |
| 非量化 scale | 在确认 BF16 非量化模式后，将传入 GS32 MLP 的 `dynamic_scale` 显式归一为 `None`；当前 MC2 原样转交返回值，而 op-plugin 即便不量化也可能分配一个没有有效量化语义的 scale Tensor，不能仅检查它是否非空 |
| hash token IDs | 与 hidden states、router 输入使用完全一致的 padding、切分和 active mask |
| 专家 counts | GS32 本地逻辑槽位顺序与长度保持不变；普通 MC2 默认 prefix 类型为 0，GS32 已接受 0/1，不必为“改用 MC2”额外做一次 cumsum/diff |
| 稀疏专家与空 rank | 不压缩全局专家 ID 空间；缺席的本地逻辑专家必须零计数；没有 resident tensor 的 rank 仍参与 collective |
| combine | 成对使用 MC2 combine，直接保留并传回 assist info、recv counts 等内部元数据；不能把它们当作旧 `expanded_row_idx` |
| 输出归约 | 一起切换 finalize 与 runner 对“结果是否已归约”的判断，保证路由输出和共享专家仅各自归约一次 |
| 图容量和缓冲 | 按 MC2 实际返回的容量 A 重算 routed rows、workspace 与 graph bucket，不沿用只有活跃行的估计 |

这会替换通信和 init-routing 部分，却仍保留 GS32 的 metadata、激活准备与 sanitizer。因此“成功接上 DispatchV3”不会自动消除专家前的全部小算子。

### 方案 B 让 dispatch 同时输出 MXFP8

官方当前 950 接口有 `quant_mode=4`，支持 E4M3 MXFP8，dynamic scale 为 E8M0，二维 shape 为 `[A, ceil(H/32)]`；GS32 当前输出为 FP8 字节 `[R,H]` 与 uint8 E8M0 `[R,H/32]`。两者有适配基础，不能用“K32 不兼容”直接否定。[官方量化模式说明](https://github.com/Ascend/op-plugin/blob/255eb455f9e569df3a617eb39685d91400400299/docs/zh/custom_APIs/torch_npu/torch_npu-npu_moe_distribute_dispatch_v2.md#L603)

但这需要新增接收已量化输入的 GS32 入口：目前 `apply_moe_mlp` 拒绝非空 dynamic scale，`GS32ExpertWeights.apply` 也强制 BF16，直接改 `dispatch_with_quant` 会失败。应先验证：

1. FP8 数据和 scale 的字节及 stride，尤其二维 E8M0 与某些后端 `[R,H/64,2]` 视图之间的对应关系；不能只看 dtype 名称。
2. 与 `_quantize_groups` 相同的 BF16 舍入、E8M0 指数阈值、饱和和零输入编码；同时对照 GateUp 与整层结果。
3. 非有限有效值能否继续触发 deferred validity，padding 是否被安全忽略；不能因少了一个量化 kernel 就丢掉错误检测。
4. 有效行仍按专家连续，counts 能转换为 resident bank 路由；图回放在 batch 变大、变小及空 rank 后不读取旧尾部。

其中第 1 至 3 项尚无本仓库针对 DispatchV3 的等价性验收。方案 B 应在方案 A 的通信语义验证通过后单独评估。

### 方案 C 优先收敛当前 GS32 前处理

若 profile 显示开销主要来自 GS32 metadata 和状态处理，可以保留 AllGather 策略，评估将 identity metadata 和 native counts sanitizer 的重复检查合并，或让 init-routing/量化适配直接产出原生路由结构。合并时保留现有 `prepare_device_routes` 对独立外部调用的校验以及图生命周期所有权。这项优化与采用 MC2 相互独立，也可能更直接减少当前关注的小 kernel。

## decode 和 prefill 的限制

公开接口的 950DT 文档给出每 sender `0 < BS <= 512`、`1024 <= H <= 8192`，EP size 至少为 2；`fullmesh_v2` 对不等长 batch 和 active mask 另有限制。具体 CANN 9.2 安装栈是否扩展这些能力，需要用安装版本头文件、实现和测试确认，不能把公开 master 的约束视为所有版本通用。[官方约束](https://github.com/Ascend/op-plugin/blob/255eb455f9e569df3a617eb39685d91400400299/docs/zh/custom_APIs/torch_npu/torch_npu-npu_moe_distribute_dispatch_v2.md#L529)

因此可先做 **decode 使用 MC2，prefill 保留 AllGather** 的策略，之后再按实际支持范围扩展。现有基准命令中 TP4 prefill token 预算为 8192，若一次均分给四个 sender，单 sender 可达 2048；DP4 每 engine 预算也是 2048，都不能假设一发 DispatchV3 即可覆盖。分块还必须保持所有 rank 的 collective 次数一致，并处理无活跃 token 的 sender。

容量也需要特别注意：普通专家、无共享专家卡时，MC2 的保守输出容量满足 `A >= global_bs * min(local_expert_num, top_k)`；均匀 batch 时 `global_bs` 可对应 `BS * ep_size`。TP4、原全局 B64、top-k=6 时，如果 prepare 只切为每 sender 16 行且 `global_bs` 等效 64，A 可为 384；若图 padding 或 communicator 预留将每 sender 提至 64，A 可升为 1536。必须读取真实输出 shape 再设置 GS32 graph capacity，不能把示例中的 384 当作固定保证。[容量定义](https://github.com/Ascend/op-plugin/blob/255eb455f9e569df3a617eb39685d91400400299/docs/zh/custom_APIs/torch_npu/torch_npu-npu_moe_distribute_dispatch_v2.md#L543)

性能上，EP4、top-k=6 不属于“EP 数显著大于专家扇出”的配置；当前 TP 复制输入路径也没有必然发生的 hidden-state AllGather。新增 BF16 稀疏分发是否优于现有策略，必须连同 combine、输出归约、router 重复计算和通信 buffer 一起测量。

## 验证顺序和性能口径

| 阶段 | 验证内容 | 通过标准 |
| --- | --- | --- |
| 目标栈确认 | torch/torch_npu/CANN 版本、op-plugin 对应版本、设备型号、实际 ACLNN 名称、通信算法 | 能解释 baseline trace 中 V3 的来源，并确定支持的 BS/H/top-k 和 communicator |
| 独立 transport | EP2/4/8，带唯一 token 标记，专家热点、稀疏本地 bank、空 rank、DP 不等长 | 每条路由恰好计算一次；MC2 dispatch → identity FFN → combine 与参考加权结果一致 |
| GS32 接入 | BF16 MC2 → 原 GS32 FFN，先 eager 再 decode graph | 与 AllGather 对照，count/prefix 都通过；FP8 准备字节、输出数值及 validity 符合原契约 |
| 图和 padding | bucket 切换、同图大 batch 后小 batch、NaN/Inf 尾部、hash input_ids、DP 空闲 engine | 无旧数据污染、无重复发送或归约、无 collective 次数不一致 |
| 性能 | 相同模型、token 预算、KV、图桶、并行拓扑和请求负载 | 分开记录专家前总时延、dispatch/combine、FFN、kernel 数、峰值显存以及整模 TTFT/TPOT/吞吐 |
| 量化融合 | 方案 B 的量化阈值、字节布局、非有限值与整模结果 | 量化及错误检测等价后，再判断是否值得替换独立 activation preparation |

现有回归入口包括 [test_vq2a8_gs32_ep_comm.py](../vllm-ascend-vq2a8/tests/ut/quantization/test_vq2a8_gs32_ep_comm.py)、[test_vq2a8_gs32_dp_comm.py](../vllm-ascend-vq2a8/tests/ut/quantization/test_vq2a8_gs32_dp_comm.py)、[test_vq2a8_full_ffn_runtime.py](../vllm-ascend-vq2a8/tests/ut/quantization/test_vq2a8_full_ffn_runtime.py)，以及 [test_vq2a8_gs32_ep_routes.py](../vllm-ascend-vq2a8/tests/e2e/nightly/test_vq2a8_gs32_ep_routes.py)、[test_vq2a8_gs32_full_graph.py](../vllm-ascend-vq2a8/tests/e2e/nightly/test_vq2a8_gs32_full_graph.py) 和 [test_vq2a8_gs32_dp.py](../vllm-ascend-vq2a8/tests/e2e/nightly/test_vq2a8_gs32_dp.py)。目前它们验证的是现有 AllGather/GS32 路径，不能作为 MC2 替换已可用的证明。

本次结论来自固定提交的静态调用链及官方接口源码；尚未在目标 NPU 上实现或运行替换，也未将 kernel 数减少等同于吞吐提高。
