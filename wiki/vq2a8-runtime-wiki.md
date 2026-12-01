# VQ2A8 运行时条件与验证边界

[模块汇总](../vq2a8-module-summary-wiki.md) · [分支总览](../vq2a8-wiki.md)

启动到请求的完整流程、平台注册与运行配置快照、NPUModelRunner 的关键属性和方法统一见模块汇总。本文保留各运行组合的约束、状态交付细节、内存计算和验证范围。

本文按总览的统计范围整理：官方 vLLM-Ascend v0.30.0 基线 `0c002b4b44cd2e7e12a094e6f778b62ed793afba` → VQ 快照 `166a61cd15eeac6e433decbc17857a8e3a008069`。覆盖总览“运行时接入”类别的 **15 个文件**，并说明相关配置、通信及算子侧的连接点。统计按文件主要职责划分，不表示这些文件所有修改均为 VQ 专用。

**版本提示**：原专题编写时本地检出为 `c301affb4`，尚无 `166a61cd1` 的 MRV2 异步有效性检查提交；此处保留该快照的机制说明，当前版本的诊断开关见模块汇总。阅读差异可用 `git show 166a61cd1:vllm_ascend/worker/v2/quantization_validity.py`。

## 运行组合与资源约束

### 1. EP 放置与并行边界

[vq2a8_gs32_ep.py](../../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_ep.py) 的 `gs32_expert_placement()` 根据 EP rank 将全局专家分配到连续本地范围，保存 `global_ids`、`local_ids`、起始编号和数量。每张卡持有自己负责的**完整专家**，不是对单个专家矩阵做 TP 分片。

配置校验支持单卡和指定的 TP-EP / 单节点 MRV2 DP-EP 组合，并约束 PP、prefill/decode context parallel、EPLB、LoRA、offload/sleep 等。具体合法范围以 `validate_vq2a8_config()` 及其调用为准。DP 模式下每个 engine 的 `max_num_seqs` / token budget 分别计数；空闲 rank 仍需遵守集合通信的参与规则。

通信类型在 [ascend_forward_context.py](../../vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py) 中选择：符合 GS32 EP 的 MC2 条件及本轮容量时使用 MC2，其余使用 AllGather；详细 dispatch / combine 数据流见[路由文档](vq2a8-routing-wiki.md)。该文件属于总览的“输入输出与路由适配”，不重复计入 15 个运行时文件。

### 2. 两种 runner 的 validity 状态

框架在加载模型后通过 `initialize_quantization_validity()` 为每个 GS32 层绑定独立布尔视图；每次执行前重置，专家输入准备、路由和输出检查写入状态。聚合状态的作用是**发现异常并阻止错误输出被正常交付**，不是修正模型精度。

- [MRV1 model_runner_v1.py](../../vllm-ascend-vq2a8/vllm_ascend/worker/model_runner_v1.py)：初始化和重置状态；普通生成尽量先提交 LM Head，再在采样前同步检查。eager、profile 等没有相应采样所有者的路径在适当位置同步检查，图捕获期间只记录设备写入。
- [MRV2 model_runner.py](../../vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py)：`load_model()` 后绑定状态；`execute_model()` 处理上一轮 pending、清零并在有前向时标记 pending；前向异常时清除不完整的执行状态。
- [aclgraph_utils.py](../../vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py)：`ModelWithContext` 获取 runner，在非捕获的 warmup 重置和检查 validity；实际捕获仅记录设备端操作。
- 算子侧连接：[ops/fused_moe/vq2a8_gs32.py](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32.py) 的 `initialize_quantization_validity()`、`check_quantization_validity()` 和每层 `validity_buffer`。此文件按主要职责计入“专家计算调用适配”。

同步检查中的 `bool(validity.all())` 需要 CPU 读取 NPU 标量，可能等待设备执行完成。dummy/profile、无法交由采样消费的路径，以及未启用异步检查的路径仍使用同步处理。

### 3. MRV2 原生异步输出中的有效性检查（快照 166a61cd1）

新增文件 `vllm_ascend/worker/v2/quantization_validity.py` 定义 `QuantizationValidityState` 和 `AsyncQuantizationValidity`。原记录使用文首 `git show` 查看该快照，避免将版本差异混入机制描述。

```text
execute_model() 完成提交 → validity pending
  ↓
sample_tokens()：创建逐 step 快照，TP 汇总失败状态
  ├─ 在 output_copy_stream 排队异步拷贝到固定内存
  ├─ 清除 pending，状态所有权转交快照
  └─ 包装上游原生 AsyncModelRunnerOutput
  ↓
get_output()：等待原生输出的 copy event
  ├─ 检查已完成的状态拷贝；失败则设置共享 Event 并抛错
  └─ 成功才交付输出
```

启用边界：存在 GS32 validity、生成模型且 DP=1；GS32 配置已约束 PP=1。是否启用 vLLM 异步调度不是这里的开关。DP 多实例、pooling、dummy/profile 等保留相应同步回退；非异步输出回退会显式等待拷贝流。失败标志是 Python `threading.Event`，一旦设置，后续已排队输出和新提交会在检查处被拒绝。

此机制复用原生输出等待点，不代表所有路径零同步；快照归约、拷贝、异常传播和设备并行性能仍需目标 NPU 验证。

### 4. fresh-prefill 预热

[worker.py](../../vllm-ascend-vq2a8/vllm_ascend/worker/worker.py) 在 GS32 DeepSeek-V4 启动时，按 `min(max_num_batched_tokens, max_model_len)` 请求 fresh-prefill 预热；实际 token 数进一步受 KV 页与表容量约束。EP 各 rank 参与，避免集合通信不匹配。

MRV1 和 MRV2 各自实现 `_gs32_prefill_warmup()`：

1. 为预热临时借用非空 KV 页，备份受影响的缓存、输入和状态。
2. 准备 fresh-prefill 的位置、slot mapping 和 attention metadata，执行预热。
3. 无论正常或异常都恢复所借状态，清理临时 forward 状态。

MRV2 额外在输入准备中设置 `PrefillNoCache`、prefill 长度和位置，避免把启动预热误当 decode。此步骤涉及临时显存峰值；它与之后 decode 图捕获是不同阶段。

### 5. 图捕获、回放与图状态

- [worker/v2/aclgraph_utils.py](../../vllm-ascend-vq2a8/vllm_ascend/worker/v2/aclgraph_utils.py)：把 runner 传入图模型包装，区分 uncaptured warmup 与真正的 capture，避免在捕获中做 CPU 状态读取。
- [compilation/acl_graph.py](../../vllm-ascend-vq2a8/vllm_ascend/compilation/acl_graph.py)：`ACLGraphEntry.num_replays` 在回放时递增，供回放观测；它是公共图包装改动，不代表只对 VQ 生效。
- `GS32ExpertWeights.capture_owners` 持有各捕获中使用的中间 Tensor，保证图回放期间资源有效；decode 图有路由行容量约束，普通 eager prefill 不受同一固定图桶行数限制。

当前默认文档描述为 decode 图回放、prefill eager；具体运行方式取决于配置，`--enforce-eager` 会关闭图执行。是否重放正确仍需 NPU 回归。

### 6. 自动 KV 预算与额外图内存探测

[worker.py](../../vllm-ascend-vq2a8/vllm_ascend/worker/worker.py) 自动预算阶段保留上游 `profile_result.non_kv_cache_memory`，并在 runner 支持时调用 `profile_graph_memory_for_kv_cache()`。预算基础关系为：

```text
可用 KV 预算 = requested_memory - profiled_non_kv_memory - extra_graph_memory
```

后续仍可能按 KV 分组、层复用等现有规则调整。显式指定 KV 内存时不走同样的自动预算流程。这一 non-KV 统计修正属于公共 worker 行为，不只影响 VQ。

[graph_memory.py](../../vllm-ascend-vq2a8/vllm_ascend/worker/v2/graph_memory.py) 只在严格条件下探测：GS32 DeepSeek-V4、MRV2、自动 KV、`FULL_DECODE_ONLY` 等；排除 PD/KV transfer、DP>1、DSpark、LoRA、eager、特定 overlap/offload 等场景。检查函数 `supports_gs32_graph_memory_profile()` 是最终依据。

探测使用隔离 runner 状态与临时 KV，捕获全部配置的图桶，按物理 storage 扣除临时 KV，测量额外图池/metadata 等开销；完成或失败后恢复图池、缓存和计数状态。**排除该探测的配置不等于图没有显存开销**，只表示这里不为其计算额外预留。

### 7. DSpark 独立 draft

[vq2a8_gs32_dspark.py](../../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_dspark.py) 校验 VQ target 与独立原始 DeepSeek-V4 FP8/FP4 draft 的兼容性：MRV2、DSpark 及 draft token 数、checkpoint 格式、模型几何、辅助层、权重索引等。结构校验不能证明两个 checkpoint 的来源一致。

`prepare_vq2a8_dspark_config()` 为 draft 构造独立配置和 `deepseek_v4_fp8` 量化身份，避免继承 target 的 VQ 配置；适用时单独计算 draft 图桶。调用入口在 [worker/v2/spec_decode/dspark/speculator.py](../../vllm-ascend-vq2a8/vllm_ascend/worker/v2/spec_decode/dspark/speculator.py)。

[models/deepseek_v4/dspark.py](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/dspark.py) 和 [draft_basis.py](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/draft_basis.py) 支持显式加载基变换，并在 draft 投影前恢复辅助状态；是否使用取决于 `dspark_draft_basis` 配置和权重转换约定。folded-head 等特定配置还有单独限制，不能推断所有 VQ checkpoint 都支持 DSpark。

### 8. PD 与异步调度配置

VQ 配置层允许 `kv_transfer_config`，并允许显式选择同步或异步调度；PD 复用已有 KV connector，不等于新实现一套 connector。MRV2 的 dummy 路径沿用上游对 connector 的处理；PD 不进入上面的额外图内存探测。

**调度异步开关与第 4 节 validity 异步输出是两件事**：前者控制引擎调度，后者在满足条件时复用原生输出拷贝的完成点。配置允许不代表 PD、异步调度或 DSpark 在特定软硬件环境下已经验收。

## 验证范围

本文是基于源码的流程与条件梳理，不代表在目标环境重新执行过服务。CPU 合同测试可检查分支与接口，不能证明真实 NPU 下的量化精度、通信、图回放、显存峰值或吞吐；这些需在实际 TorchNPU / CANN / NPU 环境按相应配置验证。
