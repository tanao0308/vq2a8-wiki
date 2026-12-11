# VQ2A8 运行时接入

[模块汇总](../vq2a8-module-summary-wiki.md) · [分支总览](../vq2a8-wiki.md)

本文按代码 `d9da7cf1a` 整理模型 runner 的执行、结果交付、启动预热、图执行和显存预算改动。每一点列出对应修改文件；路径均相对 `vllm-ascend-vq2a8` 仓库。

专家归属、参数分配和 draft 权重配置见[权重加载](vq2a8-weight-loading-wiki.md)；通信选择、Dispatch/Combine 见[路由](vq2a8-routing-wiki.md)；量化诊断具体检查什么、专家算子和捕获 Tensor 的生命周期见[专家计算](vq2a8-expert-compute-wiki.md)。

## 1. 可选量化诊断：runner 在交付结果前处理检查结果

**用途：开启量化诊断后，把专家计算报告的失败传到 runner，抛错并阻止该轮结果正常交付。** 默认关闭，配置为 `additional_config.vq2a8.enable_quantization_checks=true` 时启用。它适用于实际执行专家计算的 prefill 和 decode 前向，并非专门在 decode 结束后检查。

专家计算负责写入检查结果；runner 负责这份结果的生命周期：加载模型后绑定各层状态，前向前重置，在结果用于采样或交付前消费状态。`initialize_quantization_validity()` 只完成状态收集与绑定，不执行数值检查；该函数和设备端检查细节见[专家计算文档](vq2a8-expert-compute-wiki.md#4-可选量化诊断与图资源)。

| 修改文件 | runner 侧改动 |
| --- | --- |
| `vllm_ascend/worker/model_runner_v1.py` | 加载后初始化状态；前向前清零；普通生成尽量在 LM Head 提交后、采样前检查。dummy/profile 等路径使用相应同步检查位置。 |
| `vllm_ascend/worker/v2/model_runner.py` | 加载后绑定状态；前向前处理上一轮待检查状态并清零；提交前向后标记 pending；采样时消费该轮状态，异常时清除不完整的执行状态。 |
| `vllm_ascend/worker/v2/aclgraph_utils.py` | 图包装持有 runner；未捕获的 warmup 执行前重置、执行后检查，真正捕获时仅记录设备操作。 |
| `vllm_ascend/worker/v2/quantization_validity.py`（新增） | 提供逐轮状态快照及原生异步输出包装，在输出拷贝完成后检查失败状态。 |

### 1.1 先区分 CPU 与 NPU 两侧的工作

以下展开 `166a61cd1`（`defer MRV2 validity checks to native async output`）的改动。这里的两个设备侧指 **CPU 主机侧与 NPU 设备侧**。以普通 decode、MRV2、DP=1、PP=1、已开启量化诊断为例；不展开 draft、结构化输出等额外依赖。

| 执行位置 | 谁在执行 | 负责什么 |
| --- | --- | --- |
| CPU：EngineCore 进程 | 调度主线程 | 决定哪些请求执行下一步，将 execute/sample 请求发给 worker，最终接收输出并更新请求。 |
| CPU：worker 进程 | worker 主线程 | 准备输入、向 NPU 提交计算与图回放命令；发起状态和输出拷贝，返回异步输出对象。每个设备 rank 有自己的 worker。 |
| CPU：同一个 worker 进程 | `WorkerAsyncOutputCopy` 输出线程 | 开启异步调度时，调用 `get_output()` 等待输出就绪，读取检查标记，再把结果返回 EngineCore。 |
| NPU | `main_stream` 计算流 | 按队列顺序执行前向、诊断状态快照与 TP 汇总、LM Head、采样及设备状态更新。 |
| NPU | `output_copy_stream` 拷贝流 | 等待所需计算完成，将本轮检查标记和输出拷到 CPU，并记录完成事件。 |

**流是设备任务队列，不是 CPU 线程。** CPU“提交图”是发起一次执行：输入放在约定的设备缓冲区里，NPU 按提交顺序读取。CPU 不需要把图重新生成，也不必先知道输入 token 的具体数值。

### 1.2 修改前：worker 主线程中途等待

下面的同步点发生在本轮采样之前。CPU 调用 `bool(validity.all())` 时，需要等待检查结果回到 CPU，期间 worker 主线程无法继续提交本轮采样或处理后续 RPC。

```text
CPU 工作主线程                                         NPU 计算流
       |                                               |
       |-- 提交前向与输出头计算 ---------------------->|
       |                                               |-- 执行前向与检查
       |-- 读取检查标记 ------------------------------>|-- 执行输出头计算
       |   [主线程在这里等待]                          |
       |<-------------- 检查标记已就绪 ----------------|
       |                                               |
       |-- 提交采样 ---------------------------------->|-- 生成词元
       |-- 返回异步输出对象                            |
```

即使框架已有输出线程，这个提前发生在 worker 主线程里的等待仍会打断提交流水线。CPU 看到的等待时间还可能包含排在前面的 NPU 工作，不全是检查算子自身耗时。

### 1.3 修改后：主线程继续提交，输出线程等待

下图以开启异步调度、批队列允许继续排任务为前提。NPU 列同时表示计算流与拷贝流，二者满足依赖后可并行；图中是允许的重叠关系，不表示固定耗时。

```text
CPU 工作主线程                                         NPU 计算流与拷贝流                              CPU 输出线程
       |                                               |                                               |
       |-- 提交本轮前向 ------------------------------>|                                               |
       |                                               |-- 执行前向，写入检查标记                      |
       |-- 排队生成快照、拷贝标记 -------------------->|                                               |
       |-- 提交输出头计算与采样 ---------------------->|                                               |
       |                                               |-- 生成词元，保存在设备上                      |
       |-- 排队拷贝本轮输出 -------------------------->|                                               |
       |-- 将本轮异步输出对象交给输出线程 ------------------------------------------------------------>|
       |                                               |-- 拷贝标记、输出到 CPU                        |-- 等待本轮拷贝完成
       |-- 提交下一轮图 ------------------------------>|                                               |   [输出线程等待]
       |                                               |-- 读取设备词元，执行下一轮                    |
       |                                               |-- 本轮拷贝完成 ------------------------------>|
       |                                               |                                               |-- 读取本轮标记，失败则报错
       |                                               |                                               |-- 检查通过，交付本轮输出
```

主线程交出的是“之后再取结果”的对象，不要求输出已经拷完，因此可以继续处理下一轮任务。下一轮所需词元先保存在 NPU 上，再由设备端输入准备读取；CPU 可以提交执行命令而不先取得词元具体值。

检查标记的拷贝排在本轮输出拷贝之前。输出线程等本轮原生输出事件完成后，标记也已就绪；此时读取标记不会再增加一次设备等待。失败会阻止输出交付，但不会撤销已提交的下一轮计算。

### 1.4 没开异步调度时会怎样

诊断异步输出包装本身不要求开启异步调度。但上游 executor 的 `handle_output()` 在未启用异步调度时，直接在 worker 主线程调用 `enqueue_output()`，后者调用 `get_output()`：

```text
CPU 工作主线程：
    |
    |-- 提交本轮前向和采样
    |-- 返回异步输出对象
    |-- 等待本轮拷贝完成
    |-- 检查并交付本轮输出
    |-- 处理下一轮任务
```

此时可减少本轮采样前的提前阻塞，但不能据此声称 worker 已经与下一轮提交并行。DP>1、pooling、dummy/profile 和捕获前 warmup 等路径仍保留对应同步检查，真正图捕获期间不做 CPU 状态读取。

### 1.5 对应代码位置与性能含义

下列上游文件用于解释原生机制，**不是这笔 VQ 提交新增或修改的文件**。VQ 修改文件仍是本节前面的 runner 文件表。

| 环节 | 对应代码 |
| --- | --- |
| VQ 生成本轮快照、清除 pending、包装输出 | `vllm_ascend/worker/v2/model_runner.py` 的 `sample_tokens()`；`quantization_validity.py` 的 `AsyncQuantizationValidity.__init__()`。 |
| VQ 在交付前检查 | `vllm_ascend/worker/v2/quantization_validity.py` 的 `get_output()`、`_check_completed_copy()`。 |
| 上游调度提前排批次 | `vllm/v1/engine/core.py` 的 `step_with_batch_queue()`；`core/sched/async_scheduler.py` 的 `_update_after_schedule()`。 |
| 上游区分 worker 主线程与输出线程 | `vllm/v1/executor/multiproc_executor.py` 的 `handle_output()`、`async_output_busy_loop()`、`enqueue_output()`。 |
| 上游排输出拷贝、记录事件并等待 | `vllm/v1/worker/gpu/async_utils.py` 的 `AsyncOutput.__init__()`、`get_output()`；Ascend MRV2 复用该上游流程。 |
| 设备保存并复用上轮 token | 上游 `vllm/v1/worker/gpu/model_runner.py` 的 `postprocess_sampled()`；`input_batch.py` 的 `post_update()`、`combine_sampled_and_draft_tokens()` 及对应 kernel。Ascend `worker/v2/model_runner.py` 在 `postprocess_sampled()` 中调用上游更新逻辑，在 `prepare_inputs()` 中调用设备端 token 合并函数。 |

这笔提交减少的是诊断导致的 worker 提交阻塞，并复用原生输出的等待点。若 profiler 中 decode 间隙从 10ms 降至 1ms，应对照 CPU 同步调用、采样提交、图回放和拷贝事件确定重叠关系；这个数值不代表完整 decode 或检查算子只耗时 1ms。

## 2. 启动时执行一次 prefill 预热

GS32 DeepSeek-V4 启动时增加 fresh-prefill 预热，让模型实际走 prefill 输入和注意力路径。token 数先取 `min(max_num_batched_tokens, max_model_len)`，再按可用 KV 页和输入表容量限制；EP 各 rank 参与。此步骤属于模型执行准备。

| 修改文件 | 具体改动 |
| --- | --- |
| `vllm_ascend/worker/worker.py` | 在编译/预热阶段触发 GS32 fresh-prefill 预热。 |
| `vllm_ascend/worker/model_runner_v1.py` | `_gs32_prefill_warmup()` 临时借用 KV 页，准备 prefill 输入，保存并在退出时恢复缓存、输入和执行状态。 |
| `vllm_ascend/worker/v2/model_runner.py` | 实现 MRV2 预热上下文；输入准备时设置 `PrefillNoCache`、prefill 长度与位置，退出时恢复 KV 和临时状态。 |

预热无论成功或失败都恢复所借状态。它会产生临时显存峰值，与后续 decode 图捕获分别执行。

## 3. 接入框架图捕获、回放和观测

GS32 复用框架模型图执行：按配置捕获 decode 图，prefill 使用 eager；`--enforce-eager` 关闭图执行。runner 区分 warmup、真正捕获和执行，避免在捕获期间同步读取诊断状态。

| 修改文件 | 具体改动 |
| --- | --- |
| `vllm_ascend/worker/v2/model_runner.py` | 接入 MRV2 模型图包装、捕获入口及诊断状态管理。 |
| `vllm_ascend/worker/v2/aclgraph_utils.py` | 将 runner 交给 `ModelWithContext`，在图执行上下文中区分 warmup 与 capture。 |
| `vllm_ascend/compilation/acl_graph.py` | 增加 `ACLGraphEntry.num_replays`，真正回放时递增，供回放观测；属于公共图包装改动。 |

专家对象怎样保留捕获期间使用的 Tensor，以及 `graph_row_capacity` 怎样约束专家调用，见[专家计算文档](vq2a8-expert-compute-wiki.md#4-可选量化诊断与图资源)。

## 4. 自动分配 KV 前预留额外图内存

本节按合入官方 main 后的代码 `93a8d3379` 核对；文档其他章节仍沿用开头标注的快照。该功能已经实现，真实 NPU 下的估算准确性和资源释放仍需验证。

### 4.1 当前方案与原模型的区别

自动 KV 分配需要先知道图执行的额外开销，但实际捕获 attention 图又需要 KV 已经存在。GS32 因此先建立一份临时小 KV，捕获所有配置的 decode 图桶，测量新增内存，扣除临时 KV 自身占用；释放探测资源后，再确定正式 KV 大小并重新捕获图。

| 对比项 | 官方 Ascend 公共路径（本次合入的 main `34253261a`） | VQ GS32 适用路径 |
| --- | --- | --- |
| 常规 non-KV profiling | 加载权重后执行，保留 `profile_result.non_kv_cache_memory` | 复用公共统计 |
| 正式 KV 分配前的额外图探测 | Ascend worker 不调用通用图内存探测 | 使用临时 KV 和独立图池，实际捕获全部配置的 decode 图桶 |
| 自动 KV 初始预算 | `requested_memory - non_kv_memory` | 再减去本次测得的 `extra_graph_memory` |
| 正式图捕获 | 正式 KV 分配后捕获 | 同样执行；临时图不能绑定到正式 KV 后继续复用 |

这里的“原模型”指没有进入 GS32 专属分支的官方 Ascend 执行路径。保留完整 non-KV 统计已经是此次合入的官方 main 行为，不能再单独算作 VQ 新增能力。更早 release 基线中存在重建 non-KV 统计的旧逻辑，不应与当前 main 混为一谈。

### 4.2 调用流程与资源生命周期

```text
worker/worker.py: NPUWorker.determine_available_memory()
  ├─ memory_profiling() + model_runner.profile_run()
  │    └─ 得到完整的 profiled_non_kv_memory
  ├─ worker/v2/model_runner.py: profile_graph_memory_for_kv_cache()
  │    └─ worker/v2/graph_memory.py: profile_gs32_graph_memory()
  │         ├─ supports_gs32_graph_memory_profile()：检查适用条件
  │         ├─ _isolated_capture_state()：隔离配置、KV 绑定和图池
  │         ├─ _minimal_kv_config()：规划临时 KV
  │         ├─ probe.initialize_kv_cache()：实际分配临时 KV
  │         ├─ _unique_storage_bytes()：统计临时 KV 的物理字节数
  │         ├─ probe.capture_model(profile_only=True)：捕获全部配置图桶
  │         └─ 计算额外开销；退出上下文时清理探测资源并恢复状态
  └─ 从 KV 预算扣除额外开销，交给公共 KV 规划流程
       └─ 正式分配 KV → GS32 fresh-prefill 预热 → 正式捕获 decode 图
```

探测 runner 是浅拷贝，不重新加载一份模型权重。代码另外复制配置和 model state，切换临时图池，并保存原 KV 绑定、GS32 捕获 Tensor 的所有者及图计数；退出时恢复这些状态，解除临时图、KV 等引用并清理缓存。正式图绑定的是正式 KV 的地址，因此两轮捕获承担不同职责。

第 2 节的 fresh-prefill 预热也不是这轮探测：它在正式 KV 已分配后借用有效页，执行 prefill 路径，不负责计算额外图内存预算。

### 4.3 临时小 KV 在哪里计算

`worker/v2/graph_memory.py` 的 `_minimal_kv_config()` 按请求容量设置 block 数：

```python
def _minimal_kv_config(probe):
    layer_configs = getattr(probe, "get_kv_cache_layer_configs", None)
    specs = layer_configs() if callable(layer_configs) else probe.get_kv_cache_spec()
    groups = get_kv_cache_groups(probe.vllm_config, specs)
    probe.cache_config.num_gpu_blocks_override = probe.max_num_reqs + 1
    return get_kv_cache_config_from_groups(
        probe.vllm_config, groups, available_memory=0
    )
```

`max_num_reqs` 是 runner 的最大请求容量，通常来自 `scheduler_config.max_num_seqs`，不是当前请求数、token 数或最大上下文长度。这里按 dummy decode 每个请求一页，再加一页 null block 配置；例如请求容量为 64 时，将 block 数覆盖为 65。各 KV group 的实际物理大小、层共享和布局由公共规划器计算，不能简单理解为整个模型只有 65 个固定大小的 Tensor。`available_memory=0` 也不表示不分配，block 数由 override 指定。

随后 `probe.initialize_kv_cache(config)` 真正分配临时 KV，`_unique_storage_bytes(probe.kv_caches)` 按底层 storage 去重统计占用，避免把多个 alias 重复计数。

```text
extra_graph_memory = max(
    0,
    探测期间 PyTorch reserved 峰值 - 探测前 PyTorch reserved
    + max(0, 非 PyTorch 内存增长)
    - 临时 KV 的实际 storage 字节数
)

初始 KV 预算 = requested_memory - profiled_non_kv_memory - extra_graph_memory
```

该值覆盖探测期间的新增峰值，不仅是图对象本身，还可能包含捕获 warmup、metadata、GS32 缓冲区和 allocator 预留。它不是固定预留若干 GiB，也不只捕获少数 FULL 图桶再做线性外推。之后仍按公共 KV 分组、层复用和其他预算规则调整。

### 4.4 OOM 边界：预热峰值不等于稳定运行峰值

`max_num_reqs + 1` 只控制页数，不保证显存足够。探测时模型和公共缓冲区已经驻留，还要同时容纳临时 KV、图池及捕获工作区；实际字节数取决于层数、KV 布局、block size、dtype 和图桶配置。

因此可能出现探测或预热 OOM，而较小业务负载能够运行的情况：捕获覆盖配置的最大图桶，实际请求可能只用小 batch；捕获阶段还可能存在稳定回放不再需要的临时峰值。这不能证明同样最大负载也一定能运行。若临时所有者未完全释放，后续正式捕获还可能发生资源叠加；代码有清理逻辑，但这属于需要真机核查的风险，不能直接认定已经发生泄漏。

**当前探测函数没有按剩余显存动态缩减临时 KV、OOM 后缩小重试或自动回退公共预算的逻辑。** 失败会向外抛出，退出上下文时执行状态恢复。若后续增加降级，必须说明未捕获图桶的覆盖缺口，不能缩小请求容量后仍声称完成全部图桶估算。

白盒验证应分别记录探测前、临时 KV 分配后、捕获峰值、清理后和正式捕获后的内存；核对退出后 KV 绑定、图池、捕获所有者和计数已恢复，并对比同一输入形状的 eager、capture 和稳定 replay。

### 4.5 适用范围

以 `supports_gs32_graph_memory_profile()` 为准：普通 GS32 DeepSeek-V4、MRV2、自动 KV、无编译的 `FULL_DECODE_ONLY` 图路径；排除 eager、显式 KV 内存、PD、DSpark、LoRA、DP/PP/PCP/DCP 大于 1、EPLB、稀疏 KV offload、DSA overlap、dump、部分细粒度 TP 和 breakable 图等配置。未进入探测时返回 0，表示不计算这项额外预留，不表示这些场景没有图内存开销。

### 4.6 对应实现与冗余检查

| 代码位置 | 核对结果 |
| --- | --- |
| `worker/worker.py` 的常规 non-KV profiling | 公共统计，VQ 继续复用；不是另一套 VQ 图探测。 |
| `worker/v2/model_runner.py` 的 `profile_graph_memory_for_kv_cache()` | worker 调用 VQ 探测的薄入口，有实际调用方。 |
| `worker/v2/graph_memory.py` | 当前项目唯一的 GS32 额外图内存探测实现。 |
| 上游 vLLM 的 `profile_cudagraph_memory()` | 功能目标重叠，但当前 Ascend worker 没有调用它；本地配套源码的通用实现对 FULL 图抽样外推，GS32 实现测量全部配置图桶并处理自己的捕获所有者，不能直接认定可删除或同时开启两套扣减。 |
| 探测捕获与正式 `capture_model()` | 不是重复功能：分别用于估算和正式运行；二者使用不同 KV 地址与资源生命周期。 |
| `graph_memory_estimate` 与 `npugraph_memory_bytes` | 分别保存提前探测值和正式捕获值；正式捕获后推荐 KV 大小时取二者较大值，不是相加，也不会再次缩减本次已经分配的 KV。 |
| `compile_or_warm_up_model()` 的旧统计兜底 | 当 `_profiled_non_kv_memory` 不存在时使用分类统计求和；310P 自定义 profiling 仍依赖这一兼容分支，不宜直接删除。 |
| `self.npugraph_memory_bytes` 成员 | 本仓生产代码检索仅见初始化和写入，属于可进一步确认外部读取契约的清理候选；局部变量仍参与推荐预算和日志，不能连带删除。 |

检查未发现项目内有两套会同时执行、同时扣减的 GS32 探测逻辑。可收敛的是观测与说明：当前推荐 KV 大小按 `max(正式捕获值, 探测值)` 计算，但日志仅列正式图内存，未把实际采用的额外预留单独展开；runner 薄入口中也残留 MRV1 相关旧注释。本次仅记录这些清理候选，未修改实现。

## 5. DSpark 的运行入口

DSpark 创建 draft runner 前，先为 VQ target 准备独立 draft 配置，使 draft 使用自己的量化身份和适用的图桶。权重索引、模型兼容性和基变换数据的加载细节见[权重加载文档](vq2a8-weight-loading-wiki.md#dspark-draft-配置与基变换权重)。

| 修改文件 | 具体改动 |
| --- | --- |
| `vllm_ascend/worker/v2/spec_decode/dspark/speculator.py` | 构造 speculator 时调用 `prepare_vq2a8_dspark_config()`，将准备后的独立 draft 配置交给上游执行流程。 |

## 6. PD 与异步调度的运行边界

PD 继续使用框架已有 KV connector；MRV2 的 dummy 路径沿用上游对 connector 的处理，PD 不进入上述额外图内存探测。VQ 对 `kv_transfer_config`、同步/异步调度的配置允许范围，统一见模块汇总。

| 修改文件 | 对应处理 |
| --- | --- |
| `vllm_ascend/worker/v2/model_runner.py` | dummy/执行路径复用上游的 KV connector 执行上下文。 |
| `vllm_ascend/worker/v2/graph_memory.py` | 存在 `kv_transfer_config` 时不执行额外图内存探测。 |

引擎异步调度开关与第 1 节的诊断结果异步交付分别控制不同流程；MRV2 原生异步输出检查不以开启异步调度为前提。

## 验证范围

本文为源码职责与调用关系说明。CPU 测试可验证分支、状态交接和接口约束；真实 NPU 下的量化精度、通信、图回放、内存峰值和吞吐仍需在目标 TorchNPU / CANN / NPU 环境验证。
