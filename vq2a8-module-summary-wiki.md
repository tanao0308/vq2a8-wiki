# VQ2A8 框架接入模块汇总

本文按启动与权重加载、路由、专家计算、运行时及公共路径五个模块，概括 VQ2A8 的框架接入逻辑。以下调用语句以 `12d5a093f` 为准；专题中保留的历史快照与当前量化诊断开关边界需结合阅读。

返回：[VQ2A8 分支结构与关键类](vq2a8-wiki.md)。

图中文件路径以 `vllm_ascend/` 为根；标注“上游”的文件属于 vLLM。箭头表示阶段衔接，缩进表示该阶段内部的调用或条件分支。五张图中的关键语句对照源码 `12d5a093f`；`...` 仅省略参数或无关代码，并非可直接运行的完整程序。量化诊断默认关闭，图中标明按开关执行的路径。

## 1. 启动与权重加载

启动时，框架通过量化注册机制识别 `vq2a8`，创建 `AscendVQ2A8Config`，校验配置并建立 checkpoint 权重清单；模型构建时，为路由专家层选择 `AscendGS32FusedMoEScheme`，通过公共适配器接入参数创建和加载流程。加载时按层号、专家编号及投影类型，将 VQ2/MXFP4 权重填入本 rank 的专家参数槽位；加载完成后校验完整性，转换并打包为融合算子使用的常驻权重 bank，释放临时源参数并建立运行时执行对象，供后续预热和推理使用。

```text
NPUPlatform.pre_register_and_update()                       [platform.py]
  └─ 导入并注册 AscendVQ2A8Config                          [quantization/configs/vq2a8_config.py]
       └─ quant_cls = get_quantization_config(model_config.quantization)
            └─ quant_cls.from_config(hf_quant_config) → return cls(config)
  ↓
NPUWorker.load_model()                                     [worker/worker.py]
  └─ NPUModelRunner.load_model()                           [worker/v2/model_runner.py]
       └─ 上游 BaseModelLoader.load_model()                [上游 model_loader/base_loader.py]
            ├─ 构建 AscendDeepseekV4ForCausalLM             [models/deepseek_v4/model.py]
            │    ├─ if quant_config is not None and quant_config.get_name() == "vq2a8":
            │    │    quant_config.bind_checkpoint(vllm_config.model_config)
            │    │    → bind_checkpoint()                  [quantization/configs/vq2a8_config.py]
            │    │    ├─ index = read_gs32_json(root / "model.safetensors.index.json")
            │    │    ├─ weight_map = index.get("weight_map"); header = read_gs32_header(path)
            │    │    └─ layers[layer] = VQ2A8LayerSpec(layer, expert_ids, specs, quant_types)
            │    └─ self.model = self.model_cls(vllm_config=..., prefix=...) [models/deepseek_v4/model.py]
            │         └─ make_layers(..., lambda prefix: DeepseekV4DecoderLayer(...), ...)
            │              └─ self.mlp = DeepseekV4MoE(...)
            │                   └─ self.experts = FusedMoEFactory(...)
            │                        └─ 创建 AscendRoutedExperts [ops/fused_moe/routed_experts.py]
            │         ↓ 专家层构造时调用 _get_quant_method()
            │         return quant_config.get_quant_method(self, prefix, tid2eid=self.tid2eid)
            │              → get_quant_method()           [quantization/configs/vq2a8_config.py]
            │              ├─ 校验运行配置，取得本层规格
            │              ├─ scheme_cls = get_scheme_class("VQ2A8_GS32", "moe")
            │              ├─ scheme = scheme_cls(self.layer_spec(...), ...)
            │              └─ return AscendFusedMoEMethod(scheme, layer.moe_config, tid2eid=tid2eid)
            │                   ↓ 方法返回后，专家层的参数创建流程调用
            │                   create_weights()          [quantization/method_adapters.py]
            │                        ├─ scheme.get_weight() [quantization/methods/w2a8/vq2a8_gs32.py]
            │                        │    ├─ self.placement = gs32_expert_placement(...)
            │                        │    │               [quantization/methods/w2a8/vq2a8_gs32_ep.py]
            │                        │    └─ result[name] = torch.empty((len(ids), *shape), dtype=dtype)
            │                        └─ param = torch.nn.Parameter(param_value, requires_grad=False)
            │                             layer.register_parameter(param_key, param)
            │                             set_weight_attrs(param, attrs)
            ├─ self.load_weights(model, model_config)     [上游 model_loader/base_loader.py]
            │    └─ model.load_weights(self.get_all_weights(model_config, model))
            │         [上游 model_loader/default_loader.py]
            │         → if self.quant_config is not None and self.quant_config.get_name() == "vq2a8":
            │              return self._load_vq2a8_weights(weights) [models/deepseek_v4/model.py]
            │         ├─ if source_name in self.quant_config.mtp_tensors: → continue
            │         ├─ expert = parse_vq2a8_expert_name(source_name)
            │         │    if expert is not None:
            │         │         layer_index, expert_id, projection, field = expert
            │         │         _, layer, scheme = expert_layers[layer_index]
            │         │         if scheme.is_local_expert(expert_id):
            │         │              scheme.load_expert_tensor(layer, expert_id, projection, field, value)
            │         │    └─ param.data[self.parameter_experts[name][expert_id]].copy_(value)
            │         │                                   [quantization/methods/w2a8/vq2a8_gs32.py]
            │         ├─ 普通参数：name = self.quant_config.normalize_root_name(source_name)
            │         │    └─ loader = getattr(param, "weight_loader", default_weight_loader)
            │         │         loader(param, value) 或 loader(param, value, shard_id)
            │         └─ 加载结束：scheme.validate_loaded(layer)；检查缺失源字段与参数
            └─ process_weights_after_loading()            [quantization/methods/w2a8/vq2a8_gs32.py]
                 ├─ build_full_ffn_bank()                  [quantization/methods/w2a8/vq2a8_gs32_full_ffn_layout.py]
                 ├─ layer.register_buffer(..., persistent=False)
                 ├─ delattr(layer, name)  # 删除加载阶段的源 Parameter
                 └─ layer.vq2a8_weights = GS32ExpertWeights(...)
  ↓
runner 返回模型并绑定量化状态                              [worker/v2/model_runner.py]
  └─ initialize_quantization_validity()                    [ops/fused_moe/vq2a8_gs32.py]
       └─ 权重准备完成，交给后续内存规划、预热和推理
```

详见：[启动与权重加载流程](wiki/vq2a8-weight-loading-wiki.md)。

## 2. 路由接入

框架复用原有 Router 完成 Top-K 专家选择，由 `AscendGS32FusedMoEScheme` 将路由结果和 VQ 权重对象接入公共 MoE 流程；根据并行配置、硬件和 token 容量选择 AllGather 或 MC2，分别采用 BF16 分发后量化、分发时融合 MXFP8 量化，并适配专家计数、scale 和 padding，计算完成后通过公共 Combine 流程还原并加权合并结果。

```text
前向上下文选择本轮通信方法                                 [ascend_forward_context.py]
  └─ select_moe_comm_method()
       └─ if gs32_ep_uses_allgather(vllm_config):
            ├─ moe_comm_type = MoECommType.ALLGATHER
            └─ if gs32_mc2_enabled(vllm_config) and not is_draft_model
                 and num_tokens is not None and mc2_tokens_capacity is not None
                 and 0 < num_tokens <= min(mc2_tokens_capacity, vllm_config.scheduler_config.max_num_seqs):
                    moe_comm_type = MoECommType.MC2
  ↓
DeepseekV4MoE.forward()                                    [models/deepseek_v4/model.py]
  └─ AscendRoutedExperts.forward_impl()                    [ops/fused_moe/routed_experts.py]
       ├─ 通信 prepare() 准备输入                         [ops/fused_moe/moe_comm_method.py]
       ├─ topk_weights, topk_ids = self._select_experts(...)
       └─ AscendFusedMoEMethod.apply()                     [quantization/method_adapters.py]
            └─ AscendGS32FusedMoEScheme.apply()             [quantization/methods/w2a8/vq2a8_gs32.py]
                 └─ MoECommMethod.fused_experts()           [ops/fused_moe/moe_comm_method.py]
                      ├─ token_dispatch()                 [ops/fused_moe/token_dispatcher.py]
                      │    ├─ MC2：if token_dispatch_input.quant.quant_type == QuantType.VQ2A8:
                      │    │    quant_mode = 4；expert_token_nums_type = 1
                      │    │    └─ output = torch_npu.npu_moe_distribute_dispatch_v2(**kwargs_mc2)
                      │    └─ AllGather：with_quant = token_dispatch_input.quant.dispatch_with_quant
                      │         VQ2A8 的该能力为 False，因此 quant_mode = -1
                      │         ├─ DeviceOperator.npu_moe_init_routing(..., expert_tokens_num_type=1, ...)
                      │         └─ if not token_dispatch_input.mlp_ignores_dispatch_padding:
                      │              才执行 dispatcher 的 padding 清零
                      ├─ apply_moe_mlp()                  [ops/fused_moe/moe_mlp.py]
                      │    └─ VQ2A8 → GS32ExpertWeights.apply()
                      │         └─ 准备 counts / 激活 → FFN → 输出收尾
                      └─ token_combine()                  [ops/fused_moe/token_dispatcher.py]
                           ├─ MC2：if quant_type == QuantType.VQ2A8: → quant_mode = 0
                           │    └─ torch_npu.npu_moe_distribute_combine_v2(**kwargs_mc2)
                           └─ AllGather：DeviceOperator.npu_moe_token_unpermute(
                                permuted_tokens=hidden_states, sorted_indices=..., probs=...)
  ↓
通信 finalize() → routed output                           [ops/fused_moe/moe_comm_method.py]
  └─ 按模型配置与共享专家结果合并，返回后续模型计算
```

详见：[MoE 路由接入与调用关系](wiki/vq2a8-routing-wiki.md)。

## 3. 专家计算接入

公共 `apply_moe_mlp()` 根据 `QuantType.VQ2A8` 进入专属计算分支，由 `GS32ExpertWeights` 准备专家计数、有效行和激活输入，调用完整 FFN 融合算子完成 GateUp、SwiGLU、中间 MXFP8 量化及 Down，再进行输出、padding 和有效性状态处理，将结果交回公共通信流程。

```text
公共 MoE dispatch 输出                                    [ops/fused_moe/token_dispatcher.py]
  └─ hidden_states、dynamic_scale、group_list、group_list_type
  ↓
apply_moe_mlp()                                           [ops/fused_moe/moe_mlp.py]
  ├─ 非 VQ2A8 → 已有专家计算路径
  └─ if mlp_compute_input.quant.quant_type == QuantType.VQ2A8:
       vq2a8 = mlp_compute_input.weights.vq2a8；校验权重对象及支持条件
       └─ GS32ExpertWeights.apply()                        [ops/fused_moe/vq2a8_gs32.py]
            ├─ 校验输入、分组信息和图捕获容量
            └─ _apply_full_ffn()
                 ├─ if not hidden.shape[0]:
                 │    result = torch.zeros((hidden.shape[0], self.specs["down"].rows), ...)
                 │    if self.enable_quantization_checks: → self._accept_validity(status)
                 │    return result
                 └─ 非空输入
                      ├─ prepare_identity_metadata()      [ops/fused_moe/vq2a8_gs32_routes.py]
                      │    └─ 设备侧准备安全 counts、route_flags、有效行摘要
                      ├─ 激活准备                         [ops/fused_moe/vq2a8_gs32_activation.py]
                      │    ├─ if dynamic_scale is None:
                      │    │    data, scales, flags = self.activation.prepare_unchecked(...)
                      │    └─ else:
                      │         data, scales, flags = self.activation.prepare_quantized(...)
                      │         └─ 设备 kernel            [ops/triton/activation/vq2a8_gs32.py]
                      ├─ _GroupedFullFFNOps.full_ffn()     [ops/fused_moe/vq2a8_gs32.py]
                      │    └─ Torch / ACLNN 完整 FFN 算子
                      │         └─ GateUp → SwiGLU → 中间 MXFP8 量化 → Down
                      └─ finish_full_ffn()                [ops/fused_moe/vq2a8_gs32_activation.py]
                           ├─ self.activation.finish_full_ffn(...,
                           │    enable_quantization_checks=self.enable_quantization_checks)
                           └─ 始终定义 padding；ENABLE_CHECKS 控制数值诊断及归约
                                └─ 设备 kernel           [ops/triton/activation/vq2a8_gs32.py]
  ↓
同步检查或交由 runner 统一检查；捕获时持有中间资源          [ops/fused_moe/vq2a8_gs32.py]
  └─ return output, None → 公共 token_combine()             [ops/fused_moe/token_dispatcher.py]
```

详见：[专家计算调用适配](wiki/vq2a8-expert-compute-wiki.md)。

## 4. 运行时接入

启动阶段增加运行配置校验与一致性快照，按 EP rank 放置完整专家，并在 MRV1/MRV2 加载后绑定量化有效性状态；内存规划阶段修正非 KV 内存统计，在满足条件的 MRV2 场景额外探测 decode 图内存；预热阶段增加 fresh-prefill 预热及临时状态恢复，图执行阶段管理捕获、回放、路由容量和缓冲区生命周期；每轮执行时重置、汇总并检查量化状态，支持版本的 MRV2 将检查接入异步输出交付流程；同时适配 TP-EP、DP-EP 的通信与容量约束，以及 DSpark 独立 draft 配置、辅助状态基变换，并放行 PD/KV 传输和异步调度配置，具体组合仍按对应版本及验收范围使用。

```text
启动与构建
  ├─ options = validate_vq2a8_config(config)                [quantization/configs/vq2a8_config.py]
  │    └─ self._startup_state = GS32StartupState(config, options)
  │         已有同进程状态时：state.require_unchanged(config) [quantization/methods/w2a8/vq2a8_gs32_startup.py]
  ├─ 确定 TP-EP / DP-EP 下的完整专家归属                   [quantization/methods/w2a8/vq2a8_gs32_ep.py]
  ├─ 需要 DSpark 时校验并准备独立 draft 配置                [quantization/methods/w2a8/vq2a8_gs32_dspark.py]
  │    └─ vllm_config = prepare_vq2a8_dspark_config(vllm_config) [worker/v2/spec_decode/dspark/speculator.py]
  │         if basis_path is not None: → load_draft_basis_inverse(...)
  │                                                       [models/deepseek_v4/draft_basis.py]
  └─ 加载主模型，绑定各层 validity                         [worker/model_runner_v1.py 或 worker/v2/model_runner.py]
  ↓
KV 内存规划                                               [worker/worker.py]
  ├─ if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
  │    self.model_runner.profile_run() → 按指定预算继续规划
  └─ 自动预算 → profile non-KV 内存
       ├─ if not supports_gs32_graph_memory_profile(runner): → return 0
       │                                                   [worker/v2/graph_memory.py]
       │    └─ 临时 KV/图探测，完成或异常时恢复状态
       └─ 满足时探测图内存并恢复状态；预算基数：
            self.requested_memory - self.profiled_non_kv_memory - graph_memory
  ↓
KV 初始化与 fresh-prefill 预热                             [worker/worker.py]
  └─ with self.model_runner._gs32_prefill_warmup(num_tokens) as num_tokens:
       latency_ms = self.profile_prefill_latency(num_tokens)
       finally 中恢复状态                                 [worker/model_runner_v1.py 或 worker/v2/model_runner.py]
  ↓
执行模式
  ├─ self.model_config.enforce_eager 为 True → 不捕获 decode 图
  └─ 图模式 → warmup / capture / replay                   [worker/v2/aclgraph_utils.py、compilation/acl_graph.py]
       └─ 持有 FFN 图资源并检查路由容量                   [ops/fused_moe/vq2a8_gs32.py]
  ↓
每轮请求执行                                              [worker/model_runner_v1.py 或 worker/v2/model_runner.py]
  ├─ initialize_quantization_validity() 仅在 enable_quantization_checks=True 时绑定状态
  ├─ if validity is not None: → validity.zero_()；本轮前向更新设备状态
  ├─ 按条件选择 AllGather / MC2                            [ascend_forward_context.py]
  ├─ 捕获时 → 记录设备操作，不做图内 CPU 状态读取
  ├─ 同步检查路径 → 检查完成后继续采样/交付
  └─ 支持的 MRV2 异步路径                                  [worker/v2/quantization_validity.py]
       if validity_state is not None and self._quantization_validity_pending
          and self.execute_model_state is not None:
            validity = AsyncQuantizationValidity(...)
            output = validity.wrap_output(output)
       └─ 每步状态快照、TP 汇总与异步拷贝 → 输出交付前检查
  ↓
返回推理结果；PD/KV 传输与异步调度按已校验的配置运行
```

详见：[运行时接入与修改清单](wiki/vq2a8-runtime-wiki.md)。

## 5. 公共路径修改

为配合 VQ 模型在现有 DeepSeek-V4 框架中运行，分支同步调整公共模型与框架路径：统一 Attention 的 KV dtype 推导和缓存布局，在兼容条件下让 Q-A/KV、Q-B/indexer 投影复用 MXFP8 输入量化结果，并适配 DSpark SWA 的逻辑索引；模型构建时按条件检查所需原生算子绑定，将 CaMem 扩展加载延后到实际使用分配器时。这些改动按硬件、模型和投影条件生效，原始 checkpoint 也可能经过相同路径；另有小 query head 数的 FP8 shared-KV 辅助封装，当前静态梳理未发现生产调用点，不能计为已确认执行的主流程。

```text
公共模型与框架生命周期（各分支按条件触发）
  ├─ 模型构建                                             [models/deepseek_v4/model.py]
  │    └─ if getattr(quant_config, "is_gs32", False) or
  │         get_current_hardware_profile().supports(HardwareCapability.DSV4_COMPRESSED_CACHE):
  │           require_deepseek_v4_native_ops()               [models/deepseek_v4/native_ops.py]
  ├─ KV 规划
  │    ├─ get_dsv4_attn_kv_dtype()                         [attention/dsa_attn_kv_plan.py]
  │    │    ├─ if _supports_dsv4_compressed_cache():
  │    │    │    return torch.bfloat16 if is_a5_bf16_kv_enabled(vllm_config)
  │    │    │           else torch.float8_e4m3fn
  │    │    │    显式 BF16 走前项；auto 在该硬件上走 E4M3
  │    │    └─ 其他情况 → 通用解析；特殊量化走独立分支
  │    └─ 按实际 dtype 生成 KV cache spec                  [models/layer/attention/layer.py]
  ├─ Attention 前向                                       [attention/dsa_v1.py]
  │    ├─ share_hs_mxfp8 = (write_swa_cache and hidden_states.dtype == torch.bfloat16
  │    │    and hidden_states.ndim == 2
  │    │    and self.cv_wq_a.can_share_mxfp8_input(self.cv_wkv))
  │    │    └─ 一次 MXFP8 量化 → 两个投影复用数据和 scale
  │    ├─ share_qr_mxfp8 = (qr.dtype == torch.bfloat16 and qr.ndim == 2
  │    │    and self.compress_ratio == 4 and self.indexer is not None
  │    │    and not self.indexer.skip_topk
  │    │    and self.cv_wq_b.can_share_mxfp8_input(self.indexer.cv_wq_b))
  │    │    └─ if share_qr_mxfp8: → qr, qr_pertoken_scale = self.cv_wq_b.quantize(qr)
  │    │         indexer 中再检查 qr_pertoken_scale is not None、qr.dtype 为 E4M3
  │    │         及 self.cv_wq_b.can_share_mxfp8_input(self.cv_wq_b) 后复用
  │    │                                                   [models/deepseek_v4/indexer.py]
  │    ├─ 兼容性判断：分组、scale 算法、通信、输入宽度等   [ops/cv_linear.py]
  │    └─ DSpark SWA metadata：build_dspark_swa_indices(..., use_logical_indices=True)
  └─ 实际使用 CaMem allocator                             [device_allocator/camem.py]
       └─ return importlib.import_module("vllm_ascend.vllm_ascend_C")
            except ImportError: → raise RuntimeError(...)

辅助代码：小 query head 数补齐封装                         [attention/dsa_kv_quant.py]
  └─ 当前静态搜索未发现生产调用点，不接入上述已确认主流程
```

详见：[配套公共路径修改](wiki/vq2a8-common-paths-wiki.md)。

# 关键类汇总

以下按源码 `12d5a093f` 说明三个 VQ 新增类及 MRV2 适配类。树中的类型是源码注解或根据赋值、调用约定整理的语义类型；未注解的方法不代表已在代码中增加这些类型声明。Tensor 的 R/T 表示当前输入行数，H/D 表示输入/输出特征宽度，E 表示本地专家数；Any 表示混合值类型。量化诊断由 `enable_quantization_checks` 控制，默认关闭。

## 1. AscendVQ2A8Config（VQ 新增）

[`AscendVQ2A8Config`](../vllm-ascend-vq2a8/vllm_ascend/quantization/configs/vq2a8_config.py) 继承 `QuantizationConfig`，通过量化名称 `vq2a8` 接入上游注册机制，是模型级的配置与方案选择入口。它读取并校验 source-v3 checkpoint，建立各层专家及普通权重的元数据清单；构建模型层时，为路由专家创建 GS32 scheme，为普通 Linear 选择已有 FP8 或非量化实现，并传递图执行和量化检查等选项。

```text
AscendVQ2A8Config : QuantizationConfig
├─ 关键属性（模型级配置与元数据，不保存专家权重数值）
│  ├─ source_config: dict[str, Any]
│  │    checkpoint 的量化格式声明副本，包含方法名、格式及版本。
│  ├─ folded_output_head: bool / is_gs32: bool
│  │    folded-head 模式及 GS32 路径标记。
│  ├─ checkpoint_root: pathlib.Path | None
│  │    未绑定时为 None；绑定后保存本地模型根目录。
│  ├─ weight_map: dict[str, str]
│  │    完整源 Tensor 名称 → 相对模型目录的分片路径。
│  ├─ layers: dict[int, VQ2A8LayerSpec]
│  │    层号 → 专家规格；LayerSpec 内包含：
│  │    ├─ layer_index: int / expert_ids: tuple[int, ...]
│  │    ├─ specs: Mapping[str, GS32ProjectionSpec]
│  │    │    gate_up / down → rows: int、columns: int。
│  │    └─ quant_types: Mapping[str, Mapping[int, str]]
│  │         gate_up / down → {全局专家 ID: "vq2" 或 "mxfp4"}。
│  ├─ root_tensors / root_by_name: dict[str, dict[str, Any]]
│  │    源名称 / 标准化名称 → dtype、shape、source_name、shard 等元数据。
│  ├─ mtp_tensors: frozenset[str]
│  │    主模型识别但不承载的 MTP 字段名。
│  └─ _startup_state: GS32StartupState | None
│       保存当前 worker/model 的运行配置校验状态。
└─ 关键方法
   ├─ from_config(config)
   │    输入：config: dict[str, Any]，checkpoint 量化配置。
   │    功能：构造对象，校验格式声明并初始化空库存。
   │    输出：AscendVQ2A8Config 实例。
   ├─ bind_checkpoint(model_config)
   │    输入：model_config: ModelConfig，提供模型路径和 hf_config。
   │    功能：读取配置、索引、分片 header，检查字段及模型几何并建立库存。
   │    输出：None；原地填充 checkpoint_root、layers、weight_map 等。
   ├─ layer_spec(layer_index)
   │    输入：layer_index: int，模型层号。
   │    功能：取得已绑定库存中的本层规格；未绑定或缺层时报错。
   │    输出：VQ2A8LayerSpec。
   ├─ validate_model_config(hf_config)
   │    输入：hf_config: 模型配置对象，含层数、专家数及投影尺寸等字段。
   │    功能：检查权重库存与模型结构一致。
   │    输出：None；不一致则抛出异常。
   ├─ validate_runtime_config(config)
   │    输入：config: VllmConfig。
   │    功能：校验执行组合；同进程复用时检查配置未改变。
   │    输出：dict[str, Any]，已校验的运行选项副本，如 graph_enabled。
   └─ get_quant_method(layer, prefix, tid2eid=None)
        输入：layer: 模型层；prefix: str；tid2eid: Tensor | None。
        功能：按层类型及权重规格选择量化方法；路由专家创建 GS32 scheme。
        输出：AscendFusedMoEMethod、AscendLinearMethod、
              AscendUnquantizedLinearMethod，或不适用层的 None。
```

## 2. AscendGS32FusedMoEScheme（VQ 新增）

[`AscendGS32FusedMoEScheme`](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py) 继承 `AscendMoEScheme`，以 `("VQ2A8_GS32", "moe")` 注册，是每个路由专家层的具体量化方案。它根据配置类提供的层规格确定本 rank 的完整专家，分配并加载 VQ2/MXFP4 字段，加载后构建常驻完整 FFN bank；前向时将已选出的 Top-K、专家执行对象及相关信息交给公共 MoE 通信流程，连接权重准备与运行时计算。

```text
AscendGS32FusedMoEScheme : AscendMoEScheme
├─ 类属性
│  ├─ quant_type: QuantType = QuantType.VQ2A8
│  └─ supports_eplb: bool = False
├─ 实例属性
│  ├─ layer_spec: VQ2A8LayerSpec
│  │    当前层的全局专家清单、投影尺寸和量化类型。
│  ├─ placement: GS32ExpertPlacement | None
│  │    分配前为 None；分配后记录 ep_size、ep_rank、expert_start 等 int 字段，
│  │    以及 global_ids / local_ids: tuple[int, ...]。
│  ├─ parameter_experts: dict[str, dict[int, int]]
│  │    内部参数名 → {全局专家 ID: 此参数中的本地槽位}。
│  ├─ loaded_experts: dict[str, set[int]]
│  │    内部参数名 → 已成功加载的全局专家 ID 集合。
│  ├─ parameter_metadata: dict[str, tuple[str, str, str, GS32ProjectionSpec]]
│  │    参数名 → (投影类型、量化类型、源字段名、投影规格)。
│  ├─ anchor: torch.Tensor，BF16，shape=[0]
│  │    设备锚点；与三个参数映射一起在 get_weight() 中建立。
│  ├─ moe_config: FusedMoEConfig | None
│  ├─ graph_enabled: bool / graph_row_capacity: int
│  ├─ swiglu_limit: int | float
│  ├─ enable_quantization_checks: bool
│  └─ startup_state: GS32StartupState | None
└─ 关键方法
   ├─ get_weight(num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype)
   │    输入：前三项为 int，分别是本地专家容量、中间维度和 hidden 宽度；
   │          params_dtype: torch.dtype，当前要求 BF16。
   │    功能：确定 EP 放置，分投影、分量化类型分配尚未填入数值的张量。
   │    输出：dict[str, Tensor]；由适配器包装为 Parameter 并注册到专家层。
   ├─ get_weight_attrs(name)
   │    输入：name: str，内部参数名。
   │    功能：提供此参数的加载器与名称标记。
   │    输出：dict[str, Any]，含 weight_loader 与 vq2a8_parameter_name。
   ├─ load_expert_tensor(layer, expert_id, projection, field, value)
   │    输入：layer: nn.Module；expert_id: int；projection / field: str；
   │          value: Tensor，checkpoint 中单个专家的源字段。
   │    功能：检查字段与专家归属，再转交 weight_loader()。
   │    输出：bool；本地加载成功为 True，非本地专家为 False。
   ├─ weight_loader(param, loaded_weight, weight_name=None, *, expert_id=None,
   │                shard_id=None, return_success=False)
   │    输入：param: Parameter；loaded_weight: Tensor；expert_id 必须为 int；
   │          shard_id 必须为 None；return_success: bool。
   │    功能：检查重复及精度类型，转换源字段并 copy_ 到本地槽位，更新加载集合；
   │          weight_name 是兼容参数，未参与当前实现的字段识别。
   │    输出：请求成功标志时为 bool，否则为 None；非法字段抛出异常。
   ├─ validate_loaded(layer=None)
   │    输入：可选专家层参数，当前完整性检查使用 scheme 内部映射。
   │    功能：逐参数核对预期专家与已加载集合。
   │    输出：set[str]，全部内部参数名；缺字段则抛出异常。
   ├─ process_weights_after_loading(layer)
   │    输入：layer: nn.Module，已加载源参数的专家层。
   │    功能：打包 bank、注册 buffer、删除源 Parameter，建立运行时执行对象。
   │    输出：None；结果保存到 layer.vq2a8_full_ffn_bank / vq2a8_weights。
   └─ apply(layer, x, topk_weights, topk_ids, shared_experts=None,
            shared_experts_input=None)
        输入：layer: nn.Module；x: Tensor [T,H]；
              topk_weights / topk_ids: Tensor [T,top_k]；
              共享专家参数为公共接口保留的可选输入。
        功能：将已选路由及专家执行对象交给公共 fused_experts()，不重新选专家。
        输出：实际透传 FusedExpertsResult，包含 routed_out: Tensor 及通信事件、
        专家计数等；routed_out 是 Combine 后结果，还需外层 finalize()。
        源码 apply() 的 Tensor 返回注解与这里的实际封装类型不同。
```

## 3. GS32ExpertWeights（VQ 新增）

[`GS32ExpertWeights`](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32.py) 是加载后挂在专家层上的运行时执行对象。它引用已打包的 FFN bank，接收公共 Dispatch 输出，组织专家计数、有效行和激活准备，调用完整 FFN 算子，再处理输出 padding 及按配置启用的量化诊断；同时持有图捕获使用的资源，保证权重、输入及中间张量的生命周期满足回放要求。

```text
GS32ExpertWeights
├─ 关键属性
│  ├─ full_ffn_bank: dict[str, Any]
│  │    引用专家层上的常驻 bank，包含 fields、精度 bitmap 和布局元数据；
│  │    fields: dict[str, Tensor] 才是原生算子消费的实际权重张量。
│  ├─ specs: Mapping[str, GS32ProjectionSpec]
│  ├─ expert_slots: dict[int, int] / num_experts: int
│  │    本地逻辑专家 ID → bank 槽位，以及本 rank 专家数量。
│  ├─ device: torch.device / allow_padding: bool
│  ├─ device_router / activation: Python 模块对象（types.ModuleType）
│  │    分别调用路由元数据函数与激活准备、输出收尾函数。
│  ├─ ops: _GroupedFullFFNOps
│  │    生产环境的原生算子封装；测试时可注入兼容对象。
│  ├─ graph_enabled: bool / graph_row_capacity: int
│  ├─ capture_owners: list[tuple]
│  │    持有各次图捕获使用的输入、中间和输出对象；其中可含 None。
│  ├─ enable_quantization_checks: bool / defer_validity: bool
│  ├─ validity_buffer: Tensor，bool 标量，shape=[]
│  │    创建时为独立状态；启用整模型检查后可绑定到 runner 的稳定视图。
│  ├─ full_ffn_submissions / full_ffn_graph_captures: int
│  │    Python 提交和捕获次数；不是实际图回放次数。
│  └─ ignores_dispatch_padding: bool（只读 property，返回 True）
│       声明输入准备忽略未使用行，输出路径负责处理 padding。
└─ 关键方法
   ├─ _initialize_full_ffn(layer, test_ops, startup_state)
   │    输入：layer: nn.Module；test_ops: 可选测试对象；
   │          startup_state: GS32StartupState | None。
   │    功能：检查 bank、专家顺序和启动状态，绑定执行组件及设备状态。
   │    输出：None；初始化 full_ffn_bank、ops、validity_buffer 等属性。
   ├─ apply(hidden_states, group_list, group_list_type, swiglu_limit,
   │        *, dynamic_scale=None)
   │    输入：hidden_states: Tensor [R,H]，BF16 或已有 scale 时的 E4M3；
   │          group_list: int32/int64 Tensor [E]，每个本地专家的 count/prefix；
   │          group_list_type: int，0 为 prefix、1 为 count；
   │          swiglu_limit: int | float | None；dynamic_scale: Tensor | None。
   │    功能：校验设备、dtype、分组和图容量，再组织完整 FFN 计算。
   │    输出：tuple[Tensor, None]；Tensor 为 BF16 [R,D] 专家输出，
   │          第二项表示不再给公共 MLP 后续阶段提供量化 scale。
   ├─ _apply_full_ffn(hidden, group_list, group_type, limit, capturing,
   │                 dynamic_scale=None)
   │    输入：张量与分组含义同 apply()；limit 为已归一化裁剪值；capturing: bool。
   │    功能：处理空输入或准备 counts/激活，调用 FFN 并收尾；按需保留捕获资源。
   │    输出：Tensor，BF16 [R,D]；输入空时返回 shape=[0,D] 的张量。
   ├─ _accept_validity(status)
   │    输入：status: Tensor，可 reshape 为单个布尔值。
   │    功能：覆盖本对象的状态，并调用检查入口。
   │    输出：None。
   └─ _check_validity()
        输入：无显式参数，读取 enable_quantization_checks、defer_validity 和状态。
        功能：启用诊断且未延迟时读取状态；失败则抛出 ValueError。
        输出：None；关闭诊断或交由 runner 检查时不在此处读取设备状态。
```

## 4. NPUModelRunner（既有类适配 VQ，MRV2）

[`NPUModelRunner`](../vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py) 继承上游 `GPUModelRunner`，负责 MRV2 的模型执行生命周期。VQ 接入在其既有流程中补充模型加载后的量化状态绑定、fresh-prefill 预热、条件化图内存探测以及前向到采样之间的检查状态传递；启用量化检查且满足异步输出条件时，将每步状态转交输出所有者，在结果交付前完成检查。

```text
NPUModelRunner : GPUModelRunner（此处列 MRV2 的 VQ 相关部分）
├─ 关键属性
│  ├─ _quantization_validity: Tensor | None
│  │    启用诊断时为 bool Tensor [L]，L 为 GS32 层数；否则为 None。
│  ├─ _quantization_validity_buffers: tuple[Tensor, ...]
│  │    各层 bool 标量视图，与整模型状态共享存储；未建立状态时为空元组。
│  ├─ _quantization_validity_pending: bool
│  │    当前前向是否产生了尚待处理的检查状态。
│  ├─ _async_quantization_validity: QuantizationValidityState | None
│  │    满足异步检查条件时保存跨 step 的失败状态。
│  ├─ _gs32_prefill_warmup_active: bool
│  │    fresh-prefill 上下文期间使用的标志；通过 getattr(..., False) 读取。
│  └─ execute_model_state: ExecuteModelState | None
│       既有的前向到采样状态，包含 hidden states 和批次信息；失败时清理。
└─ 关键方法
   ├─ load_model(load_dummy_weights=False, *args, **kwargs)
   │    输入：load_dummy_weights: bool，以及上游模型加载参数。
   │    功能：调用原有加载流程，绑定 GS32 层状态，按条件初始化异步检查。
   │    输出：None；模型与运行状态写入 runner。
   ├─ _gs32_prefill_warmup(num_tokens)
   │    输入：num_tokens: int，请求的预热 token 数。
   │    功能：上下文管理器，借用 KV 页并构造 fresh-prefill 状态，退出时恢复。
   │    输出：上下文管理器对象；with ... as n 中 n 为实际预热 token 数 int。
   ├─ profile_graph_memory_for_kv_cache()
   │    输入：无显式参数，读取 runner 的模型、图和 KV 配置。
   │    功能：调用 GS32 图内存探测；条件不满足时由探测逻辑跳过。
   │    输出：int，额外图内存字节数；跳过时为 0。
   ├─ execute_model(scheduler_output, intermediate_tensors=None, ...)
   │    输入：scheduler_output: SchedulerOutput；
   │          intermediate_tensors: IntermediateTensors | None；
   │          dummy_run / is_profile 等 bool 选项及其他执行参数。
   │    功能：重置并维护检查状态，调用上游执行流程，处理失败与 pending。
   │    输出：透传上游执行结果（依执行路径可为 None 或 IntermediateTensors 等）；
   │          用于后续采样的状态保存在 execute_model_state。
   ├─ sample_tokens(grammar_output)
   │    输入：grammar_output: 上游采样约束对象或 None，包含结构化输出约束。
   │    功能：衔接上游采样；适用时创建每步检查快照并包装原生异步输出。
   │    输出：上游采样结果或 AsyncQuantizationValidity 包装对象；
   │          包装对象在 get_output() 返回最终输出之前完成有效性检查。
   ├─ _check_quantization_validity()
   │    输入：无显式参数，消费本轮整模型设备状态。
   │    功能：同步检查；失败时清理执行状态；最后清除 pending。
   │    输出：None；检查失败抛出 RuntimeError。
   └─ _check_async_quantization_failure()
        输入：无显式参数，读取异步共享失败状态。
        功能：发现此前失败时清理执行状态并阻止继续消费输出。
        输出：None；已记录失败时抛出 RuntimeError。
```

# 关键技术方案

VQ 量化示意图和完整专家常驻方案的集中说明见 [关键技术方案专题](wiki/vq2a8-key-technical-solutions-wiki.md)。

## 1. VQ2/MXFP4 混合权重与 MXFP8 激活量化

VQ2 将路由专家权重按 32×32 分块，每块使用包含 16 个二维向量的独立码本，每个向量用两个 FP8 E4M3FN 数值表示。离线工具用码本近似同一输入列上相邻两个输出行的权重分量，并保存 4-bit 码字编号及逐行 scale。一个编号表示两个权重分量，索引平均占 2 bit/权重；码本和 scale 另有存储开销。码本求解与校准由量化工具侧完成，推理仓库负责消费交付结果。

下图以一个压缩字节为例说明核心编码关系，数值仅作示意；四个结果位于同一输入列 j、连续四个输出行，实际计算中由算子查表消费。

```text
每个 32×32 权重块共享一份码本：16 个条目，每条含两个 FP8 数值

packed_indices 中的一个字节：0xA3
    |
    +-- 低 4 bit = 3  --> codebooks[3]  = [ 1.0, -0.5 ]
    |                        |
    |                        +--  1.0 × scale[n]     --> W_hat[n,   j]
    |                        +-- -0.5 × scale[n+1]   --> W_hat[n+1, j]
    |
    +-- 高 4 bit = 10 --> codebooks[10] = [ 2.0, -1.5 ]
                             |
                             +--  2.0 × scale[n+2]   --> W_hat[n+2, j]
                             +-- -1.5 × scale[n+3]   --> W_hat[n+3, j]

8 bit 索引 --> 两次查表 --> 四个权重分量 --> 逐行缩放后的近似权重 W_hat
```

交付字段为 `packed_indices`、`codebooks` 和 `out_dim_scale`，其中行 scale 从 `out_dim_scale` 解码。部分专家投影可离线选择 MXFP4，以 E2M1 权重配合 K32 E8M0 scale；当前支持 GateUp/Down 的 VQ2/VQ2、VQ2/MXFP4 和 MXFP4/MXFP4 组合。激活采用 K32 分组的 MXFP8（E4M3 数据与 E8M0 scale），输入和 SwiGLU 中间结果动态量化，层间保持 BF16。算子直接消费压缩表示，无需将全部专家展开为常驻 BF16 权重。

格式依据：[VQ2/MXFP4 权重导出规范](../vllm-ascend-vq2a8/docs/vq2a8/vq2_mixed_gs32_export_spec_20261112.md)。

## 2. 基于量化配置与 Scheme 的分层扩展

采用模型级配置与层级量化方案分离的方式接入 VQ：`AscendVQ2A8Config` 管理格式、权重库存和运行约束，`AscendGS32FusedMoEScheme` 实现专家参数准备和计算接入，再由公共量化适配器对接标准模型层接口。服务、调度、模型主体和公共 MoE 流程继续复用框架能力，VQ 特有逻辑按量化类型分发，减少对公共流程的侵入，也便于独立维护权重格式与计算实现。

## 3. 完整 FFN 融合与公共通信衔接

将 GateUp、SwiGLU、中间激活量化和 Down 合并为一次完整 FFN 算子调用，在算子内部完成压缩权重消费及中间计算，减少多个独立算子的启动和中间数据读写。框架侧仍使用公共 Dispatch/Combine 组织专家输入与输出，通过统一的专家计数、激活和 scale 接口连接 AllGather、MC2 与融合计算，保留通信路径选择的灵活性。

## 4. 完整专家常驻与图执行资源管理

采用完整专家 EP 放置和加载时一次性布局转换，按本地逻辑专家顺序构建常驻 bank，并在转换后释放临时源参数，减少重复权重驻留和前向重排。Decode 图执行使用稳定的权重、元数据及缓冲区生命周期，Prefill 沿用 eager 路径；同时结合图桶容量、KV 预算、预热状态恢复和按配置启用的有效性检查，协调多卡通信、图回放与推理状态管理。
