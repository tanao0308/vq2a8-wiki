# VQ2A8 分支结构与关键类

本地源码：`C:\code\vllm-ascend-vq2a8`。以下链接指向本地项目。
比较范围：官方 vLLM Ascend v0.30.0 基线 `0c002b4b4` → VQ 分支快照 `166a61cd1`。

核心改动是接入 VQ2/MXFP4 混精专家：新增权重格式与加载、完整 FFN 算子，并适配 MoE 通信和 Runner。DSV4 模型主体、DSpark 框架及 PD connector 已存在于基线。

专题文档：

- [框架接入模块汇总](vq2a8-module-summary-wiki.md)：概括启动与权重加载、路由、专家计算、运行时及公共路径五个模块。
- [关键技术方案](wiki/vq2a8-key-technical-solutions-wiki.md)：VQ2/MXFP4 混合量化示意与框架层完整专家常驻方案。
- [DeepSeek-V4 模型结构与类关系](wiki/deepseek-v4-model-structure.md)：语言模型封装、Decoder、Attention、MoE 的继承和组合关系。
- [启动与权重加载流程](wiki/vq2a8-weight-loading-wiki.md)：量化配置、checkpoint 库存、参数加载与打包。
- [MoE 路由接入与调用关系](wiki/vq2a8-routing-wiki.md)：选专家、token 分发、VQ 专家计算和结果合并。
- [专家计算调用适配](wiki/vq2a8-expert-compute-wiki.md)：权重对象、FFN 算子接入、输入准备和有效性检查。
- [运行时接入与修改清单](wiki/vq2a8-runtime-wiki.md)：启动、预热、图和 KV 内存、有效性检查、并行及 DSpark。
- [配套公共路径修改](wiki/vq2a8-common-paths-wiki.md)：DSV4 KV、Attention 输入复用、原生绑定和内存分配适配。
- [DSV4 attention 输出拷贝消除（Task 132224）](wiki/dsv4-attention-output-copy-optimization.md)：独立记录中间结果拷贝的代码证据、候选方案及待验证条件。

## 关键文件目录树

以源码中的 `vllm_ascend/` 为根，按本文记录的 `166a61cd1` 快照列出主要文件；括号内是与 VQ 接入相关的职责，并非文件全部功能。`csrc/`、测试和工具位于根目录之外，未列入此树。

```text
vllm_ascend/
├── platform.py                         # 注册 VQ2A8 量化配置入口
├── ascend_forward_context.py           # 按配置与容量选择 AllGather/MC2 通信
├── attention/
│   ├── dsa_attn_kv_plan.py             # 对齐 DSV4 KV dtype 与缓存规划
│   ├── dsa_kv_quant.py                 # FP8 shared-KV attention 的小 query head 适配
│   └── dsa_v1.py                       # 复用兼容投影的量化输入
├── model_loader/
│   └── weight_utils.py                 # 规范化 DSV4 checkpoint 权重名称
├── models/
│   └── deepseek_v4/
│       ├── model.py                    # 绑定库存，创建模型并分流加载权重
│       ├── dspark.py                   # 适配 DSpark draft 辅助状态
│       ├── draft_basis.py              # 恢复 draft 所需的辅助状态基变换
│       ├── indexer.py                  # 适配 indexer 的量化输入复用
│       └── native_ops.py               # 检查 DSV4 所需原生算子绑定
├── ops/
│   ├── cv_linear.py                    # 让兼容投影复用已准备的量化输入
│   ├── fused_moe/
│   │   ├── routed_experts.py           # 衔接路由专家与量化计算方法
│   │   ├── moe_mlp.py                  # 组织 MoE MLP 的 VQ 计算路径
│   │   ├── moe_comm_method.py          # 组织 MoE 分发与合并通信
│   │   ├── token_dispatcher.py         # 分发 token，传递激活、scale 和 padding
│   │   ├── shared_experts.py           # 共享专家激活量化融合及多流重叠
│   │   ├── vq2a8_gs32.py              # 持有专家 bank，组织完整 FFN 和检查
│   │   ├── vq2a8_gs32_activation.py   # 调用激活准备与输出收尾检查
│   │   ├── vq2a8_gs32_routes.py       # 准备专家计数和有效行 metadata
│   │   └── router/
│   │       ├── fused_topk_router.py     # 适配 Top-K 路由计算
│   │       └── grouped_topk_router.py   # 适配分组路由与归一化语义
│   └── triton/activation/
│       ├── vq2a8_gs32.py              # 设备侧激活量化、padding 与状态处理
│       └── vq2a8_gs32_routes.py       # 设备侧专家计数与有效行处理
├── quantization/
│   ├── __init__.py                      # 延迟导入量化配置类
│   ├── method_adapters.py               # 对接通用 Linear/MoE 量化接口
│   ├── vq2a8_gs32_runtime.py           # 检查完整 FFN 算子注册与运行产物
│   ├── configs/
│   │   └── vq2a8_config.py             # 解析权重库存并选择量化方案
│   └── methods/w2a8/
│       ├── vq2a8_gs32.py              # 创建、加载和处理专家权重
│       ├── vq2a8_gs32_format.py       # 定义专家权重字段与格式转换
│       ├── vq2a8_gs32_full_ffn_layout.py  # 打包 FFN bank 与精度 bitmap
│       ├── vq2a8_gs32_ep.py           # 按 EP rank 放置完整专家
│       ├── vq2a8_gs32_contract.py     # 校验 checkpoint 格式与执行约束
│       ├── vq2a8_gs32_startup.py      # 校验并保存启动配置状态
│       └── vq2a8_gs32_dspark.py       # 校验并适配 VQ target 与 draft
└── worker/
    ├── worker.py                        # 对接模型加载、KV 预算与预热
    ├── model_runner_v1.py               # MRV1 执行与同步有效性检查
    └── v2/
        ├── model_runner.py              # MRV2 加载、前向、采样与检查接入
        ├── quantization_validity.py     # 包装异步输出并检查量化状态
        ├── aclgraph_utils.py            # 适配 ACL 图执行
        └── graph_memory.py              # 测量特定 GS32 配置的额外图内存
```

## 框架侧修改规模与主要文件

以下只统计 `vllm_ascend/` 下的框架生产代码，排除全部 `csrc/`、Triton 算子实现，以及测试、工具脚本和文档。行数采用上述两个固定提交间的 Git 文本差异，包含注释和空行；按文件主要职责归类，跨职责文件不重复计数。这里统计的是最终快照差异，不是历次提交改动行数的累加。

| 领域 | 修改文件数 | 新增行 | 删除行 | 变动合计 |
| --- | ---: | ---: | ---: | ---: |
| 权重与量化接入 | 13 | 1,564 | 40 | 1,604 |
| 专家计算调用适配 | 2 | 355 | 0 | 355 |
| 输入输出与路由适配 | 15 | 430 | 39 | 469 |
| 运行时接入 | 15 | 1,207 | 59 | 1,266 |
| 配套公共路径修改 | 8 | 207 | 27 | 234 |
| **合计** | **53** | **3,763** | **165** | **3,928** |

净增加 **3,598 行**。前四类 VQ 接入合计 45 个文件、变动 3,694 行；公共路径配套修改单列，便于区分量化专家接入与公共行为变化。以下每类列出主要文件，未列出的注册、小型接口和辅助文件仍包含在该类统计内。

### 权重与量化接入

| 主要文件（均位于 `vllm_ascend/`） | 主要修改 |
| --- | --- |
| [quantization/configs/vq2a8_config.py](../vllm-ascend-vq2a8/vllm_ascend/quantization/configs/vq2a8_config.py) | 注册 VQ2A8 配置，绑定 checkpoint 库存，校验支持范围，为 MoE/Linear 选择量化方法 |
| [quantization/methods/w2a8/vq2a8_gs32.py](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py) | 专家参数创建、逐字段加载、完整性校验、加载后打包与源参数释放 |
| [quantization/methods/w2a8/vq2a8_gs32_format.py](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_format.py) | 定义 source-v3 权重字段、shape/dtype、参数命名和格式转换规则 |
| [quantization/methods/w2a8/vq2a8_gs32_full_ffn_layout.py](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_full_ffn_layout.py) | 生成完整 FFN 常驻 bank、Gate/Up 交错布局和 W2/W4 精度 bitmap |
| [models/deepseek_v4/model.py](../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py) | 模型构建前绑定库存，适配 safetensors 搜索与参数加载，保留 router 精度及输出缩放语义 |

### 专家计算调用适配

此类只有两个文件，均为框架封装；底层矩阵乘、SwiGLU 和量化 kernel 不计入本类。

| 主要文件（均位于 `vllm_ascend/`） | 主要修改 |
| --- | --- |
| [ops/fused_moe/vq2a8_gs32.py](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32.py) | `GS32ExpertWeights` 持有专家 bank，组织输入准备、完整 FFN 调用和收尾检查，管理图捕获张量生命周期；`_GroupedFullFFNOps` 对接 Torch 算子接口 |
| [quantization/vq2a8_gs32_runtime.py](../vllm-ascend-vq2a8/vllm_ascend/quantization/vq2a8_gs32_runtime.py) | 检查原生算子注册和 schema，记录运行库产物信息 |

### 输入输出与路由适配

| 主要文件（均位于 `vllm_ascend/`） | 主要修改 |
| --- | --- |
| [ops/fused_moe/vq2a8_gs32_activation.py](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32_activation.py) | BF16/已量化激活的接口校验与准备调用，组织输出、padding 和中间 scale 的收尾检查 |
| [ops/fused_moe/vq2a8_gs32_routes.py](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32_routes.py) | 准备专家计数、路由有效性及有效行 metadata，利用完整本地专家顺序省去额外重排 |
| [ops/fused_moe/token_dispatcher.py](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/token_dispatcher.py) | 适配 AllGather/MC2 的激活、scale 和 padding 传递 |
| [ascend_forward_context.py](../vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py) | 按 GS32 并行配置、硬件和 token 容量选择 AllGather/MC2，调整 MC2 mask 容量 |
| [ops/fused_moe/shared_experts.py](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/shared_experts.py) | 接入共享专家 SwiGLU/MXFP8 量化融合及共享专家流重叠执行 |

### 运行时接入

| 主要文件（均位于 `vllm_ascend/`） | 主要修改 |
| --- | --- |
| [worker/v2/model_runner.py](../vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py) | MRV2 加载、预热、前向和采样接入，管理 validity pending 状态，将支持路径的检查移交原生异步输出 |
| [worker/v2/quantization_validity.py（快照源码）](https://github.com/tanao0308/vllm-ascend-vq2a8/blob/166a61cd15eeac6e433decbc17857a8e3a008069/vllm_ascend/worker/v2/quantization_validity.py) | 汇总各 TP rank 检查结果、保存每步快照，复用输出拷贝流，在输出交付前检查并保留失败状态 |
| [worker/model_runner_v1.py](../vllm-ascend-vq2a8/vllm_ascend/worker/model_runner_v1.py) | MRV1 的量化状态初始化、前向结果校验和图执行适配，保留同步检查 |
| [worker/v2/graph_memory.py](../vllm-ascend-vq2a8/vllm_ascend/worker/v2/graph_memory.py) | 为特定 GS32 MRV2 自动 KV 配置测量额外 decode 图内存，并恢复测量期间的状态 |
| [worker/worker.py](../vllm-ascend-vq2a8/vllm_ascend/worker/worker.py) | 对接图内存预算、KV 内存规划与启动预热 |
| [quantization/methods/w2a8/vq2a8_gs32_dspark.py](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_dspark.py) | 校验 VQ target 与独立 draft 的组合配置，适配 draft 来源和图执行配置；此类还包括 EP 放置与启动约束文件 |

### 配套公共路径修改

这些文件的修改可能同时影响原始模型路径，因此单独列出。

| 主要文件（均位于 `vllm_ascend/`） | 主要修改 |
| --- | --- |
| [attention/dsa_attn_kv_plan.py](../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_attn_kv_plan.py) | 对齐 A5 DeepSeek-V4 的 auto KV dtype 与 attention 缓存规划 |
| [attention/dsa_kv_quant.py](../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_kv_quant.py) | FP8 shared-KV attention 小 query head 数补齐辅助；当前源码未发现生产调用点 |
| [attention/dsa_v1.py](../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py) | 在兼容条件下复用 Q/KV、query/indexer 投影的量化输入 |
| [ops/cv_linear.py](../vllm-ascend-vq2a8/vllm_ascend/ops/cv_linear.py) | 让兼容投影消费预先准备的量化输入，减少重复量化 |
| [models/deepseek_v4/native_ops.py](../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/native_ops.py) | 在 worker 中检查 DeepSeek-V4 必需的原生算子绑定 |

## 模块与目录分工

### 1 量化配置

[quantization/configs/](../vllm-ascend-vq2a8/vllm_ascend/quantization/configs)：决定哪些层使用 VQ，以及允许怎样运行。
`vq2a8_config.py` 的 **AscendVQ2A8Config** 读取权重库存、校验运行配置；`get_quant_method()` 为 MoE 选择 `VQ2A8_GS32`，普通 Linear 使用已有 FP8 或非量化实现。PD 和异步调度的配置放行也在这里。

### 2 权重格式与加载方案

[quantization/methods/w2a8/](../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8)：把 checkpoint 张量变成可执行的专家权重。
核心类 **AscendGS32FusedMoEScheme** 负责创建参数、加载与校验，打包后释放中间 source 参数。

| 文件 | 职责 |
| --- | --- |
| `vq2a8_gs32.py` | scheme 主体，衔接加载、打包和标准 MoE 执行接口 |
| `vq2a8_gs32_format.py` | `GS32ProjectionSpec` 定义索引、codebook、scale 的格式，拒绝旧 `.perm` |
| `vq2a8_gs32_full_ffn_layout.py` | `build_full_ffn_bank()` 生成常驻 zN 字节布局，交错 Gate/Up tiles，生成精度 bitmap |
| `vq2a8_gs32_ep.py` | `GS32ExpertPlacement` 按 EP rank 分配完整专家，专家矩阵内部不做 TP 分片 |
| `vq2a8_gs32_contract.py`、`vq2a8_gs32_startup.py` | 格式、图模式和启动配置检查 |
| `vq2a8_gs32_dspark.py` | 适配 VQ target 与独立原始 FP8/FP4 draft 的配置和图桶 |

### 3 DSV4 模型接入

[models/deepseek_v4/](../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4)：连接模型结构、加载器和量化方案。
`model.py` 的 **AscendDeepseekV4ForCausalLM** 在建模前绑定 checkpoint，加载时分流专家、普通参数和 MTP 字段；**DeepseekV4MoE** 将量化配置传给专家模块，并保留 router 精度及正确的输出缩放顺序。
`dspark.py`、`draft_basis.py` 适配 draft 辅助状态，`native_ops.py` 检查原生算子。模型文件负责连接，VQ 计算在 ops 和 csrc 中执行。

### 4 MoE 运行时与通信

[ops/fused_moe/](../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe)：完成“选择专家 → 分发 token → 专家 FFN → 合并结果”。Fused 表示融合执行优化，整个流程仍由多个算子和通信步骤组成。

| 文件或子目录 | 职责 |
| --- | --- |
| `routed_experts.py`、`moe_mlp.py` | `AscendRoutedExperts` 衔接量化方法，`apply_moe_mlp()` 增加 VQ 计算分支 |
| `router/` | Top-K 专家选择，调整 FP32 sqrtsoftplus、hash routing 和归一化语义 |
| `token_dispatcher.py`、`moe_comm_method.py` | AllGather、MC2 分发与合并 |
| `vq2a8_gs32.py` | **GS32ExpertWeights** 持有 bank，管理图捕获 Tensor 生命周期，组织完整 FFN 调用与有效性状态 |
| `vq2a8_gs32_activation.py`、`vq2a8_gs32_routes.py` | 激活准备、专家 token 数和有效行检查 |
| `shared_experts.py` | **AscendSharedExperts** 适配 SwiGLU 与 MXFP8 量化融合、重叠执行 |

`methods/w2a8` 准备权重，这里使用权重。AllGather 在分发后量化 BF16 输入；MC2 消费分发阶段生成的 FP8 和 scale。通信选择在 [ascend_forward_context.py](../vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py)：VQ 默认回退 AllGather，满足硬件、容量条件且无 DSpark 时可选 MC2。

### 5 Triton 辅助计算

[ops/triton/activation/](../vllm-ascend-vq2a8/vllm_ascend/ops/triton/activation)：执行设备侧的激活与路由辅助 kernel。
`vq2a8_gs32.py` 按 K32 准备 FP8 激活和 scale，处理 padding、非有限值并写有效性状态；`vq2a8_gs32_routes.py` 处理专家计数和有效行。上层 fused_moe 负责检查和调用，这里执行设备计算。

### 6 原生完整 FFN 算子

[csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/](../vllm-ascend-vq2a8/csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz)：一次公开调用完成 `GateUp → SwiGLU → 中间 MXFP8 量化 → Down`，按 bitmap 选择 W2/W4 组件。这里的 Gate 是 FFN 投影，与 router 选专家不同。

| 子目录或接口 | 职责 |
| --- | --- |
| `op_api/` | ACLNN 参数检查、workspace 规划和 stream 提交 |
| `op_host/` | 算子定义、形状推导和 tiling 分块规划 |
| `op_kernel/arch35/components/` | GateW2、GateW4、DownW2、DownW4 的 Cube/Vector 计算 |
| `examples/`、`tests/` | 算子精度、性能和接口测试 |

[csrc/torch_binding.cpp](../vllm-ascend-vq2a8/csrc/torch_binding.cpp) 注册 Torch NPU 接口，`torch_binding_meta.cpp` 提供形状推导；算子目录的 `DenseNdTensor` 负责 ACL 描述符适配。

### 7 Runner 与图执行

[worker/](../vllm-ascend-vq2a8/vllm_ascend/worker)：将 VQ 接入加载、预热、执行和采样循环。
`model_runner_v1.py`、`v2/model_runner.py` 的 **NPUModelRunner** 绑定整模型有效性状态，每步清零、各层写入。MRV1 保留同步检查；MRV2 的 DP1 生成路径通过 `v2/quantization_validity.py` 保存每步快照，复用原生输出拷贝流，在 `get_output()` 交付结果前检查。该路径不依赖是否开启异步调度；DP 多实例、dummy/profile 等路径仍保留同步检查。
`v2/aclgraph_utils.py`、`v2/graph_memory.py` 处理图执行及特定 GS32 MRV2 自动 KV 配置的额外图内存测量；PD、DP、DSpark 等组合不走同一测量路径。`worker.py` 衔接内存预算和预热。

### 8 Attention 配套适配

[attention/](../vllm-ascend-vq2a8/vllm_ascend/attention) 与 [models/layer/attention/](../vllm-ascend-vq2a8/vllm_ascend/models/layer/attention)：对齐 A5 auto KV dtype 与 attention plan，并适配投影量化复用。
主要看 `dsa_attn_kv_plan.py`、`dsa_v1.py` 和 [ops/cv_linear.py](../vllm-ascend-vq2a8/vllm_ascend/ops/cv_linear.py)，后两者使相容的 Q/KV、query/indexer 投影共享输入 MXFP8 量化。相关修改也涉及 DSV4 的 `indexer.py`。

### 9 注册与开发工具

| 位置 | 职责 |
| --- | --- |
| [platform.py](../vllm-ascend-vq2a8/vllm_ascend/platform.py)、`quantization/__init__.py` | 注册 `vq2a8` 量化入口 |
| [model_loader/](../vllm-ascend-vq2a8/vllm_ascend/model_loader) | 共享 DSV4 checkpoint 到模型参数的名称映射 |
| [quantization/vq2a8_gs32_runtime.py](../vllm-ascend-vq2a8/vllm_ascend/quantization/vq2a8_gs32_runtime.py) | 加载并检查原生 FFN 算子注册，记录运行库信息 |
| [tools/](../vllm-ascend-vq2a8/tools) | checkpoint 检查、转换、重打包、启动、精度评测和性能分析 |
| [tests/](../vllm-ascend-vq2a8/tests)、[docs/vq2a8/](../vllm-ascend-vq2a8/docs/vq2a8) | CPU/NPU 测试，以及格式、运行约束和验证文档 |

## 加载与执行关系

加载：`bind_checkpoint()` 建库存 → 模型分流张量 → scheme 校验打包 → `GS32ExpertWeights` 持有 bank。
执行：router 选 Top-K → dispatch → FP8 激活与完整 FFN → combine → Runner 采样与输出。同步路径在采样前校验；MRV2 支持的异步校验路径先保存检查快照，再采样，在原生输出等待完成后校验并交付结果。

VQ2 索引负载约为每标量 2 bit，另存 codebook 和 scale；支持 W2/W2、W2/W4、W4/W4 三种 GateUp/Down 配对。A8 指专家 FP8 激活，框架外部 hidden states 和专家输出仍为 BF16，KV cache 不因 VQ2 变成 2 bit。

## PD 异步调度与边界

- **PD**：配置层解除 `kv_transfer_config` 拒绝，复用基线 connector；`distributed/` 相对基线无净修改。
- **异步调度**：配置层已放行，`tools/serve_vq2a8.py` 可透传 `--async-scheduling`，默认同步。配置放行不等于完成 PD/异步的 NPU 集成验收。
- **并行边界**：TP2/DP1 配 EP2，每卡持有部分完整专家；PP/PCP/DCP 为 1。LoRA、EPLB、专家矩阵 TP 分片和 offload/sleep 仍受限。
- **公共路径**：router、attention 及 `csrc/aclnn_torch_adapter/op_api_common.h` 的 workspace 生命周期修复，也可能影响原始模型，性能比较需区分这些变化与权重压缩收益。

源码阅读顺序：**AscendVQ2A8Config → AscendGS32FusedMoEScheme → GS32ExpertWeights → 完整 FFN kernel → NPUModelRunner**。
