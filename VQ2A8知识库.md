# VQ2A8 Wiki 首页

本地源码：`C:\code\vllm-ascend-vq2a8`。

VQ2A8 在现有 DeepSeek-V4 框架中接入 VQ2/MXFP4 混精专家，包含权重加载与打包、完整 FFN 算子，以及公共 MoE 通信和 Runner 的适配。DSV4 模型主体、DSpark 框架及 PD connector 复用既有能力。

## 文档导航

先读[框架接入模块汇总](VQ2A8模块汇总.md)，了解五个模块的调用关系和关键类，再按需要查阅专题。各文档标明自己的源码快照；启动默认值与支持条件以对应版本的运行时文档和代码为准。

| 文档 | 内容 |
| --- | --- |
| [框架接入模块汇总](VQ2A8模块汇总.md) | 架构正文：权重加载、路由、专家计算、运行时和公共路径调用图，以及关键类职责。 |
| [关键技术方案](code/VQ2A8关键技术方案.md) | VQ2/MXFP4 编码、MXFP8 激活和完整专家常驻方案。 |
| [DeepSeek-V4 模型结构与类关系](model/DeepSeek-V4模型结构.md) | 语言模型封装、Decoder、Attention、MoE 的继承和组合关系。 |
| [DeepSeek-V4.1-Flash 超参数速查](research/DeepSeek-V4.1-Flash超参数速查.md) | 采样温度、Top-p、Top-k、生成长度与量化精度对比设置。 |
| [DeepSeek-V4.1-Flash 模型结构与 Prefill 补算](model/DeepSeek-V4.1-Flash模型.md) | 40 层主干、跨层复用、分层检索、缓存估算与 SWA 窗口补算。 |
| [DeepSeek-V4.1-Flash CSA2 结构与昇腾执行时间线](model/DeepSeek-V4.1的CSA2.md) | 55 条算子时间线、多流重叠、C2 压缩投影与优化待办。 |
| [C4 attention 详细结构](model/DSV4的C4注意力详细结构.md) | C4 子流程、算子与代码对应、采样耗时及遗留事项。 |
| [启动与权重加载流程](code/VQ2A8权重加载.md) | 量化配置、checkpoint 库存、参数加载与打包。 |
| [MoE 路由接入与调用关系](code/VQ2A8路由.md) | 选专家、AllGather/MC2 分发、激活与 scale 接口、结果合并。 |
| [专家计算调用适配](code/VQ2A8专家计算.md) | 权重对象、完整 FFN 调用、输入输出契约与量化诊断。 |
| [运行时接入与修改清单](code/VQ2A8运行时.md) | 启动、预热、图与 KV 内存、量化诊断、并行及 DSpark。 |
| [Prefill 预热](code/VQ2A8预填充预热.md) | fresh-prefill 预热入口、KV 使用和状态恢复。 |
| [配套公共路径修改](code/VQ2A8公共路径修改.md) | DSV4 KV、Attention 输入复用、原生绑定和内存分配适配。 |
| [历史 profiling](history/vq2) | 旧版本采样、性能演进记录与提取脚本，不代表当前实现或性能。 |

## 关键文件目录树

以下保留 VQ 分支 `166a61cd1` 的主要文件快照，路径以 `vllm_ascend/` 为根；括号内是与 VQ 接入相关的职责。调用过程和类成员统一见模块汇总，后续变更见专题文档。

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

原生完整 FFN 位于 [csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz](../vllm-ascend-vq2a8/csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz)；配套入口见 [tools](../vllm-ascend-vq2a8/tools)、[tests](../vllm-ascend-vq2a8/tests) 和 [docs/vq2a8](../vllm-ascend-vq2a8/docs/vq2a8)。

## 历史修改规模（固定快照）

比较范围：官方 vLLM Ascend v0.30.0 基线 `0c002b4b4` → VQ 分支 `166a61cd1`。以下为既有统计的保留记录，本次未重新计算，不能视为当前分支的修改规模。

仅统计 `vllm_ascend/` 下的框架生产代码，排除 `csrc/`、Triton 算子实现、测试、工具和文档。行数是两个固定提交间的 Git 文本差异，包含注释和空行；按主要职责归类，不重复计数。

| 领域 | 修改文件数 | 新增行 | 删除行 | 变动合计 |
| --- | ---: | ---: | ---: | ---: |
| 权重与量化接入 | 13 | 1,564 | 40 | 1,604 |
| 专家计算调用适配 | 2 | 355 | 0 | 355 |
| 输入输出与路由适配 | 15 | 430 | 39 | 469 |
| 运行时接入 | 15 | 1,207 | 59 | 1,266 |
| 配套公共路径修改 | 8 | 207 | 27 | 234 |
| **合计** | **53** | **3,763** | **165** | **3,928** |

净增加 **3,598 行**。前四类 VQ 接入合计 45 个文件、变动 3,694 行；公共路径配套修改单列，便于区分量化专家接入与公共行为变化。
