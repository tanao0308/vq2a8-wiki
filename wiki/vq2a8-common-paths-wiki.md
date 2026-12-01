# VQ2A8 公共路径适用条件与边界

[模块汇总](../vq2a8-module-summary-wiki.md) · [分支总览](../vq2a8-wiki.md)

公共路径概括与条件流程图统一见模块汇总。本文保留具体兼容条件、辅助代码调用边界和公共修改归属。统计范围沿用官方基线 `0c002b4b4` → `166a61cd1`；关于未发现调用的结论仅限记录时的仓库静态搜索。

## 1. DSV4 Attention 的 KV dtype 与布局

相关入口：[dsa_attn_kv_plan.py](../../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_attn_kv_plan.py)、[models/layer/attention/layer.py](../../vllm-ascend-vq2a8/vllm_ascend/models/layer/attention/layer.py) 和模型中的 [deepseek_v4/model.py](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py)。

在支持 DSV4 compressed cache 的 A5 路径，`auto` 对应 FP8 attention plan 时，函数返回 E4M3；显式 BF16 走 BF16。其他硬件仍调用上游通用 dtype 解析器。TurboQuant 使用独立分支。

`DSAAttention.get_kv_cache_spec()` 根据实际推导的 FP8 dtype 决定压缩缓存的额外行宽，目的是让**缓存分配格式与所选 attention 算子一致**。这里涉及 Attention KV，不能与路由专家的 VQ2 权重混为一谈，也不意味着 KV 变成 2 bit。

## 2. 两组 Attention 投影复用量化输入

普通思路是两个投影各自对同一个 BF16 输入做 MXFP8 动态量化。兼容时可以只量化一次，让两个投影分别消费同一份 E4M3 输入和 scale：

判断集中在 `CVLinearWrapper.can_share_mxfp8_input()`：两侧要使用兼容的动态 MXFP8 方法、K32 分组、相同 scale 算法和输入宽度，不能绕过必要通信或 TP 输入补齐；权重类型、bias 返回约定等也要满足检查。只看“两个投影都是 FP8”不足以确认可以共享。

### Q-A / KV

`AscendDSAImpl` 在 `write_swa_cache`、输入 BF16 且二维、两个 wrapper 兼容时，将同一份量化结果分别交给 `cv_wq_a.matmul()` 和 `cv_wkv.matmul()`。不满足条件继续使用各自原路径。

### Q-B / indexer

对于符合条件的压缩 attention（代码要求 `compress_ratio == 4`、indexer 存在且没有跳过 Top-K），先量化 `qr`，Q-B 投影使用这份数据；随后 indexer 的 `cv_wq_b` 在接收到 E4M3 `qr`、scale 且投影兼容时复用它。条件不满足时保留原流程。

这是公共 Attention 的输入复用优化，目的在于减少重复量化；不改变路由专家选取逻辑。实际精度和性能效果需在目标 NPU 验证。

## 3. DSpark SWA 索引

`dsa_v1.py` 中两处 `build_dspark_swa_indices()` 调用增加 `use_logical_indices=True`，让对应 DSpark attention metadata 使用序列内逻辑位置。该修改属于 DSpark attention 配套，触发条件是进入相应 DSpark metadata 路径；不能把它理解成所有 attention 请求都会新增索引转换。

## 4. 小 query head 数的 FP8 shared-KV 封装

`dsa_kv_quant.py` 的函数意图是适配某些 FP8 shared-KV 算子对 query head 数的约束：少于 64 个 head 时补齐输入和可选 sinks，算子返回后裁回本 rank 的原始 head 数；metadata 函数使用相同的补齐后 head 数。非目标布局会报错。

但对当前工作树做 `rg` 静态搜索，除文件自身定义外，**未找到生产代码导入或调用这两个函数**。因此这里应视作待核实的辅助代码，而不是已经确认执行的 VQ/原模型主路径；动态加载或仓库外调用还需要另外确认。该文件是否可以删除也应结合外部接口、历史版本及测试核实。

## 5. worker 内原生算子注册与 CaMem 延迟加载

`require_deepseek_v4_native_ops()` 在执行模型的进程中准备自定义算子环境、导入 `vllm_ascend_C`，并检查 DSV4 所需算子的名称和 `PrivateUse1` 实现。模型构建时，GS32 或具备 DSV4 compressed-cache 硬件能力时会调用它。原始 checkpoint 在满足硬件条件时也可能经过这段检查。

`camem.py` 的 `_get_camem_extension()` 则把原本模块加载时导入扩展的操作延后到 CaMem 分配器实际使用时，以避免普通 worker 提前触发无关算子注册；若实际需要 allocator 却缺少扩展，会在使用时报告错误。这是公共导入顺序和错误暴露时机的变化。VQ 的配置约束本身仍可能不允许 sleep mode，不能仅因 CaMem 存在就推断 VQ 支持 sleep。

## 关联的公共改动

总 wiki 的分类按文件主要职责统计。下列也可能影响原模型或公共执行行为，但被计入其他类别或位于统计范围外：

- `worker/worker.py` 的 non-KV 内存统计及图预算：见[运行时文档](vq2a8-runtime-wiki.md)。
- 公共 MoE router 的 FP32、hash / sqrtsoftplus 和输出缩放相关修改：见[路由文档](vq2a8-routing-wiki.md)。
- `csrc/aclnn_torch_adapter/op_api_common.h` 中 workspace 生命周期修复，以及 attention metadata 原生算子相关改动：属于 `csrc/`，不在框架八文件统计中。

因此，比较同一 VQ 分支中的原始 checkpoint 与 VQ checkpoint，不能自动等同于比较未修改官方分支与 VQ 分支。

## 验证边界

上述结论来自代码和固定提交差异的静态梳理；注册检查、CPU 测试或本文中的调用关系都不等于目标 NPU 的数值、图回放、PD/DSpark、显存和性能验收。`dsa_kv_quant.py` 的“未发现调用”也仅限当前仓库静态搜索，不排除动态或仓库外调用。
