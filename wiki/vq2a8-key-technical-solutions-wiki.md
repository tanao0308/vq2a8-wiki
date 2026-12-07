# VQ2A8 关键技术方案

[分支总览](../vq2a8-wiki.md) · [框架接入模块汇总](../vq2a8-module-summary-wiki.md)

本文围绕 DeepSeek-V4-Flash-0731 的 VQ2A8 接入，选取 VQ2/MXFP4 混合量化和完整专家常驻两个关键技术方案。格式依据为 source-v3 权重导出规范，框架实现对照本地 `vllm-ascend-vq2a8` 源码。

## 1. VQ2/MXFP4 混合权重量化与 MXFP8 激活计算

### 方案设计

针对 MoE 路由专家权重体积大、推理时权重访存开销高的问题，采用 VQ2 向量量化压缩专家权重。逻辑权重按输出行 N、输入列 K 组成 32×32 块，每块配置包含 16 个二维向量的独立码本，码本分量以 FP8 E4M3FN 保存。每个码字对应同一输入列上相邻两个输出行的权重分量，逐行 scale 用于恢复各分量的幅值，交付时保存对应的 4-bit 索引。

一个索引表示两个权重分量，因此索引负载平均为 2 bit/权重。码本和逐行缩放系数单独存储，实际权重体积还包括这些辅助数据。离线量化工具完成码本求解、校准与混精选择，推理框架读取量化产物。

![VQ2 编码示例与混精推理计算](../graph/vq2a8_quantization.png)

[查看 SVG 矢量图](../graph/vq2a8_quantization.svg)

图中数值仅用于说明编码关系。一个压缩字节 `0xA3` 的低 4 bit 为 3，高 4 bit 为 10，两次查表得到同一输入列、连续四个输出行的四个权重分量，再分别乘对应行的 scale。逻辑恢复关系为

```text
q = 该权重对的 4-bit 索引
W_hat[n, j]   = codebook[q, 0] × scale[n]
W_hat[n+1,j]  = codebook[q, 1] × scale[n+1]
```

码本按当前 32×32 块选取，`scale` 从 `out_dim_scale` 解码。交付字段为 `packed_indices`、`codebooks` 和 `out_dim_scale`。

### 混精与计算衔接

为兼顾压缩与模型精度，部分专家投影可采用 MXFP4，使用 E2M1 权重与沿 K 维每 32 个元素共享的 E8M0 scale。当前完整 FFN 路径支持以下 GateUp/Down 配对，具体分配由离线产物确定。

| GateUp | Down |
| --- | --- |
| VQ2 | VQ2 |
| VQ2 | MXFP4 |
| MXFP4 | MXFP4 |

推理输入激活采用 K32 分组的 MXFP8，使用 E4M3 数据与 E8M0 scale。完整 FFN 算子消费压缩权重，完成 GateUp、SwiGLU、中间 MXFP8 量化和 Down，返回 BF16 专家输出。权重在计算时按需解码，专家以压缩表示常驻，层间数据保持 BF16。

该方案降低专家权重的存储和读取量，并通过融合计算减少中间结果读写。模型精度通过任务评测验证，显存与性能收益通过目标 NPU 环境中的对照测试确认。

格式与计算细节见 [权重导出规范](../../vllm-ascend-vq2a8/docs/vq2a8/vq2_mixed_gs32_export_spec_20261112.md) 和 [专家计算接口](vq2a8-expert-compute-wiki.md)。

## 2. 框架层完整专家常驻与加载时布局转换

### 方案设计

针对压缩权重的磁盘格式与融合算子运行布局不同的问题，在模型加载阶段完成权重校验、专家归属映射和布局转换，为每层构建常驻权重 bank。运行时直接复用已准备的数据，将转换开销集中到启动阶段。

框架通过 `AscendVQ2A8Config` 解析量化配置与权重清单，`AscendGS32FusedMoEScheme` 接入框架的参数创建、加载和后处理接口。各 EP rank 按全局专家编号选择自身负责的完整专家，保留专家矩阵的全部输入和输出维度。单卡持有本卡所需专家，多卡通过公共 Dispatch/Combine 完成 token 分发与结果合并。

### 加载与执行流程

1. **识别与校验**。从 checkpoint 索引建立权重清单，识别各专家 GateUp/Down 的量化类型，检查字段完整性、dtype 和 shape。
2. **确定专家归属**。按 EP rank 的连续专家区间，将全局专家编号映射为本地逻辑编号，并加载所属专家的完整投影。
3. **一次性构建 bank**。`build_full_ffn_bank()` 按本地专家顺序打包权重与辅助表，完成 Gate/Up 块交错和所需的 MXFP4 布局转换，同时生成 GateUp/Down 的 W4 精度位图。该步骤保持既有量化结果。
4. **转交存储所有权**。将 bank 注册为模型 buffer，释放临时源参数，建立 `GS32ExpertWeights` 执行对象。
5. **复用常驻资源**。每轮将路由后的激活、scale 和专家 token 计数交给完整 FFN 算子。Decode 图捕获时持有相关 Tensor，保证回放期间引用的资源有效。

```text
checkpoint → 配置与字段校验 → EP 专家归属
           → 加载本地完整专家 → 布局转换与 bank 打包
           → 释放临时源参数 → Dispatch → 完整 FFN → Combine
                                     ↑
                                复用常驻 bank
```

该方案将权重生命周期统一到加载和运行阶段，减少重复驻留与逐轮布局整理，并为图回放提供稳定的权重资源。启动打包期间，源参数与目标 bank 会短暂共存，显存规划需覆盖这段峰值；单卡容量和多卡端到端性能分别按部署形态验证。

实现位置见 [EP 专家归属](../../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_ep.py)、[bank 构建](../../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_full_ffn_layout.py)、[加载后处理](../../vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py) 和 [执行资源管理](../../vllm-ascend-vq2a8/vllm_ascend/ops/fused_moe/vq2a8_gs32.py)。
