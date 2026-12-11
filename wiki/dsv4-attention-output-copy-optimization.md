# DSV4 attention 输出拷贝消除：Task 132224

记录日期：2026-12-11。状态：**待验证的优化点，尚未实现或测量收益**。

代码范围：`C:\code\vllm-ascend-vq2a8`，核对版本 `19f0fecdf`。该问题位于公共 DSV4 attention 路径，不是 VQ 专家量化独有的问题。

## 问题与证据

当前实现由 attention 算子返回结果，再复制到上层预分配的 `o_proj_input`。目标是消除这一次中间结果搬运，让后续逆 RoPE 和输出投影直接消费 attention 输出。

[C4 attention 详细结构](../model/dsv4C4attention详细结构.md) 中记录了以下相邻事件：

| Task ID | 算子 | 单次设备耗时（μs） | 作用 |
| --- | --- | ---: | --- |
| 132223 | MixedQuantSparseFlashMla | 40.692 | 计算主 attention 结果。 |
| 132224 | InplaceCopy_TensorMove | 3.068 | 将结果复制到预分配的 `[40,32,512]` 缓冲区。 |
| 132225 | Neg | 2.030 | 对 sine 参数取负，为逆 RoPE 准备。 |
| 132226 | InplacePartialRotaryMul | 4.290 | 对输出的 RoPE 部分做逆旋转。 |

这些 Task、shape 和耗时引用现有 wiki 中由对话提供的 profiling 明细；本次没有 D: 盘，未重新读取原始 CSV 或调用栈。采集时的源码版本也未确认，Task 与代码的对应关系仍需原始 trace 复核。

原文件：`D:\profiling\vq2a8\基线PD分离40并发\vllm_profile_parsed_20261126_173504_071182\批次1\D\批次1_D_ep1\kernel_details.csv`。

## 当前代码为什么发生拷贝

底层适配函数返回结果 tensor，上层没有将自己的目标缓冲区传给算子。

```python
# mixed_quant_sparse_flash_mla.py
out, lse = attention_op(q, **kw)
return out, lse

# dsa_v1.py，示意展开当前调用关系
o_proj_input = hidden_states.new_zeros(o_proj_input_shape)
result = self._forward_attention(...)
o_proj_input[:actual_tokens] = result
```

代码位置：

- [结果返回接口：mixed_quant_sparse_flash_mla.py:235](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/mixed_quant_sparse_flash_mla.py:235)。
- [上层分配缓冲区：dsa_v1.py:2496](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2496)。
- [attention 调用及返回：dsa_v1.py:3035](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:3035)。
- [结果复制及后续逆 RoPE：dsa_v1.py:2520](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2520)。

`InplaceCopy` 表示更新已有的目标 tensor，不代表零拷贝。这里复制的是 `[T,local_heads,head_dim]` 的 attention 中间结果，尚未经过 `wo_a/wo_b` 输出投影，不是生成的 token。

已确认的是当前上层调用没有传入输出缓冲区；**尚未确认实际安装版本的 CANN 算子是否提供可用的 `out` 接口**。不能据此断言底层算子无法直接写出，也不能将 padding 或图捕获当作这次拷贝必不可少的理由。

## 候选方案

| 方案 | 修改方向 | 需要确认的条件 |
| --- | --- | --- |
| A：指定输出缓冲区 | 将 `o_proj_input[:actual_tokens]` 沿调用链传到底层，直接作为 attention 输出地址。 | 实际算子 schema、输出 dtype/shape/stride 和地址约束；是否已有 out 版本，以及绑定是否支持图捕获。 |
| B：直接使用返回结果 | 后续逆 RoPE、`wo_a/wo_b` 直接消费返回的 tensor，取消独立中间缓冲区。 | 实际 token 与图桶 padding 的处理、原地修改和别名关系、零 token 分支及输出投影并行路径。 |

上层已有预分配缓冲区，不等于必须增加一次复制；需要按算子接口和后续消费者约束选择方案。图捕获中须验证内存生命周期与 replay 正确性，而非假设图捕获本身要求复制。

## 验证与收益口径

1. 读取原始 CSV/trace，核对 Task 132224 的输入输出形状、dtype、前后算子及调用栈，排除另一处输出复制。
2. 核对目标环境中实际加载的 CANN 算子及 schema，确定方案 A 是否可行。
3. 检查满桶、未满桶、零 token、prefill/decode，以及实际启用的输出投影并行路径，保留原有 padding 和输出语义。
4. 在相同输入和配置下比较修改前后的 attention 输出、逆 RoPE 后结果和最终输出；覆盖 eager 与 ACL Graph 多次 replay，检查内存复用或别名问题。
5. 对比 trace，确认目标 Copy kernel 消失且没有新增等价搬运；测量整层及整步 decode 延迟，而不只比较单个 kernel。

当前 `3.068 μs` 仅是原记录中单次 Copy 的设备耗时，**不是已验证的可节省延迟，也不能直接乘层数作为整步收益**。是否有收益及其大小，取决于实际关键路径、替代实现和运行配置。

本条目只记录优化方向；尚未修改模型或算子代码，未运行 NPU 实验。
