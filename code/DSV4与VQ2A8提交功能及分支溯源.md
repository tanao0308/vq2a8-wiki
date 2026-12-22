# DSV4 / VQ2A8 提交与最终功能状态

以本地保存的 `upstream/feat/test_w2a8`（`ac485cb8a`）为最终分支，静态对照历史提交与最终代码。提交链接指向 upstream 仓库；对应分支是本地 upstream 引用中能确认包含该提交的历史分支。历史提交不一定是最终分支的祖先。

| 功能 | 最初合入 upstream 的 commit | 对应 upstream 分支 | 最终功能是否保留 |
|---|---|---|---|
| 共享专家 SwiGLU 与量化融合 | [d782d892d](https://github.com/YChange01/vllm-ascend-vq2a8/commit/d782d892d) | `feat/vq2a8_v0.4` | **保留对应能力**：支持符合条件的融合和回退。 |
| 共享专家多流并行 | [455f73b13](https://github.com/YChange01/vllm-ascend-vq2a8/commit/455f73b13) | `feat/vq2a8_v0.4` | **保留对应能力**：保留共享专家流及事件调度。 |
| MC2 通信接入、dispatch 量化融合与图适配 | [108fcf3d7](https://github.com/YChange01/vllm-ascend-vq2a8/commit/108fcf3d7) | `feat/vq2a8_v0.4` | **保留对应能力**：MC2 / AllGather 自动选择、dispatch 量化和 BF16 combine、专家输入适配及图容量处理；严格校验等细节后来重构。 |
| KV 传输与可配置异步调度 | [e0fc81657](https://github.com/YChange01/vllm-ascend-vq2a8/commit/e0fc81657) | `feat/vq2a8_v0.4` | **部分确认**：启动入口和 KV 传输代码存在；不同并行组合需实测。 |
| 统一共享专家 MLP 激活融合路径 | [df20b0805](https://github.com/YChange01/vllm-ascend-vq2a8/commit/df20b0805) | `feat/vq2a8_v0.4` | **保留对应路径**：不满足融合条件时回退。 |
| MC2 直接输出每专家 token count | 未找到原始提交对应的 upstream 引用 | 未确认 | **保留对应能力**：W2A8 dispatch 请求每专家 count。 |
| 简化完整专家 bank 路由元数据 | [e69cb0e9a](https://github.com/YChange01/vllm-ascend-vq2a8/commit/e69cb0e9a) | `feat/vq2a8_v0.4` | **保留对应设计**：完整专家 bank 的 fast path 不需额外专家映射 gather。 |
| 跳过无效或 padding 行的量化准备 | [c301affb4](https://github.com/YChange01/vllm-ascend-vq2a8/commit/c301affb4) | `feat/vq2a8_v0.4` | **部分保留，路径改变**：默认路径直接使用 dispatch 输出；严格模式另有 padding 处理。 |
| MRV2 异步有效性检查 | [166a61cd1](https://github.com/YChange01/vllm-ascend-vq2a8/commit/166a61cd1) | `feat/vq2a8_v0.4` | **旧链路未原样保留**：旧 MRV2 异步结果交付检查链已不存在。 |
| 量化诊断按需开启 | [fd7dd9d95](https://github.com/YChange01/vllm-ascend-vq2a8/commit/fd7dd9d95) | `feat/vq2a8_v0.5` | **部分保留**：内部严格检查默认关闭，但与旧配置和交付接口不同。 |
| 根据 MC2 容量选择通信 | [978b036f9](https://github.com/YChange01/vllm-ascend-vq2a8/commit/978b036f9) | `feat/vq2a8_v0.5` | **保留**：按设备、拓扑和 token 容量选择 MC2 或 AllGather。 |
| AllGather routing 融合激活量化 | [8e12a806a](https://github.com/YChange01/vllm-ascend-vq2a8/commit/8e12a806a) | `feat/vq2a8_v0.5` | **保留**：使用 routing 的 E4M3 量化及 K32 scale。 |
| 复用框架专家映射与 MoE 配置 | [70a73a754](https://github.com/YChange01/vllm-ascend-vq2a8/commit/70a73a754)、[d9da7cf1a](https://github.com/YChange01/vllm-ascend-vq2a8/commit/d9da7cf1a) | `feat/vq2a8_v0.5` | **保留对应设计**：适配 ModelSlim V2 后按框架配置和本地专家归属加载。 |
| GS32 routing / runtime 移植到 wheel 路线 | [dd82de588](https://github.com/YChange01/vllm-ascend-vq2a8/commit/dd82de588) | `feat/vq2a8-upstream-wheel` | **未整体原样保留**：相关能力被重构，部分旧接口与异步有效性实现已移除。 |
| 复用上游 decode graph capture 限制 | [19f0fecdf](https://github.com/YChange01/vllm-ascend-vq2a8/commit/19f0fecdf) | `feat/vq2a8-upstream-wheel` | **未完整保留**：最终规则要求 capture 列表结束于 `max_num_seqs`。 |
| DSA 与共享专家 overlap 同时启用 | [f4fe63d41](https://github.com/YChange01/vllm-ascend-vq2a8/commit/f4fe63d41) | `feat/vq2a8-upstream-wheel` | **尚未确认完整等价**：两条路径存在，同时启用的组合需实机验证。 |
| Attention 输出复制与 padding 清理优化 | [bea770829](https://github.com/YChange01/vllm-ascend-vq2a8/commit/bea770829) | `feat/test_w2a8` | **保留**：该提交是最终分支的祖先。 |
| C4 indexer 压缩与 query 准备并行 | [5bd13eede](https://github.com/YChange01/vllm-ascend-vq2a8/commit/5bd13eede) | `feat/test_w2a8` | **保留**：该提交是最终分支的祖先。 |
| DSA 图回放跳过空闲 update stream 等待 | [a8ad7495a](https://github.com/YChange01/vllm-ascend-vq2a8/commit/a8ad7495a) | `feat/test_w2a8` | **保留**：该提交是最终分支的祖先。 |

最终分支中的 ModelSlim V2 重构提交 `a5b7fa6dd` 包含多项对应实现，但不代表表中的旧提交与其一一对应。表中“保留”基于静态代码，不代表本次完成了 NPU 精度或性能验证。未刷新远端引用。