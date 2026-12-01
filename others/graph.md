# VQ2 框架层修改系统上下文视图

```text
+-----------------------------+          +-----------------------------+
| ModelSlim                   |          | vLLM upstream framework     |
| Quantize model weights      |          | Service, scheduler, loader  |
+--------------+--------------+          +--------------+--------------+
               | VQ2 weights                            | Framework APIs
               v                                        v
+----------------------------------------------------------------------+
| Inference service instance                                           |
|                                                                      |
| vLLM-Ascend: VQ2 framework adaptation                                |
|                                                                      |
| Config and weight loading -> VQ2 validation and layout conversion    |
|                                                                      |
| Service API -> Scheduler -> Model execution -> MoE routing           |
|                                                   |                  |
|                                                   v                  |
|                                           VQ2 expert compute         |
|                                                   |                  |
|                                                   v                  |
|                                           Combine and output         |
+----------------------------------------------------------------------+
               ^                                        |
               | HTTP request / response                | Operator calls
               v                                        v
+-----------------------------+          +-----------------------------+
| Inference service caller    |          | CANN operator library       |
| Send requests, get results  |          | Common and VQ2 fused ops    |
+-----------------------------+          +--------------+--------------+
                                                        | Execute
                                                        v
                                         +-----------------------------+
                                         | Ascend hardware             |
                                         | Compute, weights, KV cache   |
                                         +-----------------------------+
```

- **ModelSlim**：生成并交付 VQ2 量化权重和配置。
- **vLLM 上游框架**：提供服务、调度、权重加载和模型执行能力。
- **推理服务实例**：复用公共流程，增加 VQ2 配置解析、权重加载和专家计算分支。
- **推理服务调用方**：通过 HTTP 发送推理请求并接收结果。
- **CANN 算子库**：提供通用算子及 VQ2 融合计算算子。
- **昇腾硬件**：执行计算并存储权重及 KV 缓存。
