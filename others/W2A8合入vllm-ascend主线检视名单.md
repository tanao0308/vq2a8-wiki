# W2A8 合入 vLLM Ascend 主线的 CODEOWNERS 检视名单

按 2026-12-16 核查的官方主线规则，**以下 10 人是覆盖全部 181 个需审批文件的一组最小名单**。建议先联系前 6 位检视核心代码，再请其余 4 位检视工具、测试、文档和示例。

## 可复制到 PR 的名单

```text
@lcfenglinwan @ZT-AIA @weijinqian0 @zzzzwwjj @menogrey @zhenwenqi2024
@czydyy @wenjun91 @liqian79 @MrZ20
```

## 检视分工

下表将每个需审批文件分给一位推荐人，文件数不重复。备选人可在其余 9 人不变时替换对应人选。

| 推荐检视人 | 建议重点检视 | 文件数 | 可替换人选 |
| --- | --- | ---: | --- |
| @lcfenglinwan | ModelSlim W2A8 量化、DeepSeek V4、DSA 注意力 | 14 | @GDzhu01 或 @linfeng-yuan，量化交给 @menogrey |
| @ZT-AIA | `csrc/attention` 下的两个 C++ 文件、Triton 激活算子和文档 | 5 | 两个 C++ 文件仅此一位 |
| @weijinqian0 | Fused MoE 路由、通信、共享专家和 `device_allocator/camem.py` | 12 | @Ronald1995，MoE 交给 @ZT-AIA |
| @zzzzwwjj | Forward Context、公共工具、Worker、Model Runner 和 Model States | 5 | `model_states/default.py` 仅此一位 |
| @menogrey | `patch/worker/_hccl_pg_registry.py`，可协审 W2A8 量化 | 1 | @wxsIcey |
| @zhenwenqi2024 | `worker/v2/pcp_manager.py` | 1 | @weiguihua2 或 @pisceskkk |
| @czydyy | `tools/`、`.gitignore`、`typos.toml`、`.github/CODEOWNERS` | 94 | @zhangxinyuehfad |
| @wenjun91 | E2E、Nightly、测试数据和辅助代码 | 26 | 仅此一位 |
| @liqian79 | `docs/` 下的文档 | 22 | 仅此一位 |
| @MrZ20 | `examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py` | 1 | @wangxiaoteng888 或 @nwpu-zxr |

如需专项检视，可额外邀请 **@kunpengW-code** 关注 W2A8 量化方案，并请 **@wangxiyuan** 核对新增的 CODEOWNERS 条目。两人均未计入上述 10 人。

## 审批范围与核查依据

本次对比本地 `feat/test_w2a8`（`a6301fd2a`）与官方 `vllm-project/vllm-ascend/main`（`a13f3c6d4`），从共同祖先 `6c6c55185` 起统计分支改动。共变更 **298 个文件**，新增 71,954 行，删除 155 行。

| 审批状态 | 文件数 | 说明 |
| --- | ---: | --- |
| 需要 Owner 审批 | 181 | 按上述 10 人全部批准模拟，未覆盖文件为 0 |
| 明确豁免 | 114 | 命中 `SKIP(owner)` 规则 |
| 未指定 Owner | 3 | `.gitattributes`、`vllm_ascend/models/layer/attention/layer.py`、`vllm_ascend/worker/v2/graph_memory.py`，仅告警 |

官方 CI 按目标分支的 [CODEOWNERS](https://github.com/vllm-project/vllm-ascend/blob/a13f3c6d45c651d32f2daddec2ac7038a5b228ba/.github/CODEOWNERS) 合并父目录和子路径的负责人。每个需审批文件有一位符合条件的 Owner 批准即可。因此 @czydyy 也能通过父目录规则覆盖 `.github/CODEOWNERS`。

本地模拟使用官方 [审批脚本](https://github.com/vllm-project/vllm-ascend/blob/a13f3c6d45c651d32f2daddec2ac7038a5b228ba/.github/workflows/scripts/codeowner_gate.py)，假设 PR 作者不在名单中、没有未解决的修改请求，也没有额外豁免。实际结果以 [PR 工作流](https://github.com/vllm-project/vllm-ascend/blob/a13f3c6d45c651d32f2daddec2ac7038a5b228ba/.github/workflows/pr_test.yaml#L1188) 为准。拆分 PR、更新主线或调整文件范围后，应按新的差异重新核对。
