# VQ2A8 Prefill 预热与 KV 寻址

[模块汇总](../vq2a8-module-summary-wiki.md) · [运行时接入](vq2a8-runtime-wiki.md)

本文以 VQ 接入版本 `d9da7cf1a` 及配套的 `blocks_per_kv_block` 接口为准。新版公共页表采用 manager 粒度时，不能直接套用下文的展开公式。

## 预热接入

GS32 DeepSeek-V4 在启动、图捕获前执行一次无历史 KV 的真实 prefill。所有 EP rank 都要参与；输入是合成 token。
`worker.py` 进入 `_gs32_prefill_warmup()`，再通过 `profile_prefill_latency()` → `_dummy_run(force_attention=True)` 执行 eager 前向。
上下文先检查 runner 空闲，按页表容量和 manager block 预算缩小 token 数；再选取非零块、备份缓冲区、填写映射，`yield` 实际 token 数。
前向结束或异常后，等待设备任务完成，恢复备份的输入、KV、页表和 Attention 元数据，并清理临时执行状态。
fresh prefill 没有历史 KV，但现有完整前向仍会写入当前 K/V。正常请求由调度器分配块；dummy 路径绕过调度，需要自行准备映射。

## manager block、kernel block 与 tables

- **manager block**：缓存管理、分配和回收单位；大小为 `block_sizes[g]` token。
- **kernel block**：Attention 算子寻址单位；大小为 `kernel_block_sizes[g]` token。
- `factor[g] = block_sizes[g] // kernel_block_sizes[g]`；一个 manager block 对应 F 个 kernel block，复用同一份 KV 存储。
- 例如 B=256、K=128，则 F=2；物理 manager block 3 对应物理 kernel block 6、7，不会复制 KV。
- `tables` 是按 KV group 组织的 `list[Tensor]`；`tables[g].shape=[R,C_g]`，R 为最大请求数，C_g 为该组每请求的最大表项数。
- `tables[g][r][b]`：第 g 组、第 r 个前向请求行，逻辑 kernel block b 对应的物理 kernel block 编号；表内不保存 KV 数据。
- `table[0]` 为第 0 个请求行的视图，shape `[C_g]`；`table[:1]` 保留请求维度，shape `[1,C_g]`。预热只模拟一个请求。
- 上游 `gpu/model_runner.py::initialize_kv_cache()` 计算单请求最大 manager block 数及对齐，`gpu/block_table.py::BlockTables` 按 `C_g=最大块数×F` 创建表。
- shape 是预留容量；N 个 token 实际填写 `ceil(N/B)×F` 项。`slot_mappings[g,t]` 则给出当前 token 的 KV 写入 slot。
- `borrowed` 只记录请求行引用、F、起止 manager block 编号和 B；后续原地填表及 slot mapping，经 `prepare_dummy_attn()` 传给 Attention。
- 本文配套实现的各 group 共用 BlockPool，底层缓存视图可能重叠，借用范围不能重复：`sum(ceil(N/B_g)) <= num_blocks-1`。
- 二分寻找满足共享预算的最大 N；若各组 B 相同，可直接按 `floor(可用块数/组数)×B` 计算，再与原 token 上限取小。

### `_gs32_prefill_warmup`

以下保留 `d9da7cf1a` 原函数的执行逻辑并逐行加注释。`yield` 前准备环境，调用方执行前向，退出时恢复现场。

```python
@contextmanager  # 支持 with：yield 前准备，退出时执行 finally。
def _gs32_prefill_warmup(self, num_tokens: int):  # 输入期望 token 数，yield 实际可执行数量。
    """Borrow non-null KV pages for the shared worker's startup prefill."""
    if self.req_states.req_id_to_index or self.execute_model_state is not None:  # 禁止覆盖真实请求或未消费的执行状态。
        raise RuntimeError("GS32 startup prefill warmup requires an idle runner.")
    if not 0 < num_tokens <= min(self.max_num_tokens, self.max_model_len):  # 检查批次容量、模型长度和正数约束。
        raise ValueError("GS32 startup prefill warmup exceeds the configured token capacity.")
    groups = self.kv_cache_config.kv_cache_groups  # 按缓存规格组织的各 KV group。
    block_sizes = [group.kv_cache_spec.block_size for group in groups]  # 每组 manager block 的 token 容量 B。
    # 外层 list 按 group 索引；每张表 shape=[最大请求数R, 最大kernel block表项数C_g]。
    # tables[g][r][b] 存第g组、第r请求行、逻辑kernel block b 对应的物理kernel block编号。
    tables = self.block_tables.input_block_tables  # 已预分配的页表；这里不重新计算 shape。
    factors = self.block_tables.blocks_per_kv_block  # F=B/K，一个 manager block 对应 F 个 kernel block。
    for size, table, factor in zip(block_sizes, tables, factors):  # 同组的 B、二维表和 F 一一配对。
        num_tokens = min(num_tokens, table.shape[1] // factor * size)  # 表宽/F 得到可表示的 manager block 数，再乘 B。
    available_blocks = max(self.kv_cache_config.num_blocks - 1, 0)  # 共享 manager block 预算，扣除保留的 block 0。
    lower, upper = 0, num_tokens  # 二分查找物理预算内最大的 N。
    while lower < upper:  # 持续缩小区间。
        candidate = (lower + upper + 1) // 2  # 向上取中点，保证收敛。
        if sum((candidate + size - 1) // size for size in block_sizes) <= available_blocks:  # 各组 ceil(N/B) 求和。
            lower = candidate  # 预算足够，尝试更大的 N。
        else:
            upper = candidate - 1  # 预算不足，缩小上界。
    num_tokens = lower  # 采用同时满足表容量和共享预算的 N。
    if not block_sizes or num_tokens < 1:  # 没有缓存组或无法容纳一个 token 时终止。
        raise ValueError("GS32 startup prefill warmup requires available KV pages in every group.")

    borrowed, cache_views = [], []  # 分别记录借用范围和页表行引用、待备份的 KV 视图。
    first = 1  # 起始 manager block 编号为 1，跳过保留的 block 0。
    for group, table, factor, size in zip(groups, tables, factors, block_sizes):  # 逐组划定范围。
        count = (num_tokens + size - 1) // size  # 本组需要 ceil(N/B) 个 manager block。
        end = first + count  # 借用的 manager block 编号区间为 [first,end)。
        # table 是二维表 [R,C_g]；table[0] 是第0个请求行的视图 [C_g]，没有复制数据。
        borrowed.append((table[0], factor, first, end, size))  # 预热只模拟一个请求，后续原地填写该行前 count*F 项。
        for name in group.layer_names:  # 同组各层涉及的 KV 内容都要记录。
            caches = self.compilation_config.static_forward_context[name].kv_cache[0]  # 取层缓存容器第0项，不是物理 block 0。
            for cache in caches if isinstance(caches, (list, tuple)) else (caches,):  # 兼容单 Tensor 和多个 Tensor。
                if cache.shape[0] < end:  # 检查现有缓存视图能否覆盖选定区间。
                    raise ValueError("GS32 startup prefill warmup exceeds an allocated cache tensor.")
                cache_views.append(cache[first:end])  # 只保存切片视图，尚未备份或改写 KV。
        first = end  # 下一组从后续编号开始，避免不同 group 借用范围重叠。

    buffers = [  # 收集本次会覆盖、退出时需要恢复的 Tensor。
        self.input_buffers.input_ids[:num_tokens],  # 当前 token ID。
        self.input_buffers.positions[:num_tokens],  # 当前 token 位置。
        self.input_buffers.seq_lens,  # 设备侧序列长度。
        self.input_buffers.seq_lens_cpu,  # CPU 侧序列长度。
        self.input_buffers.query_start_loc,  # 各请求 query 的起始偏移。
        self.input_buffers.is_padding[:num_tokens],  # 当前 token 的 padding 标记。
        self.block_tables.slot_mappings[:, :num_tokens],  # 所有组、本轮各 token 的 KV 写入 slot。
        *(table for table, *_ in borrowed),  # 展开每组第0个请求行，保存整行原值。
        *cache_views,  # 展开所有借用缓存视图，加入备份清单。
    ]
    torch.npu.synchronize()  # 备份前等待已有设备任务完成。
    snapshots = [(buffer, buffer.clone()) for buffer in buffers]  # 真正复制数据，并保留原 Tensor 引用供恢复。
    old_metadata = getattr(self.model_state, "attn_metadata", None)  # 保存原 Attention 元数据引用。
    try:  # 开始修改正式缓冲区；无论前向成功与否，都尝试执行 finally。
        for gid, (table, factor, first, end, size) in enumerate(borrowed):  # 此处 table 已是一维请求行 [C_g]。
            table.zero_()  # 清空模拟请求这一行，不改其他请求行。
            table[: (end - first) * factor].copy_(  # 写入 count*F 个有效 kernel block 编号。
                torch.arange(first * factor, end * factor, dtype=table.dtype, device=self.device)  # manager 编号换算为 kernel 编号。
            )
            slots = self.block_tables.slot_mappings[gid, :num_tokens]  # 本组本轮的 KV 写入地址视图。
            slots.copy_(torch.arange(num_tokens, dtype=slots.dtype, device=self.device) + first * size)  # 连续块中 slot(t)=first*B+t。
        self._gs32_prefill_warmup_active = True  # 通知输入准备走 fresh-prefill 特判，并使用 eager 执行。
        yield num_tokens  # 将实际 N 交给 with 内调用方；真正模型前向在此期间执行。
    finally:  # with 正常结束或内部异常时都尝试清理。
        try:
            torch.npu.synchronize()  # 等待预热任务结束，避免恢复与设备写入交叉。
        finally:  # 即使上面同步报错也尝试恢复；设备故障仍可能使恢复失败。
            for buffer, snapshot in snapshots:  # 遍历原对象及备份。
                buffer.copy_(snapshot)  # 原地恢复内容，保留原 Tensor 对象和地址。
            self.model_state.attn_metadata = old_metadata  # 恢复原 Attention 元数据引用。
            self.execute_model_state = None  # 清除模拟执行状态。
            self._quantization_validity_pending = False  # 清除本次预热的量化检查 pending 标志。
            self._gs32_prefill_warmup_active = False  # 退出预热特判。
            torch.npu.synchronize()  # 等待恢复操作完成后再退出上下文。
```
