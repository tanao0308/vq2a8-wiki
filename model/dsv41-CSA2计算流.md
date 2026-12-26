# DeepSeek-V4.1-Flash CSA2 Attention 详细结构与昇腾执行时间线

[总 Wiki](../VQ2A8知识库.md) · [模型结构与 prefill](DeepSeek-V4.1-Flash模型.md) · [V4 C4 对照](DSV4的C4注意力详细结构.md)

本次截取从 HcPre 开始到 HcPost 结束，共 **1009.200 μs**。两次连续的 MatMulV3 用时 **649.203 μs（64.33%）**。从算子顺序看，最值得先查的是 C2 压缩器的两次投影。不能把这个比例套到 Reuse 层、整个 PP rank 或端到端请求。

数据来自用户粘贴的 profiling 片段，起点为 1796956046269136038 ns。用绝对时间戳减去起点得到相对时间，单位均为 μs。去掉粘贴时截断的 #25、#48 残行及无关文本，保留 55 条完整记录。没有采集版本、输入 shape、具体层号、PP rank 和完整 Event 记录。以下功能归属对照本地 vllm-ascend-vq2a8 的 `a6301fd2a` 推断。

## 1．总体流程与 A～I 子流程

这段记录最符合 **DeepSeek-V4.1-Flash 的 C2 Full 层，启用了预填充上下文并行（PCP）**。判断依据是同时出现了跨分块环形缓存更新、两种全局缓存写入和新一轮检索。具体层号与 PP rank 未知。以下按功能与 [V4 C4 详细结构](DSV4的C4注意力详细结构.md) 对齐，方便在两代实现之间逐项比较。

**读图方法**　总图展示分支关系。子图只画当前流程的实测算子，实线表示数据依赖或读写约束，虚线仅表示时间先后。节点末行给出流号或通信组及耗时，序号对应第 3 节。C、V、M-C、M-V、DMA 分别对应原表的 AI_CORE、AI_VECTOR_CORE、MIX_AIC、MIX_AIV、SDMA_SQE。耗时单位为 μs。

### 总图 · 一层怎样读写三种缓存

```mermaid
flowchart TB
    A["A · HC 汇合与归一化<br/>HcPre / RmsNorm"] --> B["B · 主 Q<br/>DynamicMxQuant / QuantBatchMatmulV3 / RoPE"]
    A --> C["C · 局部 SWA KV<br/>投影 / RoPE / AllGather ① / 写缓存"]
    A --> D["D · C2 全局主 KV<br/>双投影 / AllGather ② / Pool / AllGather ③"]
    D -->|"旋转前的 latent"| E["E · Indexer K<br/>MatMulV3 / RmsNorm / RoPE / 写缓存"]
    A -->|"输入 x"| F["F · Indexer Q 与头权重<br/>IndexerPrologueQwKernel"]
    B -. "低秩 Q 与 scale" .-> F
    E --> G["G · 选全局位置<br/>QuantLightningIndexerV2 / 整理索引"]
    F --> G
    B -->|"主 Q"| H["H · 稀疏注意力<br/>MqsmlaKernel"]
    C -->|"窗口 KV"| H
    D -->|"全局主 KV"| H
    G -->|"Top-K 位置"| H
    H --> I["I · 输出和残差写回<br/>反向 RoPE / 两级投影 / HcPost"]
    A -. "原残差、post、comb" .-> I

```

**与 C4 的关键区别**　D 先生成一份全局表示，E 用这份表示生成检索 K。E 无需再从隐藏状态独立压缩。C 的局部窗口仍由每层单独维护。Full 执行全部分支，Reindex 读取已有的 D、E 缓存并重跑 F、G，Reuse 再沿用已有位置，只需本层的 A、B、C、H、I。

下文用 T 表示本地输入行数，S 表示参与交换的行数，P 表示压缩后有效条目数。维度采用模型逻辑配置，分片、补齐和量化布局会改变物理 shape。样本没有提供实际 T、S、P 或 TP 度数。

### A．输入与 HC 前处理

```mermaid
flowchart LR
N1["1 · HcPre<br/>四路汇合 · M-C<br/>362 / 10.608 μs"] --> N2["2 · RmsNorm<br/>输入归一化 · V<br/>362 / 3.063 μs"]
```

HcPre 汇合四路残差，RmsNorm 产生本层共用输入 x。主 Q、局部 KV、压缩器和检索头权重均从这份输入出发。I 在本层结束时用保留的系数写回四路。

### B．主 Q 的两次投影

```mermaid
flowchart LR
N3["3 · DynamicMxQuant<br/>输入量化 · M-V<br/>362 / 3.730 μs"] --> N4["4 · QuantBatchMatmulV3<br/>Q降维 · C<br/>362 / 8.525 μs"] --> N5["5 · RmsNorm<br/>低秩归一化 · V<br/>362 / 2.783 μs"] --> N7["7 · DynamicMxQuant<br/>低秩量化 · M-V<br/>362 / 4.381 μs"] --> N8["8 · QuantBatchMatmulV3<br/>Q升维 · C<br/>362 / 36.185 μs"] --> N16["16 · InplacePartialRotaryMul<br/>主Q旋转 · V<br/>362 / 5.981 μs"]
```

第一段把 5120 维输入压到 1280 维。第二段投影到逻辑上的 64 个 512 维查询头。#5 RmsNorm 之后，流 362 接 #7 DynamicMxQuant，量化结果由主 Q 和 Indexer Q 共用。本路径在 #8 后没有另一道主 Q RMSNorm。#8 于 69.553 结束，#16 到 92.320 才开始，中间主流执行了 C 的窗口写入路径。

### C．本层 SWA KV 和第一次 AllGather

```mermaid
flowchart LR
N6["6 · QuantBatchMatmulV3<br/>局部KV投影 · C<br/>358 / 5.595 μs"] --> N9["9 · RmsNorm<br/>KV归一化 · V<br/>358 / 2.899 μs"] --> N10["10 · InplacePartialRotaryMul<br/>KV旋转 · V<br/>358 / 5.145 μs"] --> N12["12 · MEMCPY_ASYNC<br/>填入本地行 · DMA<br/>362 / 0.651 μs"] --> N13["13 · AllGather<br/>交换窗口行 · HCCL<br/>组 35 / 11.693 μs"] --> N14["14 · GatherV2<br/>恢复顺序 · V<br/>362 / 3.114 μs"] --> N15["15 · KvCompressEpilogV2<br/>写SWA缓存 · V<br/>362 / 3.697 μs"]
N11["11 · ZerosLike<br/>缓冲清零 · V<br/>362 / 1.887 μs"] --> N12
```

流 358 上，#6 投影出本地 KV，#9 RmsNorm 后紧接 #10 InplacePartialRotaryMul。#10 于 42.198 μs 结束，主流的 #8 仍在运行，直到 69.623 μs 才开始 #11。

#### #13 和 #14 分别解决什么问题？

PCP（预填充上下文并行）把本次输入的 token 分给不同卡计算。#11、#12 先把各卡算好的 KV 行放入等长缓冲。**#13 AllGather 跨卡收集，#14 GatherV2 在本卡重排。** 前者按 rank 拼接，后者按调度器的 token 顺序取行，让第 i 行 KV 对应全局 `slot_mapping[i]` 指定的缓存槽。#15 再按槽位写入本层 SWA 缓存。这里交换的是本批次待写入的行，128 是查询时的局部窗口大小。

以 PCP=2、单请求 8 个 token 为例，假设两卡按下表分块，无补齐行。数字代表 KV 对应的 token 编号，实际采样未提供分块方式。

| 步骤 | 行顺序或索引 |
|---|---|
| 两卡各自算完 #10 | Rank 0 持有 `[0, 1, 6, 7]`，Rank 1 持有 `[2, 3, 4, 5]` |
| #13 后每卡的 `gathered` | `[0, 1, 6, 7, 2, 3, 4, 5]` |
| #14 使用的 `hidden_restore_idx` | `[0, 1, 4, 5, 6, 7, 2, 3]` |
| #14 输出，供 #15 写入 | `[0, 1, 2, 3, 4, 5, 6, 7]` |

例如 token 2 在拼接后的第 4 行（从 0 起算），所以 `hidden_restore_idx[2] = 4`。#14 取出 `gathered[4]` 放到输出第 2 行，#15 将它写到 `slot_mapping[2]`。

对应源码见 [_gather_cache_rows](../../vllm-ascend-vq2a8/vllm_ascend/attention/context_parallel/dsa_v41_cp.py#L663) 的 `all_gather` 和 `torch.index_select`，以及 [_write_swa_cache](../../vllm-ascend-vq2a8/vllm_ascend/attention/context_parallel/dsa_v41_cp.py#L716) 切换到全局元数据的步骤。

### D．C2 压缩、跨分块交换与全局主 KV 写入

```mermaid
flowchart LR
N18["18 · Cast<br/>转FP32 · V<br/>362 / 2.396 μs"] --> N19["19 · MatMulV3<br/>内容投影 · V<br/>362 / 324.720 μs"]
N18 --> N20["20 · MatMulV3<br/>门控投影 · V<br/>362 / 324.483 μs"]
```

**D1 · 投影。** 对同一个 FP32 输入分别计算内容向量 wkv(x) 和门控分数 wgate(x)，逻辑维度均为 T × 512。两次投影共享输入，本次却在流 362 上依次执行。#19、#20 的执行类型在原表中均为 AI_VECTOR_CORE。该字段值得优先核查，不能仅凭算子名或执行类型判断内部指令和瓶颈。

#### D2．选取边界行和第二次 AllGather

```mermaid
flowchart LR
N22["22 · ConcatD<br/>拼接两路 · V<br/>362 / 3.074 μs"] --> N24["24 · GatherV2<br/>选发送行 · V<br/>362 / 3.918 μs"] --> N25["25 · MEMCPY_ASYNC<br/>拷入缓冲 · DMA<br/>362 / 0.752 μs"] --> N29["29 · MaskedFill<br/>无效行清零 · V<br/>362 / 4.482 μs"] --> N30["30 · AllGather<br/>交换边界行 · HCCL<br/>组 35 / 12.559 μs"]
N23["23 · ClipByValueV2<br/>限制索引上界 · V<br/>362 / 2.689 μs"] --> N24
N21["21 · ZerosLike<br/>发送缓冲清零 · V<br/>362 / 2.963 μs"] --> N25
N26["26 · Less<br/>检查行号 · V<br/>362 / 2.614 μs"] --> N27["27 · LogicalAnd<br/>合并有效掩码 · V<br/>362 / 2.151 μs"] --> N28["28 · LogicalNot<br/>取反 · V<br/>362 / 2.091 μs"] --> N29
```

每个发送行包含 512 维内容和 512 维门控分数。索引上界裁剪用于安全读取，掩码用于将无效槽清零。#30 交换的是分块边界需要的行，发送缓冲逻辑形状为 S × 1024。#21 先初始化缓冲，#22 拼接两路，图按数据来源分开画。

#### D3．前驱行、池化和 Ring 更新

```mermaid
flowchart LR
N31["31 · ZerosLike<br/>初始化 · V<br/>362 / 2.236 μs"] -.-> N32["32 · _pool_kernel<br/>池化 · V<br/>362 / 3.866 μs"] --> N33["33 · RmsNorm<br/>归一化 · V<br/>362 / 2.850 μs"]
N32 --> N34["34 · _write_pcp_ring_rows_kernel<br/>写环形缓存 · V<br/>362 / 3.984 μs"]
```

例如两个连续位置 100、101（从 0 起算）分属两卡，处理 101 的卡要先拿到 100 的投影。对每个通道，池化用两行门控分数做 softmax，再对两行内容加权求和。若前驱来自上一个调度批次则读旧 Ring。#34 在本地读完后更新各请求尾行，为下一次调用保留状态。

#### D4．第三次 AllGather 与主缓存发布

```mermaid
flowchart LR
N35["35 · ZerosLike<br/>缓冲清零 · V<br/>362 / 1.912 μs"] --> N36["36 · MEMCPY_ASYNC<br/>填入本地行 · DMA<br/>362 / 0.651 μs"] --> N37["37 · AllGather<br/>交换压缩表示 · HCCL<br/>组 35 / 12.009 μs"] --> N38["38 · GatherV2<br/>恢复顺序 · V<br/>362 / 3.274 μs"] --> N43["43 · InplacePartialRotaryMul<br/>主KV旋转 · V<br/>362 / 2.875 μs"] --> N44["44 · KvCompressEpilogV2<br/>写全局缓存 · V<br/>362 / 4.049 μs"]
```

#37 聚合的是本地压缩结果，#38 将 rank 顺序恢复到调度顺序。逻辑有效表示为 P × 512，实际通信还可能包含补齐行。#44 写全局主 KV，#15 写窗口 KV，二者缓存范围和共享方式不同。

**为什么 #38 和 #43 之间执行了 E 的 #39～42？** #38 输出的 `latent` 同时供两路使用。E 的 #39 读取旋转前的 `latent`，将每行从 512 维投影到独立的 128 维检索 K。D4 的 #43 则会原地旋转同一份 `latent`，随后 #44 把它写入主 KV 缓存。因此 **#43 必须等 #39 读完原值**。#40～42 只处理投影后的检索 K，#44 不读取 #42 的输出。

本次流 362 按 #38 → #39～42 → #43～44 串行执行。图中 #38 → #43 表示主 KV 的数据流，中间的读写约束见 [update_keys](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v41/indexer.py#L149) 和 [_write_compressed_caches](../../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v41.py#L661)。并行方案见文末 4.5。

### E．从压缩表示生成 Indexer K

```mermaid
flowchart LR
N39["39 · MatMulV3<br/>检索K投影 · C<br/>362 / 3.389 μs"] --> N40["40 · RmsNorm<br/>归一化 · V<br/>362 / 4.613 μs"] --> N41["41 · InplacePartialRotaryMul<br/>检索K旋转 · V<br/>362 / 3.621 μs"] --> N42["42 · _write_mxfp4_indexer_cache_kernel<br/>写检索缓存 · V<br/>362 / 5.287 μs"]
```

这里的 #40 RmsNorm 后紧接 #41 InplacePartialRotaryMul，处理的是 Indexer K。#39～42 是检索 K 路径，逻辑上将 512 维表示投影到 128 维并写入 MXFP4 检索缓存。#43～44 为 D 的主 KV 收尾，详见 D4。当前实现先让 Indexer 读取原始 latent，再原地旋转主 KV。若并行化要先处理这处读写冲突。

### F．Indexer Q 与每头权重

```mermaid
flowchart LR
N17["17 · IndexerPrologueQwKernel<br/>检索 Q 与头权重 · M-C<br/>362 / 11.468 μs"]
```

**分叉点在 #7。** #8 和 #17 共用低秩 Q 的 MXFP8 数据与 scale，各用自己的升维权重。检索 Q 的逻辑形状为 T × 32 × 128。另一条支路直接从 x 生成每个 token 的 32 个头权重。#17 在 109.791 μs 结束，#45 在 857.152 μs 开始使用这两路结果。

图中只列出实测的 #17。按 [project_fused 接口与非融合路径](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v41/indexer.py#L210)，检索 Q 路径包含升维、部分 RoPE 和量化，权重路径包含投影与缩放。外部融合实现未在本地仓库中找到，内部指令顺序和各步耗时无法从这条记录确认。11.468 μs 是整个 #17 的耗时。

### G．Top-K 检索与索引整理

```mermaid
flowchart LR
N45["45 · QuantLightningIndexerV2<br/>检索 · M-C<br/>362 / 27.149 μs"] --> N46["46 · _prepare_indexer_indices_kernel<br/>整理索引 · V<br/>362 / 5.819 μs"]
```

各检索头将查询与候选 K 做点积，经过 ReLU 后按头加权求和，屏蔽因果不可见的位置，再选出至多 512 个位置。#46 将结果整理为稀疏注意力使用的索引。C2 中一个索引指向一个压缩条目。后半段 C1 的分层候选池见 [Flash 模型页第 2 节](DeepSeek-V4.1-Flash模型.md#2跨层复用分层检索与缓存估算)，不能从本次 #45 推断其成本。

### H．两路 KV 汇入稀疏注意力

```mermaid
flowchart LR
N47["47 · MqsmlaKernel<br/>稀疏注意力 · M-C<br/>362 / 16.683 μs"]
```

主 Q 对窗口及选中的全局条目联合归一化。Indexer 只提供位置，主注意力重新计算权重。#47 耗时 16.683 μs，衡量的是核心注意力本身，未含前面的投影、通信、检索和缓存准备。

### I．输出投影与 HC 写回

```mermaid
flowchart LR
N48["48 · Neg<br/>取负 · V<br/>362 / 1.954 μs"] --> N49["49 · InplacePartialRotaryMul<br/>反向旋转 · V<br/>362 / 5.228 μs"] --> N50["50 · DynamicMxQuant<br/>量化 · M-V<br/>362 / 5.447 μs"] --> N51["51 · TransposeQuantBatchMatMul<br/>分组投影 · C<br/>362 / 44.545 μs"] --> N52["52 · DynamicMxQuant<br/>量化 · M-V<br/>362 / 3.494 μs"] --> N53["53 · QuantBatchMatmulV3<br/>输出投影 · C<br/>362 / 35.909 μs"] --> N55["55 · HcPost<br/>四路写回 · V<br/>362 / 4.758 μs"]
N53 -.-> N54["54 · MEMCPY_ASYNC<br/>搬运 · DMA<br/>362 / 0.794 μs"]
```

#48～49 用负正弦反向旋转。逻辑上将 64 个头分成 8 组，每组从 8 × 512 维投影到 1024 维，再从 8 × 1024 维投影回 5120 维。#51 与 #53 合计 80.454 μs。#54 的复制对象没有在记录中给出，不能据此判定为输出复制或可删除操作。

## 2．算子耗时速查与源码入口

### 各阶段耗时

| 序号 | 推测功能 | 起点 | 终点 | 跨度 | 占整段 |
|---|---|---:|---:|---:|---:|
| 1～10 | HcPre、Q 投影、局部 KV 投影与 RoPE | 0.000 | 69.553 | 69.553 | 6.89% |
| 11～16 | 局部 KV 交换、写缓存与主 Q RoPE | 69.623 | 98.301 | 28.678 | 2.84% |
| 17～18 | Indexer Q/权重准备、转型 | 98.323 | 112.209 | 13.886 | 1.38% |
| 19～20 | C2 的 KV 与门控投影 | 112.231 | 761.456 | 649.225 | 64.33% |
| 21～29 | PCP 发送行打包与无效行清零 | 761.478 | 786.388 | 24.910 | 2.47% |
| 30～34 | 交换前驱行、池化、归一化、更新环形缓存 | 787.127 | 813.624 | 26.497 | 2.63% |
| 35～44 | 全局条目交换、Indexer K 和主 KV 写入 | 813.646 | 857.082 | 43.436 | 4.30% |
| 45～47 | 检索、索引整理、稀疏注意力 | 857.152 | 906.895 | 49.743 | 4.93% |
| 48～55 | 反向旋转、输出投影和 HcPost | 906.917 | 1009.200 | 102.283 | 10.14% |

阶段跨度按首条开始到最晚一条结束计算，包含阶段内的间隙和并行工作，阶段之间的小间隙未分摊。

| 代码入口 | 对应流程 |
|---|---|
| [主模型](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v41/model.py) | A、I 的残差和层调用 |
| [多流 QKV](../../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v41.py#L557) | B、C 的分流与汇合 |
| [PCP 数据交换](../../vllm-ascend-vq2a8/vllm_ascend/attention/context_parallel/dsa_v41_cp.py#L663) | C、D 的三次 AllGather、前驱行和 Ring |
| [缓存写入与检索](../../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v41.py#L652) | D、E、G 的缓存顺序及索引复用 |
| [Indexer](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v41/indexer.py) · [混合量化注意力](../../vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py) | F、G、H 的检索输入与主注意力 |

## 3．实测时间线与并行分析

下图按时间先后排列，框宽不代表耗时。

~~~text
时间 μs     0          26.690    33.368       42.198           69.553
流 362      HC → Q_a → Norm/量化 → Q_b Matmul ───────────────────┘
流 358                 KV Matmul → Norm/RoPE ──┘

流 362      局部 KV 准备 → [AG①] → 写缓存 → Indexer 前处理 → Cast
            112.231 ├── MatMulV3 #19 ──┤ 436.951
            436.973 ├── MatMulV3 #20 ──┤ 761.456
            打包 → [AG②] → Pool → 更新 Ring → [AG③] → 写全局缓存
            857.152 ├── QLI → 索引整理 → Mqsmla ──┤ 906.895
            反向 RoPE → 两级输出投影 → HcPost → 1009.200
~~~

方括号表示通信在时间轴上的插入位置。原记录只标注 HCCL 组 35，不能将它当成设备流号，也不能仅凭先后顺序认定存在同步依赖。

### 多流重叠与空档

| 资源 | 记录 | 累计时长（μs） | 观察 |
|---|---|---:|---|
| 流 362 | 49 条 | 966.793 | 两个长矩阵乘在同一流，间隔 0.022 μs |
| 流 358 | #6、#9、#10 | 13.639 | 分别与流 362 的 #5、#7、#8 部分或全部重叠 |
| HCCL 组 35 | #13、#30、#37 | 36.261 | 样本内未与已列出的计算重叠 |

对全部区间取并集，覆盖 **1003.076 μs**，未覆盖 **6.124 μs**。累计时长之和减去并集得到 **13.617 μs** 重叠。流 358 的工作已基本被覆盖。未覆盖时间中有 4.866 μs 位于三次 AllGather 前后。未列出的活动、核内资源利用率和跨卡等待都无法从这张表还原。

### 前段实际重叠的四个区间

| 流 362 | 流 358 | 交集（μs） | 重叠（μs） |
|---|---|---|---:|
| #5 | #6 | 26.690～28.846 | 2.156 |
| #7 | #6 | 28.868～32.285 | 3.417 |
| #8 | #9 | 34.132～37.031 | 2.899 |
| #8 | #10 | 37.053～42.198 | 5.145 |

### QKV 如何分流和同步

同一 Stream 中的算子按提交顺序执行。不同 Stream 可通过 Event 建立依赖。以下摘自 [`_multistream_qkv`](../../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v41.py#L557)，省略了量化方案和缓存写入分支：

```python
q_a = wq_a.matmul(...)                   # 主流：Q_a
part2_start = main_stream.record_event() # 主流到达此处后触发
with npu_stream_switch(aux_stream):
    aux_stream.wait_event(part2_start)   # 辅流等待 Q_a 所在阶段
    kv = wkv.matmul(...)                 # 辅流：KV MatMul
    kv_matmul_done = aux_stream.record_event()
qr = attn.q_norm(q_a)                    # 主流：Q Norm
q_b_quant, q_b_scale = wq_b.quantize(qr) # 主流：Q 量化

part3_start = main_stream.record_event()
main_stream.wait_event(kv_matmul_done)
with npu_stream_switch(aux_stream):
    aux_stream.wait_event(part3_start)
    kv = attn.kv_norm(kv)
    self._apply_rotary(attn, kv, cos, sin)
q = wq_b.matmul(...)                     # 主流：主 Q 升维
main_stream.wait_stream(aux_stream)      # 主流等待辅流此前提交的工作
```

`record_event` 在流的当前位置记录完成事件，`wait_event` 让另一条流后续工作等待该事件。退出 `with` 后恢复原流。Event 等待建立设备侧依赖，Python 一般不需要等待设备完成。上表显示本次 #5/#7 与 #6、#8 与 #9/#10 确实发生了重叠，重叠程度不只由代码决定。

主 Q 的 #16 RoPE 在 `_multistream_qkv` 返回后调用，返回前已执行 `wait_stream`，部分路径还在返回前写 SWA Cache。它因此排在这些工作之后，见文末 4.3 待办。

### 逐条时间线

按起点排序，Task ID 用于回查采集文件。通信行括号中保留原始类型与数值，原表未提供末列单位。

| # | 开始 | 结束 | 耗时 | 流或组 | Task ID | 执行类型 | 算子 |
|---:|---:|---:|---:|---|---|---|---|
| 1 | 0.000 | 10.608 | 10.608 | 362 | 163913 | MIX_AIC | `HcPre` |
| 2 | 10.630 | 13.693 | 3.063 | 362 | 163914 | AI_VECTOR_CORE | `RmsNorm` |
| 3 | 13.715 | 17.445 | 3.730 | 362 | 163915 | MIX_AIV | `DynamicMxQuant` |
| 4 | 17.467 | 25.992 | 8.525 | 362 | 163916 | AI_CORE | `QuantBatchMatmulV3` |
| 5 | 26.063 | 28.846 | 2.783 | 362 | 163921 | AI_VECTOR_CORE | `RmsNorm` |
| 6 | 26.690 | 32.285 | 5.595 | 358 | 163919 | AI_CORE | `QuantBatchMatmulV3` |
| 7 | 28.868 | 33.249 | 4.381 | 362 | 163922 | MIX_AIV | `DynamicMxQuant` |
| 8 | 33.368 | 69.553 | 36.185 | 362 | 163928 | AI_CORE | `QuantBatchMatmulV3` |
| 9 | 34.132 | 37.031 | 2.899 | 358 | 163926 | AI_VECTOR_CORE | `RmsNorm` |
| 10 | 37.053 | 42.198 | 5.145 | 358 | 163927 | AI_VECTOR_CORE | `InplacePartialRotaryMul` |
| 11 | 69.623 | 71.510 | 1.887 | 362 | 163931 | AI_VECTOR_CORE | `ZerosLike` |
| 12 | 71.532 | 72.183 | 0.651 | 362 | 163932 | SDMA_SQE | `MEMCPY_ASYNC` |
| 13 | 72.887 | 84.580 | 11.693 | 组 35 | — | HCCL | `AllGather`（BFP16 3072） |
| 14 | 85.465 | 88.579 | 3.114 | 362 | 163941 | AI_VECTOR_CORE | `GatherV2` |
| 15 | 88.601 | 92.298 | 3.697 | 362 | 163942 | AI_VECTOR_CORE | `KvCompressEpilogV2` |
| 16 | 92.320 | 98.301 | 5.981 | 362 | 163943 | AI_VECTOR_CORE | `InplacePartialRotaryMul` |
| 17 | 98.323 | 109.791 | 11.468 | 362 | 163944 | MIX_AIC | `IndexerPrologueQwKernel` |
| 18 | 109.813 | 112.209 | 2.396 | 362 | 163945 | AI_VECTOR_CORE | `Cast` |
| 19 | 112.231 | 436.951 | 324.720 | 362 | 163946 | AI_VECTOR_CORE | `MatMulV3` |
| 20 | 436.973 | 761.456 | 324.483 | 362 | 163947 | AI_VECTOR_CORE | `MatMulV3` |
| 21 | 761.478 | 764.441 | 2.963 | 362 | 163948 | AI_VECTOR_CORE | `ZerosLike` |
| 22 | 764.463 | 767.537 | 3.074 | 362 | 163949 | AI_VECTOR_CORE | `ConcatD` |
| 23 | 767.559 | 770.248 | 2.689 | 362 | 163950 | AI_VECTOR_CORE | `ClipByValueV2` |
| 24 | 770.270 | 774.188 | 3.918 | 362 | 163951 | AI_VECTOR_CORE | `GatherV2` |
| 25 | 774.210 | 774.962 | 0.752 | 362 | 163952 | SDMA_SQE | `MEMCPY_ASYNC` |
| 26 | 774.984 | 777.598 | 2.614 | 362 | 163953 | AI_VECTOR_CORE | `Less` |
| 27 | 777.620 | 779.771 | 2.151 | 362 | 163954 | AI_VECTOR_CORE | `LogicalAnd` |
| 28 | 779.793 | 781.884 | 2.091 | 362 | 163955 | AI_VECTOR_CORE | `LogicalNot` |
| 29 | 781.906 | 786.388 | 4.482 | 362 | 163956 | AI_VECTOR_CORE | `MaskedFill` |
| 30 | 787.127 | 799.686 | 12.559 | 组 35 | — | HCCL | `AllGather`（FP32 6144） |
| 31 | 800.622 | 802.858 | 2.236 | 362 | 163965 | AI_VECTOR_CORE | `ZerosLike` |
| 32 | 802.880 | 806.746 | 3.866 | 362 | 163966 | AI_VECTOR_CORE | `_pool_kernel` |
| 33 | 806.768 | 809.618 | 2.850 | 362 | 163967 | AI_VECTOR_CORE | `RmsNorm` |
| 34 | 809.640 | 813.624 | 3.984 | 362 | 163968 | AI_VECTOR_CORE | `_write_pcp_ring_rows_kernel` |
| 35 | 813.646 | 815.558 | 1.912 | 362 | 163969 | AI_VECTOR_CORE | `ZerosLike` |
| 36 | 815.580 | 816.231 | 0.651 | 362 | 163970 | SDMA_SQE | `MEMCPY_ASYNC` |
| 37 | 816.963 | 828.972 | 12.009 | 组 35 | — | HCCL | `AllGather`（BFP16 3072） |
| 38 | 829.842 | 833.116 | 3.274 | 362 | 163979 | AI_VECTOR_CORE | `GatherV2` |
| 39 | 833.138 | 836.527 | 3.389 | 362 | 163980 | AI_CORE | `MatMulV3` |
| 40 | 836.549 | 841.162 | 4.613 | 362 | 163981 | AI_VECTOR_CORE | `RmsNorm` |
| 41 | 841.184 | 844.805 | 3.621 | 362 | 163982 | AI_VECTOR_CORE | `InplacePartialRotaryMul` |
| 42 | 844.827 | 850.114 | 5.287 | 362 | 163983 | AI_VECTOR_CORE | `_write_mxfp4_indexer_cache_kernel` |
| 43 | 850.136 | 853.011 | 2.875 | 362 | 163984 | AI_VECTOR_CORE | `InplacePartialRotaryMul` |
| 44 | 853.033 | 857.082 | 4.049 | 362 | 163985 | AI_VECTOR_CORE | `KvCompressEpilogV2` |
| 45 | 857.152 | 884.301 | 27.149 | 362 | 163987 | MIX_AIC | `QuantLightningIndexerV2` |
| 46 | 884.323 | 890.142 | 5.819 | 362 | 163988 | AI_VECTOR_CORE | `_prepare_indexer_indices_kernel` |
| 47 | 890.212 | 906.895 | 16.683 | 362 | 163990 | MIX_AIC | `MqsmlaKernel` |
| 48 | 906.917 | 908.871 | 1.954 | 362 | 163991 | AI_VECTOR_CORE | `Neg` |
| 49 | 908.893 | 914.121 | 5.228 | 362 | 163992 | AI_VECTOR_CORE | `InplacePartialRotaryMul` |
| 50 | 914.143 | 919.590 | 5.447 | 362 | 163993 | MIX_AIV | `DynamicMxQuant` |
| 51 | 919.612 | 964.157 | 44.545 | 362 | 163994 | AI_CORE | `TransposeQuantBatchMatMul` |
| 52 | 964.179 | 967.673 | 3.494 | 362 | 163995 | MIX_AIV | `DynamicMxQuant` |
| 53 | 967.695 | 1003.604 | 35.909 | 362 | 163996 | AI_CORE | `QuantBatchMatmulV3` |
| 54 | 1003.626 | 1004.420 | 0.794 | 362 | 163997 | SDMA_SQE | `MEMCPY_ASYNC` |
| 55 | 1004.442 | 1009.200 | 4.758 | 362 | 163998 | AI_VECTOR_CORE | `HcPost` |

## 4．优化待办

### 4.1．评估用槽位映射替代 SWA KV 重排（C 节 #14）

本次 #11～15 算子耗时合计 21.042 μs，其中 #13 通信 11.693 μs，#14 本地重排 3.114 μs。方案保留 AllGather，目标是省去对整块 KV 的一次读写。3.114 μs 是当前算子耗时，净收益还需扣除映射准备和写缓存路径的变化。

- [ ] 在元数据准备阶段生成按 rank 排列的槽位表。对每个有效调度行 i，令 `j = hidden_restore_idx[i]`，填写 `rank_slots[j] = slot_mapping[i]`。让 #15 直接消费 #13 的输出和新槽位表。上例中 `rank_slots[4] = slot_mapping[2]`，token 2 仍写入原槽位。
- [ ] 检查补齐行、无效槽、重复 token、多请求和跨块边界。未使用的行标成无效，若同一源行需写多个有效槽，保留原路径或单独处理。逐槽比对 SWA 缓存及注意力输出。
- [ ] 固定 PCP 度数、输入长度和批量，比较映射准备、#11～15 整段及端到端 prefill 耗时，确认移除 #14 后是否有净收益。

### 4.2．评估 D4 的 #38 GatherV2

- [ ] 核对 #37 后的压缩条目顺序与 Indexer K、主 KV 两路 RoPE 位置和缓存槽位的对应关系。只有两路都能保持一致，才尝试消除 #38，并分别比对两套缓存、Top-K 和注意力输出。

### 4.3．让主 Q RoPE 与 SWA KV 通信、写缓存重叠（B 节 #16）

本次流 362 上，#8 主 Q 升维在 69.553 μs 结束，随后执行 #11～15 的 SWA KV 缓冲准备、通信、重排和写缓存。#15 在 92.298 μs 结束，#16 主 Q RoPE 在 92.320 μs 才开始。**22.767 μs 是主 Q 就绪到旋转开始的间隔，其中已有其他工作。** 仅移动 #16 时，本样本可掩盖的旋转耗时上限为 5.981 μs，实际收益需扣除同步和资源竞争开销。

- [ ] 对照 [多流 QKV](../../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v41.py#L608) 和 [主 Q 旋转调用点](../../vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v41.py#L477)，保留 #11～15 的现有调度。#8 完成后记录事件，让辅流 358 等待该事件并执行 #16，尝试与 #13 AllGather 重叠。
- [ ] 检查原有主流等待辅流的位置，避免把 #16 也纳入 SWA 写缓存前的等待。确认 Q、cos、sin 的跨流生命周期，在首次读取旋转后 Q 之前等待完成事件，并避免原调用点重复旋转。
- [ ] 固定输入和并行配置，比对主 Q、SWA 缓存与注意力输出。用双流时间线核实实际重叠，比较 HcPre 到 HcPost 整段及端到端 prefill 耗时。

### 4.4．借鉴 FFN GateUp 合并 C2 的 Wkv 和 Wgate 投影（D1 节 #19、#20）

两次 MatMulV3 共用 #18 的 FP32 输入，本次合计 649.203 μs，占采样段的 64.33%。这个数字是优化前的耗时，合并投影仍需完成相同的乘加运算。C2 的门控按通道在相邻两个 token 间做 Softmax，再加权求和，与 FFN 的逐 token SiLU 门控不同。

如果只以本段为基准，在其他耗时不变时，吞吐提高 20% 意味着耗时从 1009.200 降至 841.000 μs。若只优化 #19、#20，两项合计需减少 168.200 μs，约 25.91%。这是目标反推值。判断整机收益还要看三个 C2 Full 在各 PP 阶段的实际占比和流水线瓶颈。

- [ ] 核对 #18～20 的投影路径。[PCP 路径 _compress_local_c2](../../vllm-ascend-vq2a8/vllm_ascend/attention/context_parallel/dsa_v41_cp.py#L669) 先将输入转 FP32，再分别调用 `wkv` 和 `wgate`。紧随其后的拼接、索引、掩码、AllGather、池化与环形缓存写入也符合这条路径。由此推断这是带 PCP 的 C2 Full。仅凭 MatMulV3 名称无法确定硬件内部计算精度，需用 Task 163946、163947 的输入类型、shape 和调用栈复核。
- [ ] 在加载权重时沿输出维拼接 Wkv 和 Wgate，保持原计算精度，用一次 5120 → 1024 投影生成 [T, 1024]，前后各 512 维分别对应 KV 和 Gate。检查 D2 能否直接使用合并结果省去 #22 ConcatD，以及 D3 池化能否直接读取分片视图，避免新增连续化拷贝。
- [ ] 固定输入和 PCP 配置，对比两路投影、池化结果、Ring 状态和注意力输出，覆盖跨卡配对及奇数长度前缀。比较投影、D1～D3、整段 Attention 和端到端 prefill 耗时。
- [ ] 单独评估投影与 Softmax、加权池化的进一步融合。跨卡配对要等 #30 提供前驱行，需保留边界处理和 Ring 先读后写的顺序。

### 4.5．评估 #39 后并行写入 Indexer K 和主 KV 缓存（E 与 D4）

本次 #40～42 的算子耗时合计 13.521 μs，#43～44 合计 6.924 μs。按两路耗时不变、完全重叠估算，最多可掩盖较短一路的 6.924 μs。五个算子均标为 AI_VECTOR_CORE，实际收益取决于 AIV 资源竞争和跨流同步开销。

- [ ] 在 #39 投影完成后记录事件。主流继续执行 #40～42，辅流等待事件后执行 #43～44，保证原地旋转不会覆盖 #39 尚未读完的输入。
- [ ] 确认两路缓存写入的物理地址不冲突，检查 `latent`、位置表及槽位映射的跨流生命周期。#45 检索前确保 #42 写入完成，#47 读取主 KV 前确保 #44 写入完成。若共享缓冲更早被复用，须提前同步。
- [ ] 固定输入和并行配置，对比两套缓存、Top-K 索引及注意力输出。检查双流时间线中两路的实际重叠和单算子耗时变化，并比较 #39～47、整段 Attention 和端到端 prefill 耗时。

### 4.6．简化 PCP 边界发送行打包（D2 节 #21～29）

这 9 条操作从初始化到 MaskedFill 共跨 24.910 μs。

- [ ] 评估直接按发送索引读取 KV 和门控分数、无效行写零，减少拼接和中间张量。#30 交换前驱行后才能完成跨分块池化，#34 更新环形缓存要保留先读后写顺序。

### 4.7．评估四个 Triton 内核的优化收益

[池化和环形缓存](../../vllm-ascend-vq2a8/vllm_ascend/ops/triton/compressor/compressor_triton.py)、[Indexer K 写入](../../vllm-ascend-vq2a8/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py)、[索引整理](../../vllm-ascend-vq2a8/vllm_ascend/ops/triton/prepare_indexer_indices.py) 对应 #32、#34、#42、#46，合计 18.956 μs（1.88%）。这是可直接按名称对应的四项，不能据此认定全部 Triton 开销。

- [ ] 分别统计四项在各层的调用次数和关键路径耗时，结合相邻算子的读写依赖评估融合收益。

### 4.8．清理冗余搬运与置零

以本页 55 条原始算子记录为基线，逐项核对当前实现。原记录早于 C2 双投影融合，#21、#25 在非空 Rank 的融合路径中已消除。

- [x] 调整 #11～12、#35～36 的 AllGather 输入缓冲。满行且连续时直接使用原张量，短行仅对尾部补零并复制有效行；保留空 Rank 参与通信。已做 CPU 数据检查，NPU profiling 待验证。
- [ ] 检查 #31 池化输出置零的读取范围，以及 #54 搬运的实际来源和消费者；仅在证明完整覆盖或不被读取后消除。
- [ ] 对比缓存和注意力输出，覆盖 PCP 跨卡、空 Rank、不同长度与图模式，再通过 profiling 验证算子消失和实际收益。
