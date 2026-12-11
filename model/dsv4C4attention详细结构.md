# dsv4C4attention详细结构

更新：2026-12-11。对象：`C:\code\vllm-ascend-vq2a8` 中非 VQ 的 C4 路径，核对版本 `19f0fecdf`。
> profiling 的 Task、shape 和耗时来自主对话分两次提供的记录，现已补入 132198～132230 的后半段明细；当前无 D: 盘，未重读原始 CSV/调用栈。功能对应依据本地代码，采集版本可能不同；Task 编号不连续，不表示列出了期间全部事件。
原文件：`D:\profiling\vq2a8\基线PD分离40并发\vllm_profile_parsed_20261126_173504_071182\批次1\D\批次1_D_ep1\kernel_details.csv`。

## 1．总体流程与子流程说明

**C4 是压缩比例 4，不是第 4 层。总图每个格子对应下方一个子流程；只在子图内展开算子。** C=Cube，V=AIV/Vector及搬运；箭头表示依赖；核数、利用率和实际重叠程度以采集记录为准。

### 总体：各格子对应 A～I 子流程

```mermaid
flowchart TB
    A["A 输入与HC前处理"] --> B["B 计算主Q"]
    A --> C["C 计算SWA KV"]
    A --> D["D 计算主C4压缩KV"]
    A --> E["E 计算indexer K"]
    B -. "共享低秩latent" .-> F["F 计算indexer Q"]
    A --> G["G head权重与TopK检索"]
    E --> G
    F --> G
    B --> H["H 核心稀疏attention"]
    C --> H
    D --> H
    G --> H
    H --> I["I 输出投影与HC写回"]
    A -. "保留residual / post / comb" .-> I
```

### A．输入与 HC 前处理

```mermaid
flowchart LR
    AX["X [40,4,4096]"] --> AP["HcPre"]
    AP --> AN["输入RMSNorm<br/>x [40,4096]"]
```
保留原始 residual、post、comb 供 I 使用；132167 另行清零输出缓冲。优化：HC 生成连接系数并汇合输入，后续 attention 只计算一次。

#### 四路残差的来源

HC=Hyper-Connections（超连接），是残差连接的扩展；mHC=Manifold-Constrained Hyper-Connections。
模型入口执行 `embedding.unsqueeze(1).repeat(1,hc_mult,1)`，本次 hc_mult=4：`[40,4096]→[40,4,4096]`。
初始 4 路相同，后续按不同系数混合和写回，可逐渐不同。4 路残差与 32 个 local heads、C4 压缩比例独立，不能算成 128 个头。
**先汇合为一个 [40,4096] 输入，再生成 32×512 的 Q；不是每路各算一套 attention。**

#### 图中 HcPre 的内部计算

参数：`hc_fn [24,16384]、hc_scale [3]、hc_base [24]`；24=4 个 pre + 4 个 post + 16 个 comb。
以下每个 token 独立计算；忽略 HF32 舍入等数值细节，εn/εh 分别表示 norm_eps/hc_eps：

```text
z = flatten(X)                              # [40,16384]
r = rsqrt(mean(z²) + εn)                     # 每 token 一个 RMS 缩放
m = (z @ hc_fn.T) * r                        # [40,24]
m_pre, m_post, m_comb = split(m, [4,4,16])
pre  = sigmoid(scale[0]*m_pre  + base_pre) + εh
post = 2*sigmoid(scale[1]*m_post + base_post)
L    = reshape(scale[2]*m_comb + base_comb, [40,4,4])
comb = softmax(L, dim=-1) + εh
comb = comb / (列和 + εh)
继续按 hc_sinkhorn_iters 交替做行、列归一化
h = sum_i(pre_i * X_i)                       # 原始 X 的加权汇合
返回 h [40,4096]、post [40,4]、comb [40,4,4]
```

pre 采用 Sigmoid，系数和不必为 1，因此不是必然的加权平均；每路一个标量作用于该路全部 4096 维。
post 是未来写回比例；comb 经 Sinkhorn 成为近似双随机矩阵（非负、行列和接近 1），约束残差混合尺度。
本次 BF16 输入对应 h 为 BF16、post/comb 为 FP32；v2 不单独返回已用于汇合的 pre。input_layernorm 是之后另一项归一化。

代码：[Decoder 前处理](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py:823)、[HcPre 数学参考](C:/code/vllm-ascend-vq2a8/tests/e2e/nightly/single_node/ops/singlecard_ops/test_hc_pre.py:82)。

### B．计算主 Q

```mermaid
flowchart LR
    BQ["MX量化 · V"] --> BA["wq_a · C<br/>4096→1024"]
    BA --> BN["q_norm<br/>MX量化 · V"]
    BN --> BB["wq_b · C<br/>1024→32×512"]
    BB --> BR["head Norm<br/>部分RoPE · V"]
```
优化：两段低秩投影；末 64 维旋转；兼容时 132168 的量化 hidden/scale 供 C 复用，132175 的量化 latent/scale 供 F 复用。主 Q 输出 [40,32,512]。

#### 低秩 Q：为什么是两次投影

Q 是查询向量。普通投影为 `Q=hWq`；本模型为 `qa=hWqa → qr=RMSNorm(qa) → Qproj=qrWqb`。
之后才做 reshape、head RMSNorm、RoPE。`wq_a` 输出是低秩中间表示；`wq_b` 真正生成各 head 的 Q。
设输入宽度 d、Q 输出宽度 D、中间宽度 r：单投影参数/MAC 为 `dD`，两段为 `dr+rD`；r 足够小时可节省参数和理论计算量。
该结构从训练时就采用；中间 RMSNorm 稳定尺度，也使整条链通常不能等价合并为固定 Wq。理论 MAC 减少不等于延迟同比减少。
`q_lora_rank=1024` 是低秩宽度，不代表正在做 LoRA 微调；Q latent 同时供 indexer 的 Q 分支使用。

#### 量化矩阵乘的输入与输出

**以下以当前代码的 W8A8_MXFP8 线性层为例；仅凭 DynamicMxQuant/QuantMatmulV5 名称，不能断定采集时权重一定为 FP8。**

- `DynamicMxQuant` 是 `BF16→FP8+scale`；权重在该方案下已存为 FP8+分组 scale。
- `QuantMatmulV5` 接收低精度矩阵和 scale，在算子内部完成乘法、累加及尺度处理，**各次矩阵乘都输出 BF16**。
- 没有先在外部展开完整 BF16 权重/激活再调用普通矩阵乘；内部如何处理低精度由算子实现决定。
- BF16 与 FP16 是不同格式；“恢复为 BF16”只表示结果格式，不代表量化误差无损恢复。
- 低精度投影可减少权重带宽和计算成本；真正采集所用的权重格式还需量化配置或 CSV 输入类型确认。

实现：[FP8 权重定义](C:/code/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:86)、[量化矩阵乘及输出 dtype](C:/code/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:154)。

#### 四个输入与 scale 的形状

以提供的 wq_a shape 为例（矩阵逻辑做 `x @ W.T`）：

| 输入 | shape | 含义 |
| --- | --- | --- |
| 量化激活 x | `[40,4096]` | 当前 token hidden 的低精度数据。 |
| 量化权重 W | `[1024,4096]` | 生成 1024 维 latent 的投影权重。 |
| 权重 scale | `[1024,64,2]` | 每个输出通道沿 K 轴的分组 scale。 |
| 激活 scale | `[40,64,2]` | 每个 token 沿 K 轴的分组 scale。 |

MX 分组宽度 32：4096/32=128 个 scale，以相邻两组为一对存成 `64×2`。末维 2 不是 scale+zero_point。
该 scale 布局不等于后续 KV cache 的分组方案：当前 KvCompressEpilog 按 64 维一组，scale 存 BF16。

#### RoPE 的位置与计算资源

输入端加一次 `token embedding + position embedding` 是常见绝对位置 embedding 用法；RoPE 则旋转每层新生成的 Q/K。
每层权重与 hidden 不同，因此各层新 Q/K 都要应用对应位置的旋转，不能用输入 embedding 旋转一次来替代。
本次 132191 处理主 Q，132180 处理当前 KV；每个 512 维向量只旋转最后 64 维，前 448 维不变。
sin/cos 表可预计算复用；同一层历史 K 一般旋转后写 cache，decode 读取时无需重新旋转全部历史 K。
因此“表只算一次”“历史 K 写缓存前旋转一次”，均不等于“整个模型只做一次 RoPE”。
`InplacePartialRotaryMul` 是对指定维度原地做 sin/cos 旋转，包含分量重排、逐元素乘加和类型转换；sin/cos 已作为输入准备好。

### C．计算近期 SWA KV

```mermaid
flowchart LR
    CX["复用B的量化hidden<br/>或单独量化"] --> CK["wkv · C<br/>4096→512"]
    CK --> CR["kv_norm<br/>部分RoPE · V"]
    CR --> CC["KvCompressEpilog · V<br/>近期KV写入HBM SWA cache"]
```
优化：各 Q head 共用一份 KV；epilog 融合量化、打包及槽位写入。并行：B 的 Norm/量化与 C 的矩阵乘可重叠，B 的 wq_b 与 C 的 Norm/RoPE/写缓存可重叠。

#### 共享 KV 与缓存写入

`[40,4096]→[40,512]` 是当前 token 的 KV 投影，token 数不变；各主 Q head 共用 1 个 KV head，逻辑 KV 为 `[40,1,512]`。
`KvCompressEpilog` 量化/打包并按槽位写 HBM cache；SWA 分支的该算子不以 C4 聚合为目的，SWA cache 也不是 Compressor 的输入源。
132181 处理近期 SWA KV，132216 处理主压缩 KV；二者都按 slot_mapping 写预分配 HBM 槽位。当前 fp8_bf16 方案按 64 维一组量化非 RoPE 部分、scale 存 BF16，最后 64 维 RoPE 保留 BF16。

代码：[Q/KV 多流复用与计算](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2666)、[缓存格式与写入](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_attn_kv_plan.py:224)。

### D．计算主 attention 的 C4 压缩 KV

```mermaid
flowchart LR
    DM["CompressorMetadata · V"] --> DC["Compressor · C+V<br/>hidden + state → 512维压缩KV"]
    DC --> DW["KvCompressEpilog · V<br/>主压缩KV写入HBM cache"]
```
优化：metadata 可按组复用；Compressor 融合投影、门控聚合、Norm、RoPE；窗口 8、步长 4，state 跨调用延续。cache 为 448维FP8+64维BF16及scale。
多流：D 的 Compressor 可提前在辅助 stream 启动，与 B 尾部、E/F 准备重叠；两套 Compressor 不互相依赖。消费其结果前等待完成事件，不保证所有阶段同时执行。

#### 压缩、重叠窗口与增量输入

主 attention 和 indexer 各有独立的 `wkv、wgate、ape、norm、state_cache`。共同计算可概括为：
`wkv 特征 + softmax(wgate 分数 + APE) → 加权聚合 → RMSNorm → RoPE → 压缩表示`。
C4 启用 `overlap=True、coff=2`：主投影宽度为 `2×512=1024`，indexer 为 `2×128=256`；最终仍输出 512/128 维。
重叠窗口覆盖最多 8 个历史 token、步长 4：如一条目覆盖 1～8，下条覆盖 5～12，共享 5～8；每新增 4 token 形成一个位置，所以仍为 C4。开头缺失历史按无效位置处理，不读取未来。
它不是简单把 4 个向量取平均；这些投影、softmax、归一化和 RoPE 融合在 Compressor kernel 内。
**增量输入：**Compressor 接收本次处理的 hidden，结合已有 `state_cache` 延续聚合，无需每轮重传全部历史；首次 prefill 传当前 prompt，分块 prefill 传当前块，decode 传本轮新 token。
`state_cache` 原地更新，保存跨调用衔接和重叠聚合所需状态；它与主 attention/indexer 真正读取的压缩 KV/K 缓存不同。
达到压缩边界后，新生成的有效条目按 `slot_mapping` 写入预分配的 HBM 压缩缓存，逻辑上扩展历史，物理上不是拼接整个 cache。输入 `[8192,4096]` 的 8192 只表示本次 token 槽位数，不能据此判断是否传了完整 prompt。

#### 图中 Metadata 的代码与作用

`_compute_metadata` 是 Python 包装；有预计算/组内缓存时复用，否则调用 `torch.ops._C_ascend.compressor_metadata`。
底层是 AscendC 的 `CompressorMetadata`，不是 Triton；从已有 RoPE 表选取压缩位置 sin/cos，并按 block table 生成 slot_mapping。
调用链：[compressor.py:188](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/compressor.py:188) → [dsa_v1.py:141](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:141) → [C++ 绑定](C:/code/vllm-ascend-vq2a8/csrc/torch_binding.cpp:1209) → [AIV_ONLY kernel](C:/code/vllm-ascend-vq2a8/csrc/attention/compressor_metadata/op_kernel/compressor_metadata.cpp:7)。

#### D/E 两套 Compressor 的输入 shape 对照

以下是另外提供的 `8192 token/3 序列槽位` 样本，不要混作上文 40 token 调用。按分号顺序对应 Python/算子输入：

| 参数 | 主 attention Compressor | indexer Compressor | 含义 |
| --- | --- | --- | --- |
| x | `[8192,4096]` | `[8192,4096]` | 本次输入 token 槽位与 hidden 宽度。 |
| wkv | `[1024,4096]` | `[256,4096]` | 特征投影权重，输出宽度 coff×head_dim。 |
| wgate | `[1024,4096]` | `[256,4096]` | 独立的门控分数投影权重。 |
| state_cache | `[80021,2,2048]` | `[80021,2,512]` | 物理 block 数、每 block 状态行数、每行状态宽度。 |
| ape | `[4,1024]` | `[4,256]` | 组内 4 个位置的可学习分数偏置，覆盖两套重叠特征。 |
| norm_weight | `[512]` | `[128]` | 聚合后 RMSNorm 权重，表明最终特征宽度。 |
| rope_sin | `[2051,64]` | `[2051,64]` | 本次压缩输出预留行的 sin。 |
| rope_cos | `[2051,64]` | `[2051,64]` | 对应 cos；都是 64 维旋转部分。 |
| state_block_table | `[3,66560]` | `[3,66560]` | 3 个序列槽位各自的物理状态 block 映射；66560 是表容量。 |
| cu_seqlens | `[4]` | `[4]` | 3 条序列的累计输入边界；shape 不能说明各序列分了多少 token。 |
| seqused | 空/None | 空/None | 此调用未传。 |
| start_pos | `[3]` | `[3]` | 各序列本次输入的起始位置。 |

state_cache 末维 `2048=2×coff×512=KV状态1024+分数状态1024`；indexer 的 `512=256+256`。
中间维 2 是每 block 的状态行数，**不是 K/V 两份**。80021 是已分配 block 容量，不是本次处理或历史有效 token 数。
当前打包输入预留压缩行数 `min(T,T//4+B)`：`min(8192,2048+3)=2051`；额外行覆盖序列边界情况，不代表都有有效输出。
因此本次分配的输出为 `[2051,512]` 和 `[2051,128]`；不是整个历史压缩 cache 的长度，有效行由 metadata 决定。
依据：[参数顺序](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/compressor.py:215)、[输出分配](C:/code/vllm-ascend-vq2a8/csrc/torch_binding.cpp:1077)、[metadata 容量](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:1935)。

### E．计算 indexer 的压缩 K

```mermaid
flowchart LR
    EM["CompressorMetadata · V"] --> EC["Compressor · C+V<br/>hidden + 独立state → 128维K"]
    EC --> EH["Hadamard · C<br/>×1/√128 · V"]
    EH --> EW["IndexerCompressEpilogV2 · V<br/>检索K与scale写入HBM cache"]
```
优化：用较小的 128 维表示检索；Hadamard 改善量化分布；epilog 一次处理 K 量化/打包和 K/scale 写入。当前多流路径里 E 的 Compressor 在主 stream 准备，可与 D 的 Compressor 重叠。

#### Hadamard 不是 RMSNorm

132194 的 Hadamard 是固定 ±1 矩阵，代码用 `F.linear(x,H)` 做矩阵乘，132195 再乘 1/√128；indexer Q 的 132206/132209 做相同变换。
它是换基、混合维度，不是输入相关的 RMSNorm；归一化后保持向量长度和 Q/K 点积（忽略数值误差），可改善量化分布。示意：`[10,0]→[7.07,7.07]`。
D/E 两套 Compressor 共享输入 hidden，但各有独立权重和 state；不是分别压 Q、KV。前者生成主 attention 内容，后者生成检索表示。

代码：[Hadamard](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:61)、[检索 K/scale 的融合写入](C:/code/vllm-ascend-vq2a8/vllm_ascend/device/device_op.py:1607)。

### F．计算 indexer Q

```mermaid
flowchart LR
    FL["来自B的1024维latent<br/>兼容时复用量化数据/scale"] --> FQ["indexer.wq_b · C<br/>1024→64×128"]
    FQ --> FR["部分RoPE · V"]
    FR --> FH["Hadamard · C<br/>×1/√128 · V"]
    FH --> FF["动态量化 · V<br/>检索Q FP8 + scale"]
```
优化：共享主 Q latent，避免重复低秩下投影；仅末 64 维 RoPE；低精度检索。132206 处理 Q，E 中 132194 处理 K，二者使用相同正交变换而非重复处理一个张量。
并行：F 的 132199 矩阵乘可与 E 的 132198 检索缓存写入重叠。
主 Q 为 32 个 local heads；这里是 64 个 index heads，每 head 128 维，展平为 `[2560,128]` 后变换，再恢复形状。

代码：[检索 Q 投影、RoPE、Hadamard](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:563)。

### G．计算 head 权重并做 TopK 检索

```mermaid
flowchart LR
    GW["weights_proj · C<br/>4096→64"] --> GS["×1/√128/√64<br/>转FP32 · V"]
    GS --> GT["LightningIndexer<br/>TopK位置索引，上限1024"]
    GK["E的128维K cache + scale"] --> GT
    GQ["F的量化Q + scale"] --> GT
```
优化：扫描有效压缩候选而非原始逐 token K，利用 128 维和 FP8 打分；最终只返回位置。G 的权重投影放辅助 stream，可与 F 的 132215 量化、D 的 132216 主 KV 写入重叠。
132216 在 132220 前；推迟主压缩 KV 写入是当前 CV 调度安排，不是必须等待 TopK。其地址来自 slot_mapping，不依赖检索结果。

#### 扫描哪些历史位置

两套 Compressor 都读取 hidden；分布在不同 stream 是重叠调度，不表示分别压 Q 和 KV。令 L 为该请求历史 token 数，Lc≈L/4：

| 分支 | 压缩缓存逻辑形状 | 用途 |
| --- | --- | --- |
| indexer Compressor | `[Lc,128]` | 生成检索 K，配合 indexer Q 打分，输出 TopK 位置索引。 |
| 主 attention Compressor | `[Lc,512]` | 生成实际参与主 attention 的历史 KV，按 TopK 索引读取。 |

正常执行 indexer 时，会扫描该请求全部有效、可见的 128 维压缩 K 候选；不是扫描原始逐 token K，也不是全量读取 512 维主压缩 KV。
例如 L=8192，则约扫描 `[2048,128]`，选出位置后，主 attention 读取 `[TopK,512]`，再结合近期 SWA KV。取整、未满 4 token 的尾部和有效位置由 metadata 处理；物理 cache 另有分页及 padding。
这里 C4/CSA 用 indexer 做动态稀疏选择；本实现 C128 不使用这套 indexer TopK。稀疏注意力是大类，SWA 只看近期窗口也属于稀疏方式。

代码：[head 权重与 CV 重叠调度](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:623)、[TopK 调用](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:247)。

### H．核心稀疏 attention

```mermaid
flowchart LR
    HI["B主Q + C近期KV<br/>D主压缩KV + G的TopK索引"] --> HA["MixedQuantSparseFlashMla<br/>打分 / 归一化 / Value汇聚"]
    HL["L//4<br/>L%4 · V"] --> HA
    HA --> HO["attention结果 [40,32,512]"]
```
优化：读取 SWA 近期 KV 和选中的压缩历史，使用混精 cache 与融合 attention。indexer 的 128 维 K 不作为这里的 Value。

#### 这里的稀疏 attention 与 MLA

| 机制 | 压缩对象 | 主要目的 |
| --- | --- | --- |
| Q 低秩投影 | 每个 token 的 Q 特征生成过程 | 减少参数、理论计算及训练激活显存；不直接减少 KV cache。 |
| V2/V3 MLA 核心 | 每个 token 的 K/V 特征压成共享低维 latent | 减少推理 KV cache。 |
| V4 C4/CSA | 历史序列位置及表示，配合 TopK 选择 | 减少参与 attention 的历史 KV 数量。 |

Q 低秩投影与 MLA 的 KV 压缩可独立选择，DeepSeek 将它们组合使用；仅凭两段 Q 投影不能把整个 C4 attention 称为 MLA。
`_split_seqused` 按当前代码返回 `L//4` 和 `L%4`；前者是完整压缩单元数，后者是压缩边界余数。

代码：[长度拆分](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/mixed_quant_sparse_flash_mla.py:80)、[核心 attention 适配与调用](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/mixed_quant_sparse_flash_mla.py:167)。

### I．输出投影与 HC 写回

```mermaid
flowchart LR
    IC["复制输出"] --> IR["sine取负<br/>末64维逆RoPE · V"]
    IR --> IA["MX量化<br/>分组wo_a · C<br/>4组低秩投影"]
    IA --> IB["再量化<br/>wo_b · C<br/>回到 [40,4096]"]
    IB --> IH["HcPost + A保留的状态<br/>更新4路残差 [40,4,4096]"]
```
优化：分组低秩输出投影和 MXFP8 矩阵乘；按 post/comb 写回多路残差。wo_a 的 4 组不是 HC 的 4 路；[40,32,512]→[40,4,4096] 只是 reshape。

#### 输出分组的 shape

`[40,32,512]→[40,4,4096]` 的 4 是 o_groups；每组输入 4096=32×512/4，wo_a 每组输出宽度按后续形状推得为 1024。
随后 `[40,4,1024]→[40,4096]→wo_b→[40,4096]`；输入/输出同为 4096 不表示没计算，权重会重新混合特征。HcPost 未在提供的 Task 表中单独列号。

#### 图中 HcPost 如何写回四路

HcPre 前先保存 `residual=X.clone()`；同一份模块输出 `A=Attention(Norm(h))`（含输出投影）按不同系数写回。
按代码 comb 的“来源路 j、目标路 i”方向：`X'_i = post_i*A + Σ_j X_j*comb[j,i]`。
不同投影输出行和偏置可生成不同 post/comb；这是连接系数不同，不是四套 attention 权重。系数随输入变化，也可能相同。
若 comb 暂取单位矩阵，初始各路都是 x，而 post 为 0.2/0.5/0.8/1.1，则各路为 `x+0.2A、x+0.5A、x+0.8A、x+1.1A`（仅示意）。
HcPost 后仍为 `[40,4,4096]`，继续进入后续模块；MLP 外围重复类似处理。模型末尾另有 hc_head 最终聚合多路。

代码：[复制输出与逆 RoPE](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2519)、[分组 wo_a](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2272)、[展平与 wo_b](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2431)、[HcPost 索引方向](C:/code/vllm-ascend-vq2a8/tests/e2e/nightly/single_node/ops/singlecard_ops/test_hc_post.py:39)。

上述共享、跨流重叠均为当前代码的条件路径；历史精确同步以原 trace 为准。依据：[D提前启动](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2785)、[检索准备及等待](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:458)、[G与F/D的CV调度](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:633)。

## 2．算子耗时速查

按 A～I 子流程查阅，原理、优化和并行关系见对应子图。耗时为单次设备执行 μs，跨流存在重叠，不能直接相加作为整层延迟。
原记录主 Q 位于 stream 416、近期 KV 和 head 权重投影位于 stream 413；当前实现的具体调度是条件路径，不代表每个子流程独占一条 stream。

| 子流程 | Task | 算子 | μs | 对应代码与作用 |
| --- | --- | --- | ---: | --- |
| A | 132165 | HcPre | 11.996 | `hc_pre`：4 路汇合为 `[40,4096]`，生成 post、comb。 |
| A | 132166 | RmsNorm | 5.696 | `input_layernorm`：归一化各投影共用的 hidden。 |
| A | 132167 | InplaceZero | 3.612 | 对应当前代码 `new_zeros`：初始化 attention 输出/输出投影输入 `[40,32,512]`。 |
| B | 132168 | DynamicMxQuant | 4.770 | `cv_wq_a.quantize`：动态量化 hidden，生成数据和 scale；条件满足时供 wkv 复用。 |
| B | 132169 | QuantMatmulV5 | 6.994 | `wq_a`：矩阵乘，将 `4096→1024`，生成低秩 Q latent。 |
| B | 132174 | RmsNorm | 5.797 | `q_norm`：归一化 1024 维 latent，也供 indexer 使用。 |
| B | 132175 | DynamicMxQuant | 3.670 | `cv_wq_b.quantize`：再次量化 q_norm 结果，供 wq_b 使用。 |
| B | 132182 | QuantMatmulV5 | 15.217 | `wq_b`：矩阵乘 `1024→16384`，再视图展开为 `[40,32,512]`；不只是 reshape。 |
| B | 132190 | RmsNorm | 4.047 | 每个 Q head 做 512 维 RMSNorm，不带可学习 gamma。 |
| B | 132191 | InplacePartialRotaryMul | 4.194 | 主 Q 的最后 64 维 `[448:512]` 做 RoPE。 |
| C | 132172 | QuantMatmulV5 | 5.732 | `wkv`：矩阵乘 `4096→512`，生成当前 token 的共享 KV。 |
| C | 132179 | RmsNorm | 5.777 | `kv_norm`：归一化当前 KV。 |
| C | 132180 | InplacePartialRotaryMul | 4.663 | 当前 KV 的最后 64 维做 RoPE。 |
| C | 132181 | KvCompressEpilog | 3.490 | `_write_kv_cache`：写近期 SWA cache，按方案转换/量化打包，不是 4:1 历史聚合。 |
| D | 132187 | CompressorMetadata | 16.665 | 主压缩分支：准备压缩位置的 cos/sin、缓存 slot_mapping。 |
| D | 132188 | Compressor | 37.637 | 主 compressor：产生 512 维压缩 KV，更新自己的 state_cache。 |
| D | 132216 | KvCompressEpilog | 8.505 | `scatter_attention_compressed_kv`：量化、打包 512 维主压缩 KV；当前方案的 448 维非 RoPE 存 FP8，64 维 RoPE 保留 BF16，另存 scale。 |
| E | 132192 | CompressorMetadata | 14.180 | indexer 压缩分支：准备位置及写缓存元数据。 |
| E | 132193 | Compressor | 53.411 | indexer compressor：产生 128 维压缩 K，更新自己的 state_cache。 |
| E | 132194 | Matmul | 3.867 | `hadamard_linear`：128 维压缩 K 做 Hadamard 变换。 |
| E | 132195 | Muls | 3.232 | Hadamard 归一化：按当前代码乘 `128**-0.5≈0.088388`。 |
| E | 132198 | IndexerCompressEpilogV2 | 4.404 | `indexer_quant_scatter_part1`：量化、打包 128 维检索 K，同时写 K cache 与 scale cache。 |
| F | 132199 | QuantMatmulV5 | 9.337 | indexer 自己的 `wq_b`：共享 latent `[40,1024]→[40,8192]→[40,64,128]`，即 64 个检索 head。 |
| F | 132202 | InplacePartialRotaryMul | 5.057 | 对 indexer Q 的最后 64 维 `[64:128]` 做 RoPE。 |
| F | 132206 | Matmul | 3.582 | `hadamard_linear`：将 Q 视为 `[2560,128]`，乘固定 Hadamard 矩阵；2560=40×64。 |
| F | 132209 | Muls | 3.221 | `hadamard_scale`：乘 `1/√128≈0.088388`。 |
| F | 132215 | DynamicQuantV2 | 4.372 | `quantize_query`：将 `[40,64,128]` 检索 Q 动态量化；当前 FP8 路径使用 E4M3FN，并生成 scale。 |
| G | 132213 | Matmul | 10.222 | `weights_proj(x)`：`[40,4096]→[40,64]`，为每 token 的 64 个检索 head 生成打分权重。 |
| G | 132218 | Muls | 2.138 | head 权重乘 `1/√128 × 1/√64≈0.0110485`，与 Hadamard 缩放不同。 |
| G | 132219 | InplaceCopy_Cast | 1.772 | `prepare_dsa_indexer_weights`：将 head 权重转 FP32，满足当前 FP8 indexer 接口。 |
| G | 132220 | VllmAscendQuantLightningIndexerV2 | 19.765 | 使用量化 Q、检索 K cache、Q/K scale 和 head 权重打分，输出压缩位置索引；本次记录的 TopK 上限为 1024，有效数受历史长度/掩码限制。 |
| H | 132221 | FloorDivides | 2.411 | `_split_seqused`：按当前代码对应 `L//4`，生成 `seqused_cmp_kv`（完整压缩单元数）。 |
| H | 132222 | RemainderTensorScalar | 2.391 | 同一方法的 `L%4`，生成 `cmp_residual_kv`，供核心算子处理压缩边界。 |
| H | 132223 | MixedQuantSparseFlashMla | 40.692 | 主 Q `[40,32,512]` 对 SWA KV、TopK 主压缩 KV 计算 QK 分数、带 mask/sink 的归一化及 Value 汇聚。 |
| I | 132224 | InplaceCopy_TensorMove | 3.068 | `o_proj_input[:actual_tokens]=attention_result`，复制到预分配的 `[40,32,512]` 缓冲区。 |
| I | 132225 | Neg | 2.030 | `-sin[:actual_tokens]`：取负的是 sine 参数，用来逆旋转，不是把 attention 输出取负。 |
| I | 132226 | InplacePartialRotaryMul | 4.290 | 输出各 head 的 `[448:512]` 做逆 RoPE。 |
| I | 132227 | DynamicMxQuant | 4.809 | 输出按组视为 `[40,4,4096]`，动态量化为 MXFP8+scale；reshape 不增加元素数。 |
| I | 132228 | TransposeQuantBatchMatMul | 21.417 | `_wo_a_bmm`：第一段输出投影 wo_a，4 组各自做低秩投影。 |
| I | 132229 | DynamicMxQuant | 3.821 | 各组低秩结果展平后，再量化供 wo_b 使用。 |
| I | 132230 | QuantMatmulV5 | 15.703 | `wo_b`：`[40,4096]→[40,4096]`，重新混合特征，映射回模型 hidden 空间。 |

## 3．源码与论文入口

- [模型与 HC 参数/前向](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py:505)；[4 路初始化](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py:1027)。
- [主 attention 及输出投影](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2496)；[cache 格式/量化](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_attn_kv_plan.py:224)。
- [Compressor](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/compressor.py:202)；[Indexer/Hadamard](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:77)。
- [HcPre 数学参考](C:/code/vllm-ascend-vq2a8/tests/e2e/nightly/single_node/ops/singlecard_ops/test_hc_pre.py:82)；[HcPost 索引方向](C:/code/vllm-ascend-vq2a8/tests/e2e/nightly/single_node/ops/singlecard_ops/test_hc_post.py:39)。
- [DeepSeek-V2 §2.1.2](https://arxiv.org/html/2405.04434v5#S2.SS1.SSS2)：Q 低秩压缩用于节省训练激活显存；§3.1.2 说明附加 RMSNorm。
- [V4 官方实现](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py)、[CSA 文档](https://huggingface.co/docs/transformers/v5.12.0/model_doc/deepseek_v4)、[RoPE 论文](https://arxiv.org/html/2104.09864v5)、[mHC 论文](https://arxiv.org/abs/2512.24880)。
- [已有模型结构 wiki](../wiki/deepseek-v4-model-structure.md)。源码行号可能随工作树变化；本页是代码/记录整理，未运行 NPU 测试。
