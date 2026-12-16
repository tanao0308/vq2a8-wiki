# dsv4C4attention详细结构

更新：2026-12-12。对象：`C:\code\vllm-ascend-vq2a8` 中非 VQ 的 C4 路径；第 1～3 节原结构核对版本 `19f0fecdf`，第 4 节新增 8192-token attention 实测，调度复核版本 `0e639b500`。
> profiling 的 Task、shape 和耗时来自主对话分两次提供的记录，现已补入 132198～132230 的后半段明细；当前无 D: 盘，未重读原始 CSV/调用栈。功能对应依据本地代码，采集版本可能不同；Task 编号不连续，不表示列出了期间全部事件。
原文件：`D:\profiling\vq2a8\基线PD分离40并发\vllm_profile_parsed_20261126_173504_071182\批次1\D\批次1_D_ep1\kernel_details.csv`。

## 1．总体流程与子流程说明

**C4 是压缩比例 4，不是第 4 层。总图每个格子对应下方一个子流程，并列出该流程的具体算子类型；子图再展开算子及依赖。** C=Cube，V=AIV/Vector及搬运；箭头表示依赖；核数、利用率和实际重叠程度以采集记录为准。

图中计算方格同时标注算子类型、作用及必要的 shape；复合方格用 `/` 列出类型或用 `→` 表示先后，不代表这些类型融合成一个 kernel。输入/输出张量、阶段分叉及同步汇合均标为“非算子”或“非数值算子”。第 1 节沿用 40-token 记录中的 `QuantMatmulV5`、`Matmul` 等名称；第 4 节使用 8192-token 实测的 `QuantBatchMatmulV3`、`MatMulV3` 等具体类型。

### 总体：各格子对应 A～I 子流程

```mermaid
flowchart TB
    A["A 输入与HC前处理<br/>HcPre / RmsNorm / InplaceZero"] --> B["B 计算主Q<br/>DynamicMxQuant / QuantMatmulV5<br/>RmsNorm / InplacePartialRotaryMul"]
    A --> C["C 计算SWA KV<br/>QuantMatmulV5 / RmsNorm<br/>InplacePartialRotaryMul / KvCompressEpilog"]
    A --> D["D 计算主C4压缩KV<br/>CompressorMetadata / Compressor<br/>KvCompressEpilog"]
    A --> E["E 计算indexer K<br/>CompressorMetadata / Compressor<br/>Matmul / Muls / IndexerCompressEpilogV2"]
    B -. "共享低秩latent" .-> F["F 计算indexer Q<br/>QuantMatmulV5 / InplacePartialRotaryMul<br/>Matmul / Muls / DynamicQuantV2"]
    A --> G["G head权重与TopK检索<br/>Matmul / Muls / InplaceCopy_Cast<br/>VllmAscendQuantLightningIndexerV2"]
    E --> G
    F --> G
    B --> H["H 核心稀疏attention<br/>FloorDivides / RemainderTensorScalar<br/>MixedQuantSparseFlashMla"]
    C --> H
    D --> H
    G --> H
    H --> I["I 输出投影与HC写回<br/>InplaceCopy_TensorMove / Neg / InplacePartialRotaryMul<br/>DynamicMxQuant / TransposeQuantBatchMatMul<br/>QuantMatmulV5 / HcPost"]
    A -. "保留residual / post / comb" .-> I
```

**读图顺序**　A 汇合四路残差。B、C、D 准备主 Q 和两套 KV，E、F、G 选出要读取的压缩位置。H 汇合两条路径，I 将结果写回四路残差。

**版本说明**　图中算子沿用 40-token 采样记录，包括 A 的清零和 I 的复制。图下调度说明按 `82b134abd` 的 C4 多流实现整理。第 4 节保留优化前的实测时间线，第 5 节记录改动及验证状态。

### A．输入与 HC 前处理

```mermaid
flowchart LR
    AX["输入张量，非算子<br/>X [40,4,4096]"] --> AP["HcPre<br/>HC输入汇合"]
    AP --> AN["RmsNorm<br/>输入归一化，V<br/>x [40,4096]"]
```

- **输入**　四路残差 `X [40,4,4096]`。
- **输出**　归一化后的 `hidden_states [40,4096]` 供 B、C、D、E、G 使用。原始残差、`post` 和 `comb` 留给 I。
- **关键计算**　HcPre 为每个 token 生成连接系数，将四路残差汇合后做 RMSNorm。
- **调度与依赖**　四路残差共用一次 attention 计算。原始残差以引用保留到 HcPost。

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

**代码入口**　[Decoder 前处理](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py:817)、[HcPre 数学参考](C:/code/vllm-ascend-vq2a8/tests/e2e/nightly/single_node/ops/singlecard_ops/test_hc_pre.py:82)。

### B．计算主 Q

```mermaid
flowchart LR
    BQ["DynamicMxQuant<br/>hidden量化，V"] --> BA["QuantMatmulV5<br/>wq_a投影，C<br/>4096→1024"]
    BA --> BN["RmsNorm<br/>q_norm，V"]
    BN --> BQL["DynamicMxQuant<br/>latent量化，V"]
    BQL --> BB["QuantMatmulV5<br/>wq_b投影，C<br/>1024→32×512"]
    BB --> BNR["RmsNorm<br/>head Norm，V"]
    BNR --> BR["InplacePartialRotaryMul<br/>主Q部分RoPE，V"]
```

- **输入**　A 的 `hidden_states [40,4096]`。
- **输出**　主 Q `[40,32,512]` 送入 H，低秩 `qr [40,1024]` 同时供 F 使用。
- **关键计算**　`wq_a` 降维，`q_norm` 归一化，`wq_b` 展开成 32 个本地头。每头做 RMSNorm，末 64 维做 RoPE。
- **调度与依赖**　量化方案兼容时，C 可复用 132168 的量化输入和 scale，F 可复用 132175 的量化 latent 和 scale。主 Q 的 Norm、RoPE 可与辅流压缩重叠。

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

**代码入口**　[主 Q 投影与量化复用](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2692)、[FP8 权重定义](C:/code/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:86)、[量化矩阵乘及输出 dtype](C:/code/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:154)。

### C．计算近期 SWA KV

```mermaid
flowchart LR
    CX["输入/复用数据，非算子<br/>复用B的量化hidden<br/>否则先做DynamicMxQuant"] --> CK["QuantMatmulV5<br/>wkv投影，C<br/>4096→512"]
    CK --> CN["RmsNorm<br/>kv_norm，V"]
    CN --> CR["InplacePartialRotaryMul<br/>KV部分RoPE，V"]
    CR --> CC["KvCompressEpilog<br/>量化/打包/写SWA cache，V"]
```

- **输入**　与 B 相同的 `hidden_states [40,4096]`。量化方法类型和通信状态一致时，复用 B 投影前的量化数据和 scale。
- **输出**　每个 token 一份共享 KV，逻辑形状 `[40,1,512]`，写入 SWA cache 供 H 读取。
- **关键计算**　独立的 `wkv` 投影后做 RMSNorm 和部分 RoPE，再融合量化、打包与缓存写入。
- **调度与依赖**　辅流的 `wkv` 可与 B 的 `q_norm` 和量化重叠。接下来的 KV 归一化、RoPE 和写缓存可与 B 的 `wq_b` 重叠。

#### 两次 KvCompressEpilog 的区别

SWA 缓存保留近期逐 token KV。D 从 A 的 hidden 独立生成压缩 KV，无需读取 SWA 缓存。

132181 处理近期 SWA KV，132216 处理主压缩 KV；二者都按 slot_mapping 写预分配 HBM 槽位。当前 fp8_bf16 方案按 64 维一组量化非 RoPE 部分、scale 存 BF16，最后 64 维 RoPE 保留 BF16。

**代码入口**　[Q/KV 多流复用与计算](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2692)、[缓存格式与写入](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_attn_kv_plan.py:224)。

### D．计算主 attention 的 C4 压缩 KV

```mermaid
flowchart LR
    DM["CompressorMetadata<br/>压缩位置与缓存元数据，V"] --> DC["Compressor<br/>投影/聚合/Norm/RoPE，C+V<br/>hidden + state → 512维压缩KV"]
    DC --> DW["KvCompressEpilog<br/>量化/打包/写主压缩cache，V"]
```

- **输入**　A 的 `hidden_states`、主 Compressor 的 `state_cache` 和压缩元数据。
- **输出**　每个有效压缩位置生成 512 维 KV，写入主压缩缓存，供 H 按 G 的索引读取。
- **关键计算**　`wkv` 和 `wgate` 各投影到 1024 维，按最大窗口 8、步长 4 聚合，再做 RMSNorm 和 RoPE。
- **调度与依赖**　多流路径在辅流先执行 D 的 Compressor，再按需执行 E 的 Compressor。主压缩 KV 的写入可延后到 F 的 Q 量化之后，须在 H 读取前完成。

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
调用链：[compressor.py:188](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/compressor.py:188) → [dsa_v1.py:142](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:141) → [C++ 绑定](C:/code/vllm-ascend-vq2a8/csrc/torch_binding.cpp:1209) → [AIV_ONLY kernel](C:/code/vllm-ascend-vq2a8/csrc/attention/compressor_metadata/op_kernel/compressor_metadata.cpp:7)。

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

**代码入口**　[压缩投影与状态更新](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/compressor.py:215)、[两套 Compressor 的提交顺序](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2934)、[主压缩 KV 写入](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2839)。

### E．计算 indexer 的压缩 K

```mermaid
flowchart LR
    EM["CompressorMetadata<br/>indexer压缩元数据，V"] --> EC["Compressor<br/>indexer压缩，C+V<br/>hidden + 独立state → 128维K"]
    EC --> EH["Matmul<br/>K Hadamard变换，C"]
    EH --> ES["Muls<br/>乘1/√128，V"]
    ES --> EW["IndexerCompressEpilogV2<br/>K量化及K/scale写cache，V"]
```

- **输入**　A 的 `hidden_states`、Indexer 自己的 `state_cache` 和压缩元数据。
- **输出**　每个有效压缩位置生成 128 维检索 K，量化后连同 scale 写入检索缓存，供 G 打分。
- **关键计算**　`wkv` 和 `wgate` 各投影到 256 维。压缩后对 K 做归一化 Hadamard 变换，再融合量化与写缓存。
- **调度与依赖**　C4 多流下，E 的 Compressor 紧接 D 在同一辅流执行。主流在 K Hadamard 前等待两者完成。复用 TopK 索引时跳过 E。

#### Hadamard 如何变换检索 K

132194 的 Hadamard 是固定 ±1 矩阵，代码用 `F.linear(x,H)` 做矩阵乘，132195 再乘 1/√128；indexer Q 的 132206/132209 做相同变换。
它是换基、混合维度，不是输入相关的 RMSNorm；归一化后保持向量长度和 Q/K 点积（忽略数值误差），可改善量化分布。示意：`[10,0]→[7.07,7.07]`。

**代码入口**　[等待压缩结果](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:539)、[Hadamard](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:61)、[检索 K/scale 的融合写入](C:/code/vllm-ascend-vq2a8/vllm_ascend/device/device_op.py:1607)。

### F．计算 indexer Q

```mermaid
flowchart LR
    FL["输入/复用数据，非算子<br/>来自B的1024维latent<br/>兼容时复用量化数据/scale"] --> FQ["QuantMatmulV5<br/>indexer.wq_b投影，C<br/>1024→64×128"]
    FQ --> FR["InplacePartialRotaryMul<br/>indexer Q部分RoPE，V"]
    FR --> FH["Matmul<br/>Q Hadamard变换，C"]
    FH --> FS["Muls<br/>乘1/√128，V"]
    FS --> FF["DynamicQuantV2<br/>Q量化为FP8 + scale，V"]
```

- **输入**　B 的低秩 `qr [40,1024]`，兼容时复用其量化数据和 scale。
- **输出**　64 个检索头的 Q `[40,64,128]`，量化为 FP8 后连同 scale 交给 G。
- **关键计算**　`indexer.wq_b` 投影后，对末 64 维做 RoPE。将各头展平为 `[2560,128]` 做 Hadamard 变换，再恢复形状并量化。
- **调度与依赖**　主流可在 E 的 Compressor 执行期间准备 `qr` 的量化输入。随后 F 的 Q 投影（132199）可与 E 的 K 缓存写入（132198）重叠。

#### 为什么 indexer Q 要做 Hadamard，而主 Q 不需要？

本例中，Indexer 用 128 维 FP8 Q/K 降低扫描候选位置的计算量和访存开销。主 Attention 再用每头 512 维的 BF16 Q，结合近期 SWA KV 和 TopK 选中的压缩 KV 计算输出。主 `wq_b` 使用量化矩阵乘，但投影得到的主 Q 仍以 BF16 参与打分，无需为 Q 的 FP8 量化做这一步变换。

**Hadamard 的作用是减小检索量化误差。** F 的 Q（132206、132209）和 E 的 K（132194、132195） 在量化前做相同的归一化正交变换，理论上保持点积，同时能把少数维度上的大值分散开，减小它们对量化 scale 的影响。这样有助于保留原有的 TopK 排序，但量化后仍可能选中不同的位置，最终 Attention 输出也可能随之变化。

**代码入口**　[检索 Q 投影、RoPE、Hadamard](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:563)。

### G．计算 head 权重并做 TopK 检索

```mermaid
flowchart LR
    GW["Matmul<br/>weights_proj，C<br/>4096→64"] --> GS["Muls<br/>乘1/√128/√64，V"]
    GS --> GC["InplaceCopy_Cast<br/>head权重转FP32，V"]
    GC --> GT["VllmAscendQuantLightningIndexerV2<br/>检索与TopK位置索引<br/>数量由配置/属性决定"]
    GK["缓存输入，非算子<br/>E的128维K cache + scale"] --> GT
    GQ["张量输入，非算子<br/>F的量化Q + scale"] --> GT
```

- **输入**　A 的 `hidden_states`、E 的检索 K 缓存、F 的检索 Q 及两者的量化 scale。
- **输出**　每个查询选出的 TopK 压缩位置索引，供 H 定位 D 的压缩 KV。
- **关键计算**　`weights_proj` 为每个 token 生成 64 个头权重，缩放并转为 FP32 后用于汇总各头分数，选出 TopK。
- **调度与依赖**　辅流投影头权重时，主流可执行 F 的 Q 量化（132215）和 D 的 KV 写入（132216）。写入地址由 `slot_mapping` 决定，无需等待 TopK。

#### 扫描哪些历史位置

令 L 为该请求历史 token 数，Lc≈L/4：

| 分支 | 压缩缓存逻辑形状 | 用途 |
| --- | --- | --- |
| indexer Compressor | `[Lc,128]` | 生成检索 K，配合 indexer Q 打分，输出 TopK 位置索引。 |
| 主 attention Compressor | `[Lc,512]` | 生成实际参与主 attention 的历史 KV，按 TopK 索引读取。 |

正常执行 indexer 时，会扫描该请求全部有效、可见的 128 维压缩 K 候选；不是扫描原始逐 token K，也不是全量读取 512 维主压缩 KV。
例如 L=8192，则约扫描 `[2048,128]`，选出位置后，主 attention 读取 `[TopK,512]`，再结合近期 SWA KV。取整、未满 4 token 的尾部和有效位置由 metadata 处理；物理 cache 另有分页及 padding。
这里 C4/CSA 用 indexer 做动态稀疏选择；本实现 C128 不使用这套 indexer TopK。稀疏注意力是大类，SWA 只看近期窗口也属于稀疏方式。

**代码入口**　[head 权重与 CV 重叠调度](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:622)、[TopK 调用](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:247)。

### H．核心稀疏 attention

```mermaid
flowchart LR
    HI["张量/缓存输入，非算子<br/>B主Q + C近期KV<br/>D主压缩KV + G的TopK索引"] --> HA["MixedQuantSparseFlashMla<br/>打分/归一化/Value汇聚"]
    HL["长度张量输入，非算子<br/>L"] --> HD["FloorDivides<br/>L//4，V"]
    HL --> HM["RemainderTensorScalar<br/>L%4，V"]
    HD --> HA
    HM --> HA
    HA --> HO["输出张量，非算子<br/>attention结果 [40,32,512]"]
```

- **输入**　B 的主 Q、C 的近期 SWA KV、D 的压缩 KV、G 的 TopK 索引及序列长度。
- **输出**　主 attention 结果 `[40,32,512]`，送入 I 做逆 RoPE 和输出投影。
- **关键计算**　`MixedQuantSparseFlashMla` 读取近期窗口和选中的压缩历史，融合打分、归一化与 Value 汇聚。E 的 128 维 K 只用于检索。
- **调度与依赖**　主 Q、两套 KV 缓存、TopK 索引和 attention 元数据均就绪后才能计算。

#### 这里的稀疏 attention 与 MLA

| 机制 | 压缩对象 | 主要目的 |
| --- | --- | --- |
| Q 低秩投影 | 每个 token 的 Q 特征生成过程 | 减少参数、理论计算及训练激活显存；不直接减少 KV cache。 |
| V2/V3 MLA 核心 | 每个 token 的 K/V 特征压成共享低维 latent | 减少推理 KV cache。 |
| V4 C4/CSA | 历史序列位置及表示，配合 TopK 选择 | 减少参与 attention 的历史 KV 数量。 |

Q 低秩投影与 MLA 的 KV 压缩可独立选择，DeepSeek 将它们组合使用；仅凭两段 Q 投影不能把整个 C4 attention 称为 MLA。
`_split_seqused` 按当前代码返回 `L//4` 和 `L%4`；前者是完整压缩单元数，后者是压缩边界余数。

**代码入口**　[长度拆分](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/mixed_quant_sparse_flash_mla.py:80)、[核心 attention 适配与调用](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/mixed_quant_sparse_flash_mla.py:235)、[主 attention 调用](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:3042)。

### I．输出投影与 HC 写回

```mermaid
flowchart LR
    IC["InplaceCopy_TensorMove<br/>复制attention输出，V"] --> IR["Neg → InplacePartialRotaryMul<br/>sine取负/末64维逆RoPE，V"]
    IR --> IA["DynamicMxQuant → TransposeQuantBatchMatMul<br/>MX量化/分组wo_a投影<br/>4组低秩投影"]
    IA --> IB["DynamicMxQuant → QuantMatmulV5<br/>再次量化/wo_b投影<br/>回到 [40,4096]"]
    IB --> IH["HcPost<br/>用post/comb更新4路残差<br/>输出 [40,4,4096]"]
```

- **输入**　H 的 `[40,32,512]` 结果，以及 A 保留的四路残差、`post` 和 `comb`。
- **输出**　`wo_b` 输出 `[40,4096]`，经 HcPost 写回四路残差得到 `[40,4,4096]`，送入 FFN 前处理。
- **关键计算**　末 64 维做逆 RoPE，再经分组低秩投影 `wo_a` 和输出投影 `wo_b`。投影的 4 个分组与 HC 的 4 路残差彼此独立。
- **调度与依赖**　无 padding 且结果连续时直接复用 H 的输出。否则复制有效行，只清零尾部。需要 TP 归约时，HcPost 使用归约后的结果。

#### 输出分组的 shape

`[40,32,512]→[40,4,4096]` 的 4 是 o_groups；每组输入 4096=32×512/4，wo_a 每组输出宽度按后续形状推得为 1024。
随后 `[40,4,1024]→[40,4096]→wo_b→[40,4096]`；输入/输出同为 4096 不表示没计算，权重会重新混合特征。HcPost 未在提供的 Task 表中单独列号。

#### 图中 HcPost 如何写回四路

HcPre 前先保存 `residual = hidden_states`，直接引用输入 X。同一份模块输出 `A=Attention(Norm(h))`（含输出投影）按不同系数写回。
按代码 comb 的“来源路 j、目标路 i”方向：`X'_i = post_i*A + Σ_j X_j*comb[j,i]`。
不同投影输出行和偏置可生成不同 post/comb；这是连接系数不同，不是四套 attention 权重。系数随输入变化，也可能相同。
若 comb 暂取单位矩阵，初始各路都是 x，而 post 为 0.2/0.5/0.8/1.1，则各路为 `x+0.2A、x+0.5A、x+0.8A、x+1.1A`（仅示意）。
HcPost 后仍为 `[40,4,4096]`，继续进入后续模块；MLP 外围重复类似处理。模型末尾另有 hc_head 最终聚合多路。

**代码入口**　[输出复用与逆 RoPE](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2511)、[分组 wo_a](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2273)、[展平与 wo_b](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2417)、[残差写回](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py:831)、[HcPost 索引方向](C:/code/vllm-ascend-vq2a8/tests/e2e/nightly/single_node/ops/singlecard_ops/test_hc_post.py:39)。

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
| G | 132220 | VllmAscendQuantLightningIndexerV2 | 19.765 | 使用量化 Q、检索 K cache、Q/K scale 和 head 权重打分，输出压缩位置索引；TopK 由配置/算子属性决定，不能从输入 shape 的 metadata `[1024]` 推断上限。更正依据见 4.1。 |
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

## 4．8192-token C4 attention：完整实测时间线与并行分析（2026-12-12）

### 4.1．数据来源与范围

本节使用新提供的 [attention 粘贴记录](C:/Users/t00958607/.codex/attachments/df8358bf-918f-448c-8888-8b63f3b2239a/已粘贴的文本.txt)，去除 4 行聊天署名后得到 **53 条有效设备记录**。代码调度复核版本为本地 `0e639b500`，没有采集时 commit/启动命令/完整调用栈，不能据此认定采集二进制与当前源码完全一致。

- 本段包含主 Q、SWA KV、两套 Compressor、Lightning Indexer、MixedQuantSparseFlashMla、输出投影、AllReduce 和 HcPost，确实属于 **attention**；不混入独立 [MoE/FFN 实测文档](dsv4并行分析与MoE实测.md) 的 246770 之后记录。
- device 4；主计算 **stream 61**，DSA 辅助 **stream 51**，AI_CPU 启动任务 **stream 27**。AllReduce 行的 Task/stream 为 N/A，保留原样，不强行归到某条计算流。
- 输入槽位数 T=8192；主 Q 为 `[8192,32,512]`，indexer Q 为 `[8192,64,128]`。8192 是本次 token 槽位数，不是 8192 并发请求。
- 本段 Compressor 的 `cu_seqlens=[2]`、`start_pos=[1]`、长度拆分输入 `[1]`，对应 **1 个序列槽位**。与第 1 节另一个“8192 token / 3 序列槽位”样本不同，不合并其元数据。仅凭 shape 不能确定有效长度值、是否含 padding、完整 prompt 还是某个 prefill chunk。
- 两套 Compressor 的预留输出分别是 `[2049,512]`、`[2049,128]`，与当前代码 `min(T,T//4+B)=min(8192,2048+1)=2049` 的分配口径一致；不代表 2049 行全部有效，更不是整个历史 cache 长度。
- 本次没有贴出 `CompressorMetadata` kernel。可能是复用/预计算或未包含在节选中，不能补造耗时或断定未执行。

**TopK 口径更正：输入 shape 中的 `1024` 不是 TopK 值。** 按本地算子输入顺序，它是第 13 个 tensor 输入 `metadata [1024]`，且代码定义 `QLI_METADATA_BUFFER_SIZE=1024`；`topk` 是单独的算子属性，不在这列 tensor shape 中。本次可见输出索引为 **`[8192,1,512]`**，主 attention 也接收该宽度；512 是本次记录的输出槽位宽度，不能证明每行都有 512 个有效索引。前文将 shape 的 1024 直接理解为 TopK 上限的说法应撤回。

依据：[metadata 容量常量](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:103)、[算子输入与 topk 属性定义](C:/code/vllm-ascend-vq2a8/csrc/attention/quant_lightning_indexer_v2/op_host/vllm_ascend_quant_lightning_indexer_v2_def.cpp:78)、[Python 的 topk=self.index_topk](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:247)。

### 4.2．实测总图与统计口径

以 Task 246687 HcPre 的开始 **1797117821116102.256 μs** 为零点。计算采用十进制定点，先求每条结束时间，再求跨流交集；Task ID 不作为时间排序依据。

| 范围／指标 | 实测 |
| --- | ---: |
| HcPre 开始 → HcPost 结束 | **12923.425 μs（12.923425 ms）** |
| HcPre 开始 → 最后 TensorMove 结束 | **13350.412 μs（13.350412 ms）** |
| 核心 MixedQuantSparseFlashMla | 3942.904 μs，占前一口径 **30.51%** |
| 输出投影后的 AllReduce 区间 | 1599.959 μs，占前一口径 **12.38%** |
| Lightning Indexer | 798.117 μs，占前一口径 **6.18%** |
| stream 51 所列 kernel 的 duration 和 | 1270.974 μs |
| stream 51 与 stream 61 所列 kernel 的区间交集和 | **1236.479 μs** |

这不是整模型 TPOT 或端到端请求延迟；duration 和不能直接当作整层延迟。1236.479 μs 只是同时存在于两条计算流上的区间长度，**不是“打开 DSA 一定节省了 1236.479 μs”**：并行会改变资源竞争，且没有同条件关闭 DSA 的对照。

![实际stream内按时间排列、按A～I子流程着色连线的C4 attention时间图](../asset/dsv4_attention_8192_flow_streams.png)

[可缩放流程连线 SVG（可悬停查看具体算子）](../asset/dsv4_attention_8192_flow_streams.svg) · [原始 shape、相对时间与交集 JSON](../asset/dsv4_attention_8192_timeline.json) · [原多局部放大时间线](../asset/dsv4_attention_8192_timeline.png)

图 1：保留实际 stream 61、51、27，并将 stream 未提供的通信记录单列；上方为完整窗口，下方放大 1200～4250 μs。每个方块的位置由实际开始时间确定，宽度严格对应 Duration；同色线将第 1 节 A～I 各子流程的算子串起来，跨 stream 仍保持同一颜色，不把子流程改画为新的 stream。246690 hidden量化由 B/C 共享，用蓝/青双色表示；scope/placeholder 与 AI_CPU 启动任务保留灰色。

同色线表示同一流程的归属及先后关联，不代表连线经过的时间都在执行计算，也不替代结构图中的完整数据依赖。窄条可能只显示 Task 或不足一个像素，悬停 SVG 可查看完整算子类型和起止时间，数值见 4.7。空白只表示本节所列记录中没有该 lane 的 kernel，不是整卡空闲或 CPU 阻塞的证明。

### 4.3．实际并行了哪些流程：按 A～I 对应

| 实测阶段 | stream 61 主流 | stream 51 辅流 | 实际并行／顺序结论 |
| --- | --- | --- | --- |
| A：输入与初始化 | HcPre → 输入 RMSNorm → 输出缓冲清零 | 无所列工作 | 这一段没有本样本可见的 DSA 双流覆盖。 |
| B/C：hidden 与低秩 Q | hidden MX量化 → wq_a | 随后才执行 wkv | 只列出一条 hidden MX量化；当前代码支持 B/C 复用。wq_a 与 wkv 没有实测交集。 |
| B/C：Q latent 准备 | 246696 q_norm → 246697 latent 量化 | 246694 wkv matmul | Vector 与 Cube 重叠 **28.988 μs**；量化结束后主流到 wq_b 之间仍有 34.570 μs 间隔。 |
| B/C：Q 展开与近期 KV 后处理 | 246704 wq_b matmul | 246701 KV Norm → 246702 RoPE → 246703 SWA cache 写入 | 三对交集共 **47.686 μs**。wkv 在 1510.588 结束，wq_b 到 1511.378 才开始，两个 matmul 本身没有并跑。 |
| B/D：Q 尾部与主压缩 | 246711 Q head Norm → 246712 Q RoPE | 246709 主 Compressor | 实际交集 **932.638 μs**。主 Compressor 几乎完全落在 Q 尾部区间内；这里是本次最大的双流重叠段。 |
| E：indexer 压缩 | 246716 latent 再量化 → 246717 indexer Compressor → K Hadamard/缩放 | 此阶段主 Compressor 已结束 | **两套 Compressor 没有重叠**：D 结束到 E 开始相隔 133.651 μs。结构上独立不等于本次同时执行。 |
| E/F：indexer Q 与 K 写入 | 246723 indexer Q matmul | 246722 IndexerCompressEpilogV2 | K 量化及 cache 写入的 **11.348 μs** 全部被 Q 投影区间覆盖。 |
| F：indexer Q 后处理 | Q RoPE → Hadamard → 缩放 | 无所列计算 | 本次不能把这些操作画成与 D/E Compressor 并行；它们此前已结束。 |
| F/G：Q 量化与 head 权重 | 246739 indexer Q 动态量化 | 246737 head 权重 matmul | 权重投影的 **215.819 μs** 全部落在 Q 动态量化内。 |
| D/G：主压缩 KV 写入与检索收尾 | 246740 主 KV 写缓存 → 权重缩放/转 FP32 → Lightning Indexer | head 权重投影已经结束 | **本次主 KV 写缓存未与 head 权重投影重叠**；后者结束后 32.632 μs，前者才开始。 |
| H/I：核心 attention 与输出 | 长度拆分 → 核心 attention → 输出 Copy/逆RoPE → wo_a → wo_b → Copy → AllReduce → Copy → HcPost | 无所列计算 | 这些阶段受依赖约束串行推进；AllReduce 行单独展示，不伪造 stream ID。 |

#### 图 2：按本次实测展开的数据依赖与并行阶段

该图标明实际成立的并行；不按框宽表示耗时。只对跨流交集作“并行”标注，不把所有独立分支画成从头同时跑。虚线只说明本次观测到的先后关系，不表示两个逻辑独立分支之间存在必需的数据依赖。

```mermaid
flowchart TB
    A["61：HcPre → RmsNorm → ZerosLike<br/>DynamicMxQuant → QuantBatchMatmulV3<br/>输入处理及wq_a投影"] --> S1["阶段分叉，非算子<br/>Q latent准备 / KV投影"]
    S1 --> QN["61：RmsNorm → DynamicMxQuant<br/>q_norm及latent量化"]
    S1 --> KV["51：QuantBatchMatmulV3<br/>wkv投影"]
    QN --> J1["跨流依赖等待，非数值算子<br/>wkv完成后开放主wq_b"]
    KV --> J1
    J1 --> QB["61：QuantBatchMatmulV3<br/>wq_b投影"]
    J1 --> KP["51：RmsNorm → InplacePartialRotaryMul<br/>→ KvCompressEpilog<br/>KV归一化/RoPE/写SWA cache"]
    QB --> J2["跨流依赖汇合，非数值算子<br/>Q投影 / SWA写入就绪"]
    KP --> J2
    J2 --> QR["61：RmsNorm → InplacePartialRotaryMul<br/>Q head Norm及RoPE"]
    J2 --> MC["51：Compressor<br/>主512维KV压缩"]
    QR --> IQ["61：DynamicMxQuant → Compressor<br/>→ MatMulV3 → Muls<br/>latent再量化/indexer压缩/K Hadamard及缩放"]
    MC -. "本次此前已完成，不与indexer Compressor重叠" .-> IQ
    IQ --> IM["61：QuantBatchMatmulV3<br/>indexer Q投影"]
    IQ --> KS["51：IndexerCompressEpilogV2<br/>indexer K量化及K/scale cache写入"]
    IM --> J3["依赖汇合，非数值算子<br/>Q投影 / K-cache写入就绪"]
    KS --> J3
    J3 --> QH["61：InplacePartialRotaryMul → MatMulV3 → Muls<br/>indexer Q RoPE/Hadamard/缩放"]
    QH --> QQ["61：DynamicQuantV2<br/>indexer Q动态量化"]
    QH --> HW["51：MatMulV3<br/>head权重投影"]
    QQ --> ST["61：KvCompressEpilog<br/>主压缩KV写cache"]
    HW -. "本次在主KV写入开始前32.632μs已结束" .-> ST
    ST --> TOP["61：Muls → Cast<br/>→ VllmAscendQuantLightningIndexerV2<br/>head权重缩放/转FP32/TopK"]
    TOP --> ATT["61：FloorDiv → FloorMod<br/>→ MixedQuantSparseFlashMla<br/>长度拆分/核心attention"]
    ATT --> OP["61：TensorMove → Neg → InplacePartialRotaryMul<br/>→ DynamicMxQuant → TransposeQuantBatchMatMul<br/>→ DynamicMxQuant → QuantBatchMatmulV3<br/>输出复制/逆RoPE/wo_a/wo_b"]
    OP --> COMM["TensorMove → hcom_allReduce_AicpuKernel → TensorMove<br/>归约前复制/AllReduce/归约后复制<br/>通信记录的stream为N/A"]
    COMM --> POST["61：HcPost<br/>写回HC残差"]
```

**采样版本**　图中时序对应 8192-token 样本，调度按 `0e639b500` 复核。图中 D 在辅流、E 在主流。5.4 实施后，两套 Compressor 在同一辅流依次执行，实际重叠时间需重新采集。

**代码入口**　[Q/KV 三阶段](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2666)、[等待 wkv 完成](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2749)、[提前启动主 Compressor](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2785)、[Indexer Q 与 K-cache 并流](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:548)、[head 权重/Q 量化/主 KV 写入调度](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:622)。原记录未提供 event ID。

### 4.4．9 组实际重叠区间

公式：`overlap=max(0,min(end主,end辅)-max(start主,start辅))`。以下单位均为 μs；开始/结束为相对本次 HcPre 的时间。

| 辅流 Task / stream51 | 主流 Task / stream61 | 交集区间 | 重叠时长 |
| --- | --- | --- | ---: |
| 246694 | 246696 | 1447.798～1465.909 | 18.111 |
| 246694 | 246697 | 1465.931～1476.808 | 10.877 |
| 246701 | 246704 | 1511.378～1521.543 | 10.165 |
| 246702 | 246704 | 1521.565～1534.406 | 12.841 |
| 246703 | 246704 | 1534.428～1559.108 | 24.680 |
| 246709 | 246711 | 1904.023～2358.609 | 454.586 |
| 246709 | 246712 | 2358.631～2836.683 | 478.052 |
| 246722 | 246723 | 3142.410～3153.758 | 11.348 |
| 246737 | 246739 | 3944.930～4160.749 | 215.819 |

本样本各计算 lane 内的所列 kernel 不相互交叠，因此上述 9 对的交集和没有重复计同一 lane 的时间。stream27 是 AI_CPU 启动任务，不纳入这项两条计算流的重叠和：

- 249605：2429.338～2489.776，与主 Q RoPE、主 Compressor 都有时间交集，但附件没有与其关联的完整通信记录，不能当成“提前完成了后面的输出 AllReduce”。
- 249658：10747.926～10826.399，与归约前 Copy 相交 19.711 μs，与 AllReduce 相交 58.107 μs；不能把其完整 duration 再串行加到 AllReduce 后。

### 4.5．与代码中的“可以并行”相比，本次实际发生了什么

**主 Compressor 的覆盖窗口是 Q 的 Norm/RoPE，不是 indexer Compressor。** D 在 1904.023 开始、2836.683 结束；Q head Norm 为 1903.436～2358.609，Q RoPE 为 2358.631～2944.367。D 与二者分别交叠 454.586 和 478.052 μs。E 的 indexer Compressor 在 2970.334 才开始，因此“D/E 独立，可以并行”的结构描述不能写成本样本的实测结论。

**head 权重投影只被 indexer Q 量化覆盖。** 当前代码允许权重投影与“Q 量化 → 主 KV 写入”这条主流序列相交，但权重投影只用 215.819 μs，Q 量化用 249.047 μs，已经足以覆盖它。不能为了画满两条 stream 而延长权重投影至主 KV 写入阶段。

**两次 [8192,1024] 量化确实都出现在记录中。** 246697 服务主 wq_b，246716 在 indexer 准备阶段再次量化相同形状的 latent。相同 shape 本身不能证明同一地址；当前实现的 prefill 路径保留 BF16 qr 并返回 qr_pertoken_scale=None，indexer 因而可再次量化，这与该样本形态吻合。它不支持“本次已经复用了 Q latent 的量化数据”这一结论。可探索兼容条件下复用，但要核对精度、layout、padding 和生命周期，不能把 23.881 μs 直接计为端到端可节省值。

依据：[prefill 返回 BF16 qr 与空 scale](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2732)、[indexer 决定复用或重新量化](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:530)。

**输出投影后的通信仍在串行链上。** 本次观测顺序是 wo_b → 246758 Copy → AllReduce → 246767 Copy → HcPost，与行并行输出投影及结果写回的结构吻合。两个 Copy 的具体张量别名/调用归属需关联信息确认；不能将它们一概解释成当前 `_forward_o_proj` 内某一行赋值，也不能只凭本 rank 区间将 AllReduce 的 1599.959 μs 全部认作纯传输耗时。

### 4.6．“开启 DSA 稍慢”在本样本中能定位到什么程度

- 最大重叠段是主 Compressor（MIX_AIC）与主 Q Norm/RoPE（Vector）的组合；它们会使用部分共同资源。重叠能隐藏排队时间，也可能延长各 kernel；缺少关闭 DSA 的同形状记录，不能证明这个 932.638 μs 交集带来了等量净收益。
- Q head Norm 与 Q RoPE 的 duration 合计 **1040.909 μs**，主 Compressor 为 **932.660 μs**。这三项应作为开关对照重点；不能将 8192-token 耗时直接与前文 40-token decode 单项做倍率归因。
- 核心 attention 的 **3942.904 μs** 和输出 AllReduce 的 **1599.959 μs** 均没有所列 stream51 kernel 覆盖；仅优化辅助流交错，不能自动消掉这些区间。
- 246751 attention 输出 Copy 为 **433.424 μs**，形状 `[8192,32,512]` 的 BF16 张量逻辑大小为 **256 MiB**；一次独立 Copy 还产生读取和写入。它位于 attention 后的串行链上，属于第 5.1 节“消除 attention 输出中间复制”在大 token 样本中的新证据；仍需验证 out 接口、padding/别名和图回放，不能宣称已经获得收益。
- 246689 的 Zero 为 **165.528 μs**，同样对应 256 MiB 输出缓冲；是否能够省略依赖算子是否完整写覆盖有效/填充区域。本节只记录可验证方向，不修改模型实现。
- 目前没有同配置“DSA off”样本，所以本页只能确认并行发生在哪里，不能给出变慢的确定根因或归因比例。后续以相同上下文、token 数、并行配置和图模式对照上述阶段的区间，区分 kernel 膨胀、同步间隔与跨 rank 通信等待。

### 4.7．完整时间表

按开始时间排序，单位 μs。A～I 对应第 1 节子流程；启动/框架/通信不是新增的模型分支。保留原始算子名的简化名称与功能标注，完整输入输出 shape/dtype 见 JSON。

| Task | Stream | 子流程 | 算子／环节 | 相对开始 | Duration | 相对结束 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 246687 | 61 | A | HcPre | 0.000 | 973.386 | 973.386 |
| 246688 | 61 | A | 输入 RmsNorm | 973.408 | 67.949 | 1041.357 |
| 246689 | 61 | A | ZerosLike | 1041.379 | 165.528 | 1206.907 |
| 246690 | 61 | B/C | hidden DynamicMxQuant | 1206.929 | 142.378 | 1349.307 |
| 246691 | 61 | B | wq_a QuantBatchMatmulV3 | 1349.329 | 97.767 | 1447.096 |
| 246696 | 61 | B | q_norm RmsNorm | 1447.167 | 18.742 | 1465.909 |
| 246694 | 51 | C | wkv QuantBatchMatmulV3 | 1447.798 | 62.790 | 1510.588 |
| 246697 | 61 | B | Q latent DynamicMxQuant | 1465.931 | 10.877 | 1476.808 |
| 246701 | 51 | C | KV RmsNorm | 1510.707 | 10.836 | 1521.543 |
| 246704 | 61 | B | wq_b QuantBatchMatmulV3 | 1511.378 | 391.939 | 1903.317 |
| 246702 | 51 | C | KV 部分 RoPE | 1521.565 | 12.841 | 1534.406 |
| 246703 | 51 | C | SWA KvCompressEpilog | 1534.428 | 24.680 | 1559.108 |
| 246711 | 61 | B | Q head RmsNorm | 1903.436 | 455.173 | 2358.609 |
| 246709 | 51 | D | 主 Compressor | 1904.023 | 932.660 | 2836.683 |
| 246712 | 61 | B | Q 部分 RoPE | 2358.631 | 585.736 | 2944.367 |
| 249605 | 27 | 启动 | HcclLaunchAicpuKernel | 2429.338 | 60.438 | 2489.776 |
| 246713 | 61 | 框架 | sk_scope_begin | 2944.389 | 0.832 | 2945.221 |
| 246714 | 61 | 框架 | sk_placeholder | 2945.243 | 0.578 | 2945.821 |
| 246715 | 61 | 框架 | sk_placeholder | 2945.843 | 0.566 | 2946.409 |
| 246716 | 61 | F | Indexer latent DynamicMxQuant | 2946.431 | 23.881 | 2970.312 |
| 246717 | 61 | E | Indexer Compressor | 2970.334 | 163.759 | 3134.093 |
| 246718 | 61 | E | K Hadamard MatMulV3 | 3134.115 | 3.865 | 3137.980 |
| 246719 | 61 | E | K Hadamard Muls | 3138.002 | 3.540 | 3141.542 |
| 246723 | 61 | F | Indexer Q QuantBatchMatmulV3 | 3141.613 | 190.982 | 3332.595 |
| 246722 | 51 | E | IndexerCompressEpilogV2 | 3142.410 | 11.348 | 3153.758 |
| 246726 | 61 | F | Indexer Q 部分 RoPE | 3332.665 | 194.094 | 3526.759 |
| 246730 | 61 | F | Q Hadamard MatMulV3 | 3526.878 | 162.041 | 3688.919 |
| 246733 | 61 | F | Q Hadamard Muls | 3688.989 | 255.204 | 3944.193 |
| 246739 | 61 | F | Indexer Q DynamicQuantV2 | 3944.312 | 249.047 | 4193.359 |
| 246737 | 51 | G | head 权重 MatMulV3 | 3944.930 | 215.819 | 4160.749 |
| 246740 | 61 | D | 压缩 KV KvCompressEpilog | 4193.381 | 10.672 | 4204.053 |
| 246742 | 61 | G | head 权重 Muls | 4204.123 | 4.198 | 4208.321 |
| 246743 | 61 | G | head 权重 Cast | 4208.343 | 3.674 | 4212.017 |
| 246744 | 61 | G | QuantLightningIndexerV2 | 4212.039 | 798.117 | 5010.156 |
| 246745 | 61 | 框架 | sk_placeholder | 5010.178 | 0.793 | 5010.971 |
| 246746 | 61 | 框架 | sk_placeholder | 5010.993 | 0.418 | 5011.411 |
| 246747 | 61 | 框架 | sk_scope_end | 5011.433 | 0.630 | 5012.063 |
| 246748 | 61 | H | FloorDiv | 5012.085 | 2.537 | 5014.622 |
| 246749 | 61 | H | FloorMod | 5014.644 | 3.003 | 5017.647 |
| 246750 | 61 | H | MixedQuantSparseFlashMla | 5017.669 | 3942.904 | 8960.573 |
| 246751 | 61 | I | attention 输出 TensorMove | 8960.595 | 433.424 | 9394.019 |
| 246752 | 61 | I | Neg | 9394.041 | 5.629 | 9399.670 |
| 246753 | 61 | I | 输出逆 RoPE | 9399.692 | 106.781 | 9506.473 |
| 246754 | 61 | I | wo_a 输入 DynamicMxQuant | 9506.495 | 328.779 | 9835.274 |
| 246755 | 61 | I | wo_a TransposeQuantBatchMatMul | 9835.296 | 415.261 | 10250.557 |
| 246756 | 61 | I | wo_b 输入 DynamicMxQuant | 10250.579 | 64.890 | 10315.469 |
| 246757 | 61 | I | wo_b QuantBatchMatmulV3 | 10315.491 | 372.819 | 10688.310 |
| 246758 | 61 | I | 归约前 TensorMove | 10688.332 | 79.305 | 10767.637 |
| 249658 | 27 | 启动 | HcclLaunchAicpuKernel | 10747.926 | 78.473 | 10826.399 |
| N/A | N/A | 通信 | hcom_allReduce_AicpuKernel | 10768.292 | 1599.959 | 12368.251 |
| 246767 | 61 | I | 归约后 TensorMove | 12369.148 | 67.979 | 12437.127 |
| 246768 | 61 | I | HcPost | 12437.149 | 486.276 | 12923.425 |
| 246769 | 61 | 后续 | Post 后 TensorMove | 12923.447 | 426.965 | 13350.412 |

## 5．遗留事项

以 `feat/test_vq2a8` 的 `82b134abd` 为准。**DONE** 表示代码已实现，精度、ACL Graph 回放和性能收益仍待同配置 NPU 对照验证。

- [x] 5.1 **DONE** 无 padding 且结果连续时消除 attention 输出中间复制。
- [ ] 5.2 让 indexer K 缩放与 indexer Q 投影并行。
- [x] 5.3 **DONE（替代方案）** 取消整块预清零，只清零 padding。
- [x] 5.4 **DONE** 在主 Compressor 后提前预取 indexer Compressor，覆盖主 Q 尾部。
- [ ] 5.5 将 head 权重缩放/转换及主 KV epilog 移到辅流，覆盖 indexer Q 量化。

### 5.1．消除 attention 输出中间复制

**DONE**（[336707845](https://github.com/tanao0308/vllm-ascend-vq2a8/commit/3367078455236e6158d25c828c8da9679ee669ff)）。无 padding 且输出连续时，逆 RoPE 和输出投影直接复用 `_forward_attention()` 返回值。有 padding 或输出不连续时，仍复制有效数据并按 5.3 处理尾部。见 [复用与回退分支](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2511)。

优化前，132224 `InplaceCopy_TensorMove` 耗时 3.068 μs，8192-token 样本中 246751 耗时 433.424 μs。两者均为原始复制耗时，整层收益需另测。

### 5.2．让 indexer K 的缩放与 indexer Q 投影并行

状态：**待实现、待验证**。对应本次附件的 **246719 `aclnnMuls_Muls_Muls`**，输入 `[2049,128]`，原始起止时间 `1797117821119240258～1797117821119243798 ns`，耗时 **3.540 μs**。它对 indexer 压缩 K 的 Hadamard 结果乘 `1/√128`，不是后面的 indexer Q 缩放 246733。

其后的 **246723 QuantBatchMatmulV3** 从低秩 Q `[8192,1024]` 投影为 `[8192,8192]`（64×128），耗时 **190.982 μs**。K 缩放读取 K Hadamard 的结果，Q 投影读取已经准备好的低秩 Q/scale，二者没有直接数据依赖；当前代码在主流执行 K 缩放后，才提交 K-cache 写入与 Q 投影。

```text
当前：
主流：246718 K Hadamard → 246719 K缩放 → 246723 indexer Q Matmul
辅流：                                  246722 K量化/写cache

拟调整：
主流：246718 K Hadamard ─┬→ 246723 indexer Q Matmul
辅流：                  └→ 246719 K缩放 → 246722 K量化/写cache
```

可探索在 K Hadamard 完成后建立事件，将 K 缩放和后续 K/scale cache 写入排到辅助流，主流同时执行 indexer Q 投影。K 缩放仍依赖 246718，不能越过其输出就绪点；消费 Q/K 的后续计算仍需保留正确的 cache 完成依赖。辅助流已有的主 Compressor 等前序任务也不能被绕过。

本次实测 K 缩放结束后 **0.071 μs**，Q Matmul 才开始；K-cache 写入的 11.348 μs 已与 Q Matmul 重叠。若新调度让缩放及缓存写入都被 Q Matmul 覆盖，理想主路径提前量约为 **3.540 μs**，不是节省整个 Q Matmul 的 190.982 μs。额外事件、跨流提交、资源竞争可能抵消收益；需核对张量生命周期、allocator/stream 归属、数值结果及 ACL Graph 捕获/回放，并用同负载开关对照验证。未修改模型实现，也未宣称获得性能收益。

代码：[K Hadamard 与缩放](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:538)、[K-cache 写入与 Q 投影的现有调度](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:548)。

### 5.3．输出缓冲清零移到辅流，与主 wq_b 重叠

**DONE（替代方案）**（`336707845`）。5.1 直接复用时无需清零。回退时用 `new_empty` 分配缓冲，复制有效 token 后只清零尾部。空 rank 和 profiling 需要的全零输入仍保留。原定的辅流清零未实施。

优化前，246689 `ZerosLike` 在主流前部串行执行，耗时 **165.528 μs**，清零 `[8192,32,512]` 的 BF16 输出缓冲，逻辑大小 256 MiB。该缓冲随后才在核心 attention 返回后接收输出，不是主 Q/KV 投影的输入。

原方案（未采用）：先分配缓冲区，将实际清零排到辅助 stream，接在 246703 SWA cache 写入后，与主 stream 的 246704 wq_b 矩阵乘重叠。当前样本 SWA 写入于 **1559.108 μs** 结束，wq_b 于 **1903.317 μs** 结束，存在 **344.209 μs** 的窗口；按本次单项耗时，能够容纳 165.528 μs 的清零。

```text
主流：hidden量化 → wq_a → q_norm/量化 → wq_b ─────────→ Q尾部
辅流：                         wkv → KV后处理/写cache → Zero
```

需要保证清零先于该输出缓冲的首次读取/部分写入及后续使用，保持 padding、空 token 和 profiling 分支的初始化契约，并处理跨流内存生命周期和图捕获依赖。Zero 会产生大块 HBM 写流量，可能延长并行的 wq_b；344.209 μs 是现有时间窗，165.528 μs 是待隐藏的单项开销，都不是已测得的净收益。若后续证明有效区和 padding 均无需预清零，可另行比较直接消除 Zero 与异步清零。

代码：[仅清零 padding](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2517)、[主 wq_b 与 SWA 后处理并流](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2749)。

### 5.4．在主 Compressor 后提前预取 indexer Compressor

**DONE**（[82b134abd](https://github.com/tanao0308/vllm-ascend-vq2a8/commit/82b134abd762489318a52906bbe28ddc10375b42)）。C4 多流且需要计算 TopK 时，两个 Compressor 在同一辅流依次执行，共用完成事件。`skip_topk` 时跳过 indexer Compressor。

优化前，主 Compressor 246709 在辅助流于 **2836.683 μs** 完成；主 Q RoPE 246712 到 **2944.367 μs** 才完成，仍有 **107.684 μs** 的主 Q 尾部。indexer Compressor 246717 位于主流，在 latent 再量化后到 **2970.334 μs** 才启动，与主 Compressor 结束相隔 **133.651 μs**。

主流先准备 indexer Q，再在 K Hadamard 前等待完成事件。`IndexerOverlapPlan.prefetched_kv` 传递压缩 K、slot_mapping 和事件，避免重复执行 Compressor、重复更新 state_cache。

```text
主流：Q head Norm → Q RoPE → indexer latent 量化 → 等待 → K Hadamard
辅流：主 Compressor → indexer Compressor → 完成事件 ──┘
```

需分 batch 验证 prefill 和 decode。若主 Compressor 已占满主 Q 尾部和 indexer Q 量化窗口，两个 Compressor 串行执行可能增加等待时间。上述时间窗不能直接计作收益。

代码：[辅流提交](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2934)、[主流等待并复用结果](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:539)。

### 5.5．将检索收尾工作移到辅流，覆盖 indexer Q 量化

状态：**待实现、待验证**。246737 head 权重投影在辅流执行 **215.819 μs**，被主流 246739 Q 量化的 **249.047 μs** 覆盖；但以下三项仍在主流上串行执行：

| Task | 子流程 | 算子 | Duration（μs） |
| --- | --- | --- | ---: |
| 246740 | D | 主压缩 KV `KvCompressEpilog` | 10.672 |
| 246742 | G | head 权重 `Muls` | 4.198 |
| 246743 | G | head 权重 BF16→FP32 `Cast` | 3.674 |
| 合计 | | | **18.544** |

候选调度：在辅流的 head 权重 Matmul 后，继续完成权重 Muls/Cast 和主 KV epilog；主流只推进 Q 量化，随后在 TopK 使用权重前等待权重就绪，在核心 attention 使用主 KV cache 前保证写入完成。

```text
主流：indexer Q量化 ─────────────────────────→ 等权重就绪 → TopK
辅流：head权重Matmul → Muls → Cast → 主KV epilog
                                               ↓
                                    核心attention前保证cache就绪
```

按本次单项耗时，辅流整串为 **234.363 μs**，加上 Matmul 相对 Q 量化晚启动的 **0.618 μs**，仍小于 Q 量化的 249.047 μs；这是静态时间窗估算，新增 Vector 工作可能延长 Q 量化，不能据此认定能省下全部 18.544 μs。当前 Q 量化结束到 TopK 开始的实际跨度为 18.680 μs，包含上述 kernel 及间隙。

保持权重“BF16 缩放→FP32 转换”的顺序，避免提前转换改变舍入；避免后续接口重复缩放或重复转换。主 KV epilog 不依赖 indexer Q，但要等待主 Compressor 输出及 slot_mapping；保留写缓存通知、传输 connector 和后续 attention 的可见性约束。完成事件应只等待真正消费的数据，避免一律 join 整条辅助流而重新制造串行等待。

代码：[当前 head 权重与 Q 量化/主 KV 写入调度](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:623)、[权重在 TopK 接口中的使用](C:/code/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/indexer.py:247)、[主压缩 KV 写入回调](C:/code/vllm-ascend-vq2a8/vllm_ascend/attention/dsa_v1.py:2842)。

上述待办涉及同一组资源与调度窗口，收益不能相加；每次先验证单项，再比较组合配置。
