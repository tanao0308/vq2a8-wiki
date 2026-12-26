# vLLM 的 AFD 架构原理与微批流水优化

[返回 VQ2A8 知识库](../VQ2A8知识库.md) · [vLLM AFD 插件](https://github.com/vllm-project/afd-plugin) · [MegaScale-Infer 论文](https://arxiv.org/abs/2504.02263)

**AFD（Attention–FFN Disaggregation，注意力与前馈网络分离）把同一层中的 Attention 和 FFN 部署到不同的设备组。** 两组设备可以各自选卡数和并行方式。代价是每个拆分层都要来回传一次数据，因此通常需要用其他请求的计算填补等待。

## 1．一个 token 经过一层时，Attention 和 FFN 分别做什么？

以常见的串行 Transformer 解码层为例。假设模型正在续写“小猫钻进纸箱，它”，当前处理的 token 是“它”。模型用一组数字表示这个位置在当前层的特征，这组数字就是隐藏状态（hidden state）。

| 模块 | 对当前 token 做什么 | 推理时需要哪些数据 |
|---|---|---|
| Attention（注意力） | 用当前查询向量 Q 与可见位置的 K 计算相关性，再加权汇总 V。比如“它”可以从“小猫”等位置获取信息 | 当前隐藏状态、投影权重和本层的历史 KV Cache |
| FFN（前馈网络） | 对已经融合上下文的向量做非线性变换。普通 FFN 独立处理各个位置，不再读取其他 token 的 KV | 当前隐藏状态和 FFN 权重 |
| MoE FFN（混合专家） | 路由器为每个 token 选出 Top-K 个专家，将各专家的输出加权合并。每个专家本身就是一个 FFN | 路由权重、被选专家的权重，部分模型还有共享专家 |

下面是一个常见的 Pre-Norm 层。加号表示残差连接，图中省略归一化细节。拆开部署后，计算依赖仍然保留。

```text
本层输入 x → Attention → 与 x 相加得到 h → FFN / MoE → 与 h 相加 → 下一层
```

## 2．为什么要把它们分开部署？

混部时，一组设备既要为每个请求保留历史 KV，又要容纳模型权重。上下文变长，KV 读写压力通常增大。MoE 专家的计算效率则与每次分到的 token 数量密切相关，两侧的资源需求不总是同步变化。

AFD 让多个 Attention 实例共用一组专家。以 **2A1F** 为例，两个 Attention rank 分别维护自己的请求和 KV，一个 FFN rank 为两者计算专家。这里的 2 和 1 表示参与两种角色的进程数。

```mermaid
flowchart LR
    A0["Attention 0 · 请求组甲的 KV"] -->|"隐藏状态"| F["FFN · 两组共用的路由专家"]
    A1["Attention 1 · 请求组乙的 KV"] -->|"隐藏状态"| F
    F -->|"甲的结果"| A0
    F -->|"乙的结果"| A1
```

跨组传输的是当前层的激活值和必要的路由信息，历史 KV 留在 Attention 侧。若两组请求各有 4 个 token 命中同一专家，且 FFN 能把它们合并执行，这个专家就能一次处理 8 行输入。若分两次执行，或为凑批等得太久，这项收益就会缩小。

| 容易混淆的技术 | 拆分对象 | 主要数据交换 |
|---|---|---|
| PD 分离 | 处理输入的 Prefill 阶段和逐步生成的 Decode 阶段 | 阶段切换时转移或共享 KV Cache |
| EP 专家并行 | 不同设备放置不同专家 | 按路由分发 token，再合并专家结果。Attention 可以和专家同卡 |
| AFD | 每个拆分层的 Attention 和 FFN 分属不同设备组 | 逐层发送激活值，接收专家结果。FFN 组内部仍可使用 EP |
| DBO 双批重叠 | 将一次调度的请求分成两个微批交错执行 | 用一批的计算覆盖另一批的等待，混部与 AFD 都可采用 |

AFD 更值得在高并发、两侧负载能配平、互联带宽充足的场景验证。低并发时没有足够独立请求来填补空闲，逐层通信反而可能拉长单次解码时间。

## 3．同一个请求还得等 FFN，怎么并行？

假设一次调度有 128 个独立解码请求，每个请求本轮生成一个 token。把请求分成 A、B 两个微批，每批 64 个请求。A 的下一层必须等本层 FFN 返回，但 B 的本层 Attention 不依赖 A，可以先算。

```mermaid
sequenceDiagram
    participant A as Attention 设备组
    participant F as FFN 设备组
    A->>A: 微批 A 的第 L 层 Attention
    A->>F: 发送 A 的隐藏状态与路由信息
    par 处理独立请求
        F->>F: 计算 A 的路由专家
    and
        A->>A: 计算微批 B 的第 L 层 Attention
    end
    F-->>A: 返回 A 的专家输出
    A->>A: 合并 A 的结果，进入第 L+1 层
```

图中假设路由在 Attention 侧完成。FFN 改算 B 时，Attention 又能回到 A 的下一层，这种交替执行称为乒乓流水（Ping-Pong Pipeline）。

## 4．第三批能填掉多少等待？

假设每个微批的 Attention 和 FFN 各耗时 100 μs，单向通信 20 μs。先假设通信可以和计算重叠，且发送 B 不必等 A 的通信窗口释放。

| 时间（μs） | 微批 A 的进度 | 两批时 Attention 做什么 | 三批时 Attention 做什么 |
|---|---|---|---|
| 0–100 | Attention 计算 | 算 A | 算 A |
| 100–120 | 向 FFN 发送 | 算 B | 算 B |
| 120–200 | FFN 计算中 | 算 B | 算 B |
| 200–220 | FFN 完成计算 | 等 A | 算 C |
| 220–240 | 返回专家输出 | 等 A | 算 C |
| 240–300 | A 的结果已就绪 | 算 A 的下一层 | 继续算 C |

**两批时**，B 在 200 μs 算完，A 的结果要到 240 μs 才回来。每轮 Attention 有 40 μs 空闲，理想稳态利用率为 200 / 240 ≈ 83.3%。

**三批时**，C 占用 200–300 μs，覆盖了这段等待。但按顺序轮转，A 要到 300 μs 才能进入下一层，比两批晚了 60 μs。设备更忙，单请求延迟仍可能上升。

## 5．为什么 vLLM AFD 不能直接改成三批？

vLLM 的 AFD 由外部插件实现。通用执行器、AFD 插件和通信后端各有约束，单改微批数量无法打通三批流水。

| 层次 | 当前行为 | 代码或文档 |
|---|---|---|
| vLLM 配置 | `num_ubatches` 在 `enable_dbo=True` 时返回 2，其他情况读取 `ubatch_size` | [parallel.py](https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py) |
| GPU ModelRunner V2 | 通用 `UBatchRunner` 可以执行两个或更多微批 | [ubatch_utils](https://docs.vllm.ai/en/latest/api/vllm/v1/worker/gpu/ubatch_utils/) |
| AFD 插件 | CUDA 和昇腾已列出的原生 DBO 路径限定为两个微批 | [支持矩阵](https://github.com/vllm-project/afd-plugin/blob/main/docs/support.md) |
| 昇腾 Async CAM | Attention 侧运行 DBO，FFN 侧独立接收任务。通信窗口由接收钩子回收 | [Attention Runtime](https://github.com/vllm-project/afd-plugin/blob/main/docs/design/module/attention_runtime.md) |

**单通信窗口会改变上面的时间线。** 在 Async CAM 路径中，B 发出前需要先回收 A 使用的窗口。假如 B 在 200 μs 就尝试发送，而 A 的结果要到 240 μs 才能收回，执行就可能停在 B 的发送前，轮不到 C。

这条路径值得先看 `async_cam_dbo.py` 的接收钩子和模型侧的 `send → yield → receive` 顺序。可以尝试在等待窗口时先调度 C，或让多笔传输使用独立窗口。两种改法都要保证回传结果与层号、微批和请求一一对应。

## 6．三批一定比两批快吗？

[MegaScale-Infer 第 4.1 节](https://arxiv.org/html/2504.02263v1#S4.SS1) 给出了估算流水深度的条件。记较慢一侧的单微批计算时间为 T，单向通信时间为 C。当两侧计算时间接近且 C < T 时，要充分重叠通信，微批数 m 需满足：

```text
m ≥ 2 × (1 + C / T)
代入 T = 100 μs，C = 20 μs，得到 m ≥ 2.4，向上取整为 3。
```

这个条件用于估算隐藏等待需要多少微批，不能直接预测吞吐。[论文图 12](https://arxiv.org/html/2504.02263v1) 固定单个微批大小，从两批增加到三批后，Mixtral 8×22B、DBRX 和 Scaled-MoE 的解码吞吐分别提升 10%、28% 和 38%。实验中的总 batch 也增大了 50%。

如果固定总 batch，代价就不同。以每轮解码 384 个 token、256 个专家、Top-8 路由为例，假设路由均匀且 FFN 不跨微批聚合：

| 微批数 | 每批 token 数 | 平均每个专家每批收到的 token 数 |
|---|---:|---:|
| 2 | 192 | 6 |
| 3 | 128 | 4 |
| 4 | 96 | 3 |

每个专家处理的行数减少，Grouped GEMM 效率可能下降。此时要用新的微批大小重新测量 T 和 C，才能判断第三批是否划算。

## 7．怎样验证三批是否值得做？

1. **定位等待。** 先抓双批时间线，标出 Dispatch、专家 GEMM、Combine、窗口回收和下一批 Attention 的起止时间，确认哪一步阻塞了设备。
2. **固定总负载。** 保持模型、硬件、总 batch 和上下文长度分布一致，对比两批基线与三批原型。先校验输出一致性，再看设备空闲、通信等待和专家 GEMM 耗时。
3. **按服务目标判断。** 在相同 P99 单输出 token 耗时（TPOT）上限下比较每卡输出 tokens/s。若三批只在部分负载下获益，再考虑按负载切换流水深度。

以上时间线为算例，吞吐数据来自论文。昇腾三批调度与多窗口方案尚待实机验证。
