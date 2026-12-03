# Ambit：SDK、模型包与原生 Runtime 完整技术设计

版本：设计草案 v0.2 · 日期：2026-12-03 · 团队：Lab Ambient

**实现状态说明（2026-12-03）：本文是完整目标设计。当前已实现范围与限制以 [implementation roadmap](roadmap.md)、[部署文档](deployment.md) 和 [实际模型包协议](model-package.md) 为准；文中待实现 API 不等于现有功能。**

状态：用户已确认“一套系统、SDK + 统一模型包 + 原生 Runtime”的方向，并要求更新及推送文档。项目名称已确定为 Ambit，出品团队为 Lab Ambient。本文为待实现规范，不是已发布 API，不代表已验证性能、通用兼容性或绝对鲁棒性。代码片段均为接口草案。

## 1. 核心定位

Ambit 整个项目是一套多模态模型开发与部署系统，包含两个可独立安装的组件，并以统一模型包连接：

- Ambit SDK：Python/PyTorch 开发、训练、评测、导出；面向模型开发者。
- Ambit Model Package：包含模型图、预处理约定、输入输出 schema、兼容信息和验证向量的版本化部署产物。
- Ambit Runtime：C++ 原生运行库、CLI 与可选本地服务；首个执行后端为 ONNX Runtime；面向应用开发者，部署无需 Python。

Ambit Fusion 是 SDK 内的融合组件，其训练后计算图由 Runtime 执行。两边不手写两份神经网络实现。模型包可以使用自定义融合或单路模型，不强迫所有模型依赖 Fusion。

开发路径：数据与编码器 → SDK 训练/评测 → 导出并验证模型包 → Runtime 原生执行 → 应用。

使用路径：已有模型包 → 安装 Runtime → 检查兼容性 → 文件输入运行或 API 调用；无需安装 SDK，也无需重新训练。

下文第 5–10 节主要描述 SDK/Fusion 的张量与训练契约；第 11、17–19、21–25 节描述整套产品的原生部署和验收。Fusion 输出表示，模型包可通过任务头输出分类、检索向量或其他声明的结果，两者不可混淆。

Ambit Fusion 是一个可训练、可替换、可测试的多模态表示融合库，重点处理不同时间分辨率、模态缺失、质量变化和输入组合变化。

输入是用户编码器生成的表示及其时间、可用性和来源元数据；输出是融合表示及有效性元数据。框架不内置 walking、running 等业务类别，不绑定活动识别或健康任务。任务头、标签、损失函数和业务动作由使用者定义。

核心承诺是明确的输入输出契约、受控失败和可复现实验，而不是任意模态组合自动有效。不同表示空间通常需要训练投影和融合层；添加未知编码器不能只靠维度相同就兼容。

一句话：让开发者在明确的时间和缺失语义下，把多路表示组合成可供下游模型使用的表示。

## 2. 为什么值得做，以及什么情况下不值得做

目标用户：多模态研究者、穿戴与声学模型工程师，以及需要接入异步输入的 AI 团队。

候选价值：减少反复实现 mask、时间对齐、模态缺失、故障测试及表示接口的工作。可替换融合算法必须共享同一测试协议，避免每个模型各自定义评测条件。

若只实现拼接和 cross-attention 包装，没有减少接入代码、没有更完整的失败行为，也没有跨任务复用，应停止扩张或转成已有项目的扩展。新颖性需要系统调研；本文不作首创判断。

ORBIT 提供典型问题：模块组合变化、信号质量不稳定、不同采样率。但核心 API 不包含 ORBIT 专属类别和硬件协议，其他设备或公开数据也能接入。

## 3. 范围与边界

首版核心：Python SDK、统一模型包、C++/ONNX Runtime 部署库与 CLI；Fusion 采用已编码特征、无状态窗口调用、两至三个注册模态、异步时间对齐和固定长度融合 token。至少一个端到端模型包包含原生可执行的预处理、编码器、融合及任务头。

首版不承诺：任意编码器即插即用；未知模态零样本融合；通用 LLM 输入适配；分布式推理；自定义 CUDA；在线持续学习；医疗诊断；不受约束的实时流服务；公开模型市场；任意设备与全部硬件后端。

持续流的接收、排序、watermark、重试和会话缓存属于 Stream Engine 或外部运行时。Fusion 首版只接收已封装的窗口，验证其时间语义；不另造一套流式运行时。后续状态接口必须另发规范，不能暗中在模块内存储跨请求状态。

“鲁棒”分为两层：

- 工程层：形状、掩码、时间、隔离、有限资源和失败行为可以通过测试验收。
- 统计层：缺失/噪声/分布变化下的任务质量只能在定义的数据和扰动范围内测量，不保证所有未知输入有效。

## 4. 系统分层

```mermaid
flowchart LR
    A[数据 / 用户编码器] --> B[ModalityBatch 与校验]
    B --> C[投影 / 时间对齐 / 有效性过滤]
    C --> D[可替换融合层]
    D --> E[FusionOutput]
    E --> F[用户任务头 / 下游模型]
    G[训练任务与损失] --> D
    H[故障与泛化评测] --> B
    H --> E
```

开发与部署闭环：

```mermaid
flowchart LR
    A[数据与编码器] --> B[Python SDK 训练与评测]
    B --> C[导出器与一致性验证]
    C --> D[统一模型包]
    D --> E[C++ Runtime + ONNX Runtime]
    F[声明支持的文件或输入适配器] --> E
    E --> G[原生应用 / 本地 API]
```

核心与外部边界：

| 层 | 核心库负责 | 使用者负责 |
| --- | --- | --- |
| 数据 | schema 验证、支持的归一化接口 | 数据许可、真实配对、时钟映射和主体标识 |
| 编码 | 适配契约、版本匹配 | 编码器及预处理实现、有效感受野声明 |
| 融合 | 训练组件、mask、对齐、缺失策略 | 选择配置、训练数据与超参数 |
| 任务 | 标准输出、测试辅助函数 | 分类、检索、预测或生成头及损失 |
| 服务 | 可重入调用、资源约束约定 | 调度、鉴权、限流、持久化和实时采集 |

## 5. 数据协议

### 5.1 ModalitySpec：注册而非固定业务模态

每个注册模态声明 name、input_dim、encoder_id/version、preprocessor_version、时间语义、支持的 dtype 和质量字段定义。稳定的 modality_id 由配置清单确定，不依赖 Python 字典迭代顺序。

同一传感类型但编码器版本不同，应视为不同表示契约。未经支持的编码器或维度进入推理时返回兼容性错误，不能静默截断、补维或重新初始化投影层。

### 5.2 ModalityBatch

| 字段 | 形状 / 类型 | 语义 |
| --- | --- | --- |
| tokens | float [B, Tm, Dm] | 编码后的表示，允许各模态 Tm、Dm 不同 |
| valid_mask | bool [B, Tm] | True 表示可以使用；False 不参加统计或注意力 |
| evidence_start/end_us | int64 [B, Tm] | token 实际依赖原始输入的完整时间区间 |
| available_at_us | int64 [B, Tm] | 该 token 在所声明回放/服务时间轴上何时可获得 |
| sample_ids | 长度 B 的有序 ID | 跨模态逐行对应同一个样本/会话窗口 |
| encoder_signature | string | 编码器、预处理及特征定义的版本标识 |
| quality | 可选 float [B, Tm, Q] | 有定义的质量特征，不默认是概率 |
| quality_known | 可选 bool [B, Tm, Q] | 质量字段是否已知；未知不等于 0 或高质量 |
| clock_id | string | 已映射的统一时钟域标识 |

元数据不是可信标签。质量字段可以是缺失比例或饱和比例，应携带单位、范围和计算方式；不得输入从测试标签计算出来的“质量”。

所有字段的 batch 行必须相同且顺序一致。生产入口禁止隐式按数组位置猜配对；编码器前的 join 应验证 sample_ids。padding 的时间值不参与比较。

每个 batch 的 Tm 允许为零。缺失模态可省略或用全 False mask 表示；归一化后等价。数值为零但 mask=True 是合法观测，绝不能当缺失。

### 5.3 FusionRequest

包含 streams、sample_ids、query_start/end_us、decision_time_us、mode、schema_version、resource_limits。每项时间为每样本字段；允许 batch 内不同查询时刻。

mode=causal_online 时，任一使用的 token 必须满足：evidence_end_us <= query_end_us 且 available_at_us <= decision_time_us。query_end_us 不能晚于 decision_time_us。还要满足配置的历史范围和时效规则。

编码器若双向处理整段录音，即使 token 标注在早期，其 evidence_end 也必须覆盖完整感受野；不能伪装成因果 token。核心只能校验声明，无法自动发现所有上游谎报，需适配器测试。

mode=offline_bidirectional 允许离线上下文，但报告必须标记，不能与在线结果混报。

### 5.4 FusionOutput

首版统一主输出为 tokens [B, K, D]，K、D 为 checkpoint 配置；不直接输出业务类别。

同时返回 valid_mask [B,K]、status [B]、reason_codes、evidence_start/end_us、source_presence [B,M]、source_age_us、schema/model/config 版本及诊断统计。

v0.1 的 K 个 latent token 每个都可以关注同一查询窗口，不应解释为 K 个连续时间片。时间区间是参与计算的可用证据范围，不是因果贡献解释；attention 权重也不是因果归因。

状态：valid、degraded、unavailable。非法结构或模型数值失败走显式错误，不冒充 unavailable。degraded 表示进入经过验证的退化路径，不保证预测正确。缺失哪些模态会触发 degraded 由配置决定。

下游分类/检索头可做 masked pooling。生成模型需要训练投影器并满足目标模型输入协议，首版只预留接口。无有效输出时禁止任务头把零向量继续分类成默认类别。

## 6. 时间对齐与因果约束

首版采用“固定查询窗口 + 时间感知特征”，不对所有模态强行重采样到相同频率。

处理顺序：验证配对与时钟 → 检查区间 → 根据查询时刻过滤未来/迟到/过旧 token → 应用 valid_mask → 投影与相对时间编码 → 融合。

时间编码以查询端点为参考，记录相对位置、持续时间和观测年龄，避免直接将巨大绝对时间戳转 float32 丢精度。int64 先做差，再按固定单位缩放。

首版默认在线时间违规直接报错，要求数据适配器修正；可显式选择排除违规 token 的模式，必须计数并返回原因。不得悄悄移动时间戳“修复”。

所有来源必须映射到同一时钟域。无法映射、误差超过任务阈值时拒绝时间对齐。时间错位实验是模拟扰动，不证明消除了真实设备漂移。

晚到数据不自动修改已发布输出。需以新 revision 重新调用，历史结果保留其版本。在线评测必须模拟到达时间，不能只按事件时间回放而泄漏迟到信息。

## 7. 三种首版融合策略

### 7.1 PooledConcat：可解释的简单基线

每个模态在有效 token 上池化，投影到统一维度；按固定模态 ID 排序拼接并携带 presence/quality-known，再映射为 K×D 输出。缺失表示与 presence 一起输入，避免缺失和真实零值混淆。

不把该策略宣传成高效或高级；它是验证复杂方法是否必要的基线。每个配置分别训练，参数量、输出预算和训练预算均报告。

### 7.2 QualityGated：质量/年龄/可用性感知门控

对每路有效池化表示计算门控，输入可以包含可观测质量、年龄与缺失状态。缺失模态的权重必须为零；仅对有效模态归一化。全部缺失走 unavailable 分支，不能对全 -inf 做 softmax。

质量未知有独立编码。门控需训练，不规定噪声增加时权重必定单调降低；该行为作为诊断而非未经证明的保证。

### 7.3 LatentCrossAttention：可变输入到固定输出预算

将各路 token 投影并加模态、相对时间编码；K 个 learned queries 对有效输入做 cross-attention。输入总 token 数设置硬上限，输出 K 固定。

复杂度主要随 K×输入 token 数变化；仍需实测内存、投影开销和后续层，不能仅凭公式承诺加速。任意截断策略会改变任务质量，必须显式配置、报告；v0.1 默认超限拒绝。

各策略的输出 schema 相同，但表示空间不同。更换策略或 checkpoint 后要重新训练/验证任务头，不能假设 head 无缝复用。

## 8. 缺失与故障处理矩阵

| 故障 | 默认行为 | 验收 |
| --- | --- | --- |
| 某模态不存在 | 归一化为缺失；若组合在支持清单内则退化执行 | 与全 False 输入等价 |
| 所有模态无有效数据 | 输出零占位、全 False 输出 mask、unavailable | 不执行空注意力；不产出有效预测 |
| 未验证的模态子集 | 默认拒绝；研究模式可显式放行并标记 unsupported | 不能标 valid |
| NaN/Inf 有效 token | 默认报错并定位样本/模态 | 不让非有限值传播 |
| padding 中 NaN/Inf | 进入任何算子前用 where 等操作替换为有限值 | 改变 padding 不改变输出 |
| 维度、dtype、设备不匹配 | 显式错误；转换须调用者配置 | 不暗中复制大张量或降精度 |
| batch 行错配 | 拒绝 | 不跨人融合 |
| 时间反向、未知时钟、未来泄漏 | 拒绝或显式排除策略 | 违规计数准确 |
| 超限 token / batch | 预检拒绝；可选受控降采样属独立近似策略 | 内存有上限，记录代价 |
| OOM / 算子异常 | 类型化错误，上层决定重试 | 不返回上一次结果 |
| 未知模态 / 编码器升级 | 兼容性错误 | 不随机创建新投影 |
| 质量缺失或越界 | 缺失用 known=False；越界默认拒绝 | 不把缺失当满分 |
| stale 输入 | mask 失效并报告来源年龄 | 不能刷新旧证据时间 |
| 推理中断 | 不提交部分结果 | 无共享会话状态污染 |

严格模式默认优先；容错策略必须配置并在输出报告。错误对象包含 code、字段、样本索引与安全的摘要，不默认记录原始音频或特征内容。

## 9. 数值和掩码规范

内部 mask 统一 True=有效。后端适配器负责转换不同算子的语义，测试不能只检查形状。PyTorch SDPA 的布尔 mask True 表示参与注意力，且 dropout_p 需要调用者在推理时明确设为 0；参见官方文档 [S1]。

masked mean 分母为有效数量；数量为零走缺失分支。invalid token 必须先替换为有限值，不能依赖 NaN×0=0（该式不成立）。softmax 前检查每行至少一个合法 key；全部无效的样本分离处理。

FP32 为参考执行配置；低精度仅对明确后端和配置启用。涉及归一化与累加的精度策略需记录。输出 finite 检查在开发及验证模式启用，生产模式策略与开销可配置。

eval 模式关闭随机 dropout；所有随机扰动支持 seed。跨设备/不同内核未必 bitwise 相同，应采用事先定义的数值容差并报告运行环境。

## 10. 训练设计

默认先冻结用户编码器，训练投影、融合层和任务头；端到端训练是可选路径，必须记录变化。

训练 batch 同时保留完整输入和明确的 modality/token dropout。训练缺失分布由配置决定，不能假设随机 dropout 覆盖所有真实掉线。记录支持模态子集；M 很大时不宣称验证所有 2^M 组合。

全部缺失的样本不得送入监督损失并训练成某个类别，应计入不可用覆盖统计；若整个 batch 没有有效样本，跳过优化器更新并记录原因。

任务由使用者定义：分类可用交叉熵；检索可用对比损失；预测可用回归损失。融合核心不 import 任务类别。可选跨子集一致性/蒸馏损失须作为独立消融，避免将教师信息注入评测输入。

归一化统计、质量阈值、拒答/校准参数只在训练/验证集合确定。按主体、会话、时间及原始记录隔离划分，检查重叠窗口。合成扰动的标签仍需有效；如果扰动破坏真实任务语义，不能沿用原标签声称性能降低只是模型错误。

保存：数据清单与许可说明、划分 hash、编码器版本、配置、随机种子、代码 commit、依赖、权重、训练日志与模型卡。v0.1 不自动下载或重发未核验许可的数据。

## 11. 原生推理与版本兼容

训练侧 checkpoint 不作为 Runtime 加载格式。SDK 导出确定的模型图和权重，模型包由第 21 节定义；原生 Runtime 不加载 Python、pickle 或动态脚本。

Runtime 首版使用 C++ 和 ONNX Runtime 官方 C/C++ API。融合的投影、门控、注意力和任务头留在模型图，输入验证、时间过滤、资源限制和错误封装在 C++；两边共同使用版本化 schema 与 golden vectors，避免两套语义漂移。

加载时校验 package/schema 版本、模态 registry、encoder signature、K/D、归一化、支持子集、模型图输入输出和后端算子兼容性。仅维度一致不构成兼容。重要字段不能静默覆盖。

ONNX Runtime 是执行后端，不是自研推理引擎。首版固定一个 ONNX opset 与 CPU FP32 支持配置，版本由 M0 的导出试验锁定。GPU、手机或低精度配置逐一建立支持矩阵；不存在默认全平台兼容。

单次执行对输入只读，无隐式可变跨请求状态。不同请求拥有独立工作区；模型实例的并发和线程配置有明确约束。特征缓存延后，若加入须按主体、内容、编码器和配置版本隔离。

CPU 是首版验收后端。加速器回退默认不静默发生：允许回退必须配置，返回实际后端并记录性能影响。ExecuTorch 可作为后续移动/嵌入式后端，首版不同时维护两条导出链。

在输入/图静态分析阶段限制 shape、张量字节数和中间规模；执行器仍可能 OOM，须结构化返回错误。运行中任务取消不等于可抢占底层计算，超时结果不得再提交给新请求。

## 12. API 草案与下游用法

```python
# 设计草案，不是已经可安装的包
fusion = FusionModel.from_config(config)
request = FusionRequest(
    streams={"audio": audio_batch, "motion": motion_batch},
    sample_ids=sample_ids,
    query_start_us=start,
    query_end_us=end,
    decision_time_us=decision_time,
    mode="causal_online",
)
result = fusion(request)
usable = result.valid_mask.any(dim=1)
# 只对可用样本执行任务头；任务头和类别由应用定义
predictions = task_head(result.tokens[usable], result.valid_mask[usable])
```

上述 Python 示例是 SDK 调用方式；Runtime 使用第 22 节的模型包与原生接口，无需在部署端安装这些 Python 类。

SDK 核心公共对象：ModalitySpec、ModalityBatch、FusionRequest、FusionOutput、FusionConfig、FusionModel、FusionError。

扩展一个新编码器需要：映射其表示、提供实际时间感受野、填写签名、跑适配器契约测试。扩展新任务只需要新增 head/loss/metrics，不修改核心。扩展融合算法需遵守同一输入输出与空输入契约。

## 13. 两个示例证明框架复用

示例 A：同一数据集中的同步加速度/角速度，任务头做活动分类。类别仅存在 examples 中。

示例 B：真实配对的音视频片段，构建融合 clip embedding，配文本查询或其他明确的检索目标，评估检索。具体数据、编码器及许可待选；不伪造音视频配对，也不凭相同 clip ID 在特征里泄漏答案。正负样本、同源内容跨集合及近重复应检查。

两个示例共用核心、schema、缺失策略、fusion registry 和测试协议，允许使用不同配置与 checkpoint。独立训练不意味着共享统一语义空间，也不要求同一权重跨任务直接迁移。

若 B 需要修改融合或运行时核心才能接入，暂停扩张，记录原因并修订接口；若只有 A 完成，只能标 alpha，不能声称跨任务框架验证完成。第二个任务必须导出为同一格式的包并由同一 Runtime 执行，不能仅在 Python 中运行证明部署复用。

## 14. 测试与发布门槛

### 14.1 必须通过的工程不变量

- padding 值变化不影响有效输出，invalid 输入不参与梯度。
- 请求字典顺序变化不影响结果；模态 ID 和参数绑定稳定。
- 省略模态与全 False mask 等价；全部缺失不产生 NaN 或有效输出。
- eval 下逐样本与 batch 执行在容差内等价；样本间不串信息。
- 因果模式加入未来 token 后，默认报错；排除模式中有效结果不变。
- 改变查询时刻正确改变可用集合，超时后不能伪装新数据。
- 输入 dtype、维度、超限、时钟冲突、版本冲突得到预期错误类型。
- checkpoint 保存加载、重复调用与中断后再次调用无隐藏状态残留。
- 输出对参与输入的梯度有限；每种可训练策略有训练 smoke test。

采用单元测试、性质测试和随机 schema fuzzing。数值容差按 dtype/后端预注册，不能为了通过错误结果临时放宽；FP32 参考可从 atol=1e-5、rtol=1e-4 开始验证，最终值由实测确定并记录。

### 14.2 统计鲁棒性矩阵

每个任务测试：完整模态、每个支持缺失子集、随机/连续缺失、不同噪声强度、时间偏移、质量字段未知、主体/设备域变化、不同序列长度。

报告质量、覆盖率、不可用比例、拒答后的风险、校准（任务头适用时）及最差子组；不能只报告排除失败样本后的准确率。工程 degraded 与统计置信度分开。

已知质量受损不保证融合必然优于单模态。必须列出负结果、单模态基线及完整输入简单融合，验证新增复杂度是否值得。

### 14.3 性能评测

固定硬件、依赖、dtype、B/T/K/D、模态数、warmup 和重复次数；GPU 计时需同步，记录峰值 allocated/reserved memory。报告 median/p95 和波动。

分开报告：编码器、对齐投影、融合、下游任务头和端到端开销。使用预计算特征的加速不等于节省编码器开销。固定输出预算比较，并披露参数量及训练预算差异。

不提前承诺速度倍数。性能门槛由选定 workload 的基线和用户需求确定；发布前必须填入实际表格，不以空泛“高性能”替代数据。

### 14.4 发布阻断条件

配对串行错误、未来数据泄漏、全空输入有效输出、非有限值传播、用户间信息污染、未报告静默截断、checkpoint 不兼容未拦截，任何一项失败均阻断发布。

统计收益未建立不一定阻断实验工具发布，但必须标明研究状态；不能宣称方法优越或生产鲁棒。跨任务复用未通过只发布 alpha。

## 15. 可观测性与数据最小化

结构化诊断：输入 token 数、使用 token 数、每模态缺失/过期数量、窗口覆盖、拒绝原因、策略、模型签名、执行耗时。

默认不写原始数据、embedding 或可识别用户 ID；sample ID 在日志中可散列或使用短期关联值。保留期限、删除和访问控制由服务层负责，不把 hash 当充分匿名化。

若导出 trace，明确分为 metadata-only 与含特征的显式调试模式；健康/音频示例默认使用公开许可或合成数据。

## 16. 与现有工具和其他 Lab Ambient 项目的关系

| 工具 | 能力 / 应复用部分 | 本项目的待验证增量 |
| --- | --- | --- |
| PyTorch | Tensor、自动微分和注意力算子 | 多模态时间/缺失契约与可替换融合协议 |
| Transformers Processor | 为特定模型准备多模态输入 [S2] | 用户编码表示到任务无关融合输出；不替代模型专属 processor |
| MediaPipe | 流同步与时间戳边界 [S3] | 已编码表示的可训练融合及统一故障评测 |
| vLLM | 多模态处理、缓存、推理输入 [S4] | 不重复造 serving；可探索适配其支持的模型接口 |
| Stream Engine | 连续输入、会话与调度 | Fusion 负责一次窗口内表示融合 |
| ModuleBench / TraceBench | 扰动与系统实验 | Fusion 是被评估组件 |
| Distill | 教师到少模态学生的训练 | 可使用 Fusion 教师，但损失和实验单独维护 |
| TokenBudget / Precision | 输入压缩和数值配置 | 首版只设资源限制；成熟后以显式近似插件接入 |
| SplitGuard / StateCheck | 泄漏和执行一致性审计 | 复用其测试规范，不要求先实现这些项目 |

## 17. 单项目、两个组件的仓库与发布

```text
ambit/
  sdk/python/ambit/
    fusion/             # 表示接口、对齐、可训练融合
    training/           # 示例训练与任务适配
    export/             # ONNX 导出、包构建与验证
  runtime/
    include/ambit/    # 原生 API / C ABI
    src/                # 输入校验、包加载、后端执行
    backends/onnx/      # 首版唯一后端
    cli/
    server/             # 可选本地 HTTP 服务
  schemas/              # manifest、请求、输出和错误 schema
  conformance/          # 跨语言 golden vectors 与负例
  examples/{imu_classification,av_retrieval}/
  benchmarks/
  docs/
```

SDK 和 Runtime 可独立安装，但 schema 与兼容矩阵统一发布。Python 依赖不进入 Runtime 分发包。Runtime 使用 CMake 构建；Linux/macOS CPU 为候选首发目标，只有实际 CI 通过的平台才发布支持声明，Windows 和手机后续独立验收。

提供预编译包及可复现构建说明；原生库、CLI、可选服务分别打包。安装包需声明 ONNX Runtime 等原生依赖的链接方式和许可，不把“无需 Python”误写为“没有任何运行时依赖”。

代码、权重、数据与后端许可证分别列出，发布前由团队确定代码许可证及模型分发权限。

## 18. 里程碑与停止条件

| 阶段 | 产物 | 完成条件 |
| --- | --- | --- |
| M0 契约与导出可行性 | schema、最小模型、原生加载样例 | 在选定后端验证空输入、动态长度、mask 与算子支持，锁定版本 |
| M1 SDK 与模型包 | 融合、训练、导出、manifest、测试向量 | 一个完整 IMU 模型包训练与导出通过 |
| M2 原生闭环 alpha | C++ Runtime、CLI、输入校验 | 无 Python 的干净环境加载、推理、错误处理及数值检查通过 |
| M3 鲁棒性与 API | 故障测试、性能报告、原生接口与可选服务 | 超限、时间、缺失、并发、包损坏等发布阻断项通过 |
| M4 跨任务与发布 | 第二个完整模型包、文档、二进制产物 | 同一 Runtime 不改核心运行两个不同任务，支持矩阵有实测依据 |

首版完整交付目标为 M4；M2 可作为清楚标注限制的 alpha。先做一个可重复的完整闭环，不提前做模型市场、云控制台或分布式调度。

停止/转向条件：没有可合法分发的有用模型包；导出成本大于用户收益；不同任务无法共享契约；复杂融合不及简单基线；现有工具已可满足需求。可以发布实验结果或上游扩展，不为维持项目范围继续扩张。

## 19. 设计决策与待定项

已确认：整套开发到部署系统；SDK/Runtime 独立安装；统一模型包；Fusion 不固定 class；Python 用于训练导出；C++ 原生部署；首版 ONNX Runtime；跨语言一致性测试；两个任务验证复用。

待 M0 确定：数据与许可、编码器、opset、后端版本、平台、资源限制、数值容差、时间阈值、模型子集、预处理算子白名单、输出 schema、负责人和里程碑时间。

完全鲁棒的可执行解释：在已发布支持范围内满足契约；不支持条件下可检测地失败；统计未知条件下不伪造正确性。工程原生化不自动带来性能收益、实时保证或临床适用性。

## 20. 官方技术参考

核验日期：2026-12-03。引用用于说明已有能力与实现注意事项，本文架构是设计建议。

- [S1 PyTorch SDPA：mask 与 dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [S2 Transformers 多模态输入模板](https://huggingface.co/docs/transformers/main/chat_templating_multimodal)
- [S3 MediaPipe 同步](https://developers.google.com/edge/mediapipe/framework/framework_concepts/synchronization)
- [S4 vLLM 多模态处理设计](https://docs.vllm.ai/en/stable/design/mm_processing/)
- [项目方向总览](https://github.com/lab-ambient/library/blob/main/docs/lab-ambient/open-source-research-directions.md)

## 21. 统一模型包：开发与部署的唯一交接产物

模型包是一个版本化目录，压缩仅作为传输形式。首版从本地路径加载；未来 pull/push 是分发功能，不是运行所需依赖。

```text
model-package/
  manifest.json
  graphs/pipeline.onnx
  preprocessing.json
  schemas/input.json
  schemas/output.json
  test_vectors/inputs.bin
  test_vectors/expected.bin
  test_vectors/cases.json
  MODEL_CARD.md
  LICENSES/
```

首版测试向量采用“JSON 元数据 + little-endian 原始 tensor 文件”，元数据声明 dtype、shape、offset、字节长度和哈希，加载时检查范围与乘法溢出。原生验证工具不依赖 Python；SDK 中的 NPZ 等内部格式不作为分发协议。

manifest 最少包含：

| 字段 | 含义 |
| --- | --- |
| package_format_version / package_version | 包格式与模型产物版本分别维护 |
| name / package_digest | 名称与内容寻址标识；运行记录使用 digest |
| runtime_compatibility | Runtime API 与后端的支持范围 |
| graph / opset / tensor_bindings | 模型图位置、opset、语义字段到图张量名的映射 |
| inputs / outputs | 类型、维度、单位、shape 上限、任务语义 |
| modality_registry | 编码器签名、模态 ID、允许缺失组合 |
| preprocessing | 有限白名单操作、参数、顺序和版本 |
| temporal_policy | 时钟、因果模式、感受野、查询和过期规则 |
| resources | batch/token/内存约束及实测目标环境 |
| task | 任务头类型、输出解释、标签或向量空间版本 |
| artifacts | 文件相对路径、大小与 SHA-256 |
| validation | golden vectors、容差和报告版本 |
| license / provenance | 权重及依赖许可、训练来源与限制 |

digest 计算排除自身字段，采用固定规范化 manifest 与 artifact 哈希规则，避免循环定义。哈希检测内容损坏，不证明发布者可信；远端签名/信任策略属于后续分发设计。

支持两个 profile：

- end_to_end：原始声明格式输入，经预处理、编码、融合、任务头输出；首个完整示例必须属于此 profile。
- feature_only：调用者提供已编码表示，包检查编码器签名；必须明确提示编码器在包外，不能宣传端到端脱离 Python。

首版优先导出单一 ONNX 图以减少中间拷贝；多图 DAG 是后续能力。不能导出的预处理只允许使用 Runtime 已实现、版本化的白名单算子。包不携带任意 Python、shell 或可自动执行的 native plugin。

输出类别可在单个包内固定，但 Runtime 不硬编码类别；更换分类为检索包不需要修改 Runtime。表示输出同样声明其维度、归一化与空间版本，不能跨不同 checkpoint 直接比较相似度。

加载先验证路径、资源与哈希，再创建推理 session。拒绝绝对路径、目录穿越、越界符号链接、压缩炸弹、缺失 external tensor 文件及未声明文件引用；对 ONNX 外部数据做同等检查。模型文件应当视为不可信输入；首版只运行已审核来源，并建议服务进程隔离，不能称 native runtime 自带沙箱。

## 22. Runtime：原生库、CLI 与服务

### 22.1 原生核心

C++ 负责 PackageLoader、RequestValidator、TemporalFilter、Preprocessor、BackendSession、OutputValidator。执行顺序固定：验证模型包 → 创建执行器 → 校验请求 → 时间及缺失处理 → 预处理 → 模型执行 → 输出校验与状态封装。

对外 C ABI 采用 opaque handle、版本化结构、明确 buffer 大小、错误码和显式释放函数。异常不越过 ABI 边界；输出由谁分配/释放、输入需保持存活多久必须有文档。首版复制型输入为正确性基线，零拷贝后续单独定义所有权和设备同步。

不同模型实例、请求工作区独立。发布线程安全范围，限制并发数与执行线程，避免嵌套线程池过量占用。服务包装不改变模型语义。

### 22.2 CLI 目标接口

```bash
# 目标接口，尚未实现
ambit inspect ./model-package
ambit validate ./model-package --vectors
ambit run ./model-package --input ./sample-session --output result.json
ambit serve ./model-package --host 127.0.0.1 --port 8080
```

首版 inspect/validate/run 为必交付；本地 HTTP 服务作为 M3 交付，非首个模型跑通的前置条件。pull/push/公开 registry 不纳入首版，避免在模型价值未验证前建立分发平台。

### 22.3 服务 API

建议 GET /v1/health、GET /v1/model、POST /v1/infer。metadata 返回 digest、输入输出 schema、实际后端及支持范围，不伪装成通用聊天 API。

首版仅面向本机，默认 loopback；远程暴露需要显式配置认证、TLS 终止与限流策略。限制请求字节、batch、token 数、并发、队列及超时；客户端取消后丢弃结果，不承诺立即中断底层 kernel。

响应封装 request_id、model_digest、实际后端、结果状态、任务 payload、证据时间与错误码。非法请求、无法满足资源约束、包不兼容、执行错误和正常 unavailable 应可区分。首版不在 infer 请求中接受任意文件路径、URL 下载或动态模型代码。

模型包同一输入在 CLI、C ABI 和 HTTP 中得到等价结果；传输格式转换不能改变时间精度或 mask。

## 23. SDK 导出流水线与训练部署一致性

训练 → eval/freeze → 导出图 → 结构检查 → 包构建 → 后端兼容检查 → golden vectors → 任务级回归 → 打包。

1. 导出模式固定 dropout、归一化和权重；训练 checkpoint 与部署包建立可追溯映射。
2. 空模态不依赖所有后端支持零长度 attention。图输入可使用至少一个有限占位 token + False mask，全空样本由原生层直接产生 unavailable。部署和 Python 包装使用相同协议。
3. 将 Python 数据依赖分支改为可导出的受支持图行为；不支持的模块导出时报错，不静默回退 Python 执行。
4. golden vectors 包含正常、单模态、全空、不同长度、未知质量、过期、未来时间、超限和版本不符；错误案例比对错误码，正常案例比对形状、状态、mask、数值及时间范围。
5. 分层验证预处理、编码器、中间表示、融合和任务输出，定位差异；不能仅比较最终类别相同。
6. FP32 作为首次基准；量化与其他后端有独立包变体、容差和质量报告。数值容差通过不替代任务级质量验收。
7. 导出报告记录不支持算子、动态 shape 范围、后端回退、依赖、平台和实测资源；未验证配置拒绝声称支持。

Python SDK 可以先实现参考处理，但原生端必须有共享测试向量验证每条规则。代码不必相同，协议与行为必须一致。首版避免过多可配置算子，以降低双端实现维护成本。

## 24. 完整产品的发布验收

| 维度 | 必须证明的结果 |
| --- | --- |
| 无 Python 部署 | 干净环境中只安装原生分发物和声明依赖，加载 end_to_end 包完成推理 |
| 模型完整性 | 预处理、编码器、融合及任务头均有可部署执行路径 |
| 跨语言一致 | Python 与原生 golden vectors、失败规则及任务质量回归通过 |
| 跨任务复用 | 分类与检索两个包由相同 Runtime 执行，不修改核心 |
| 包安全与兼容 | 损坏、路径越界、超大 shape、缺失外部权重、opset/版本不符能拒绝 |
| 运行鲁棒性 | 并发隔离、取消、超时、OOM 和全空输入行为可复现 |
| 长时测试 | 固定 workload 连续运行，报告峰值/稳态内存及增长趋势，失败重试不积累资源 |
| 性能 | 分阶段和端到端延迟、吞吐、内存；明确机器、并发和有效样本覆盖 |
| 外部接入 | 未参与核心实现的开发者按文档完成安装、运行和 API 接入，记录阻碍 |

目标是减少从模型到应用的工作量；不以语言选择、命令数量或“像 Ollama”作为通过标准。Ollama 仅作为安装运行体验的参照，不承诺同等模型生态或用户规模。

## 25. 后续扩展与风险

- 先扩大经过验证的模型包，不先建设市场；第三方包需遵循格式、许可和验证规则。
- 目标设备明确后再选择 GPU、CoreML、其他 ONNX execution provider 或 ExecuTorch；每条路径单独验证算子和性能。
- 手机或嵌入式支持包含构建、资源、输入适配与设备测试，不能由 C++ 编译成功推断可用。
- Rust 可作为后续绑定或服务实现，但首版不同时维护 Rust/C++ 两套核心。ONNX Runtime 官方 API 页面将 Rust 列为社区 API；选择基于维护能力而非语言偏好。
- 没有用户可用的模型包，运行时本身不一定有产品价值；优先验证包的有用性、合法分发和接入成本。

补充官方参考：

- [ONNX Runtime API 与语言支持](https://onnxruntime.ai/docs/api/)
- [ONNX Runtime 执行后端](https://onnxruntime.ai/docs/execution-providers/)
- [ONNX Runtime 移动部署与后端限制](https://onnxruntime.ai/docs/tutorials/mobile/)
- [ExecuTorch C++ Runtime](https://docs.pytorch.org/executorch/stable/using-executorch-cpp.html)
- [Ollama 模型导入与分享](https://docs.ollama.com/import)
