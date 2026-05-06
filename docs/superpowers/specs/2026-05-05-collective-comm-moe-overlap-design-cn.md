# 研究设计：LLM推理服务中的集合通信优化与MoE通信-计算重叠

**日期**：2026-05-05
**作者**：研究团队（KAIST CASYS Lab）
**目标会议**：MICRO/HPCA/ISCA

---

## 1. 研究概述

### 1.1 核心研究问题

集合通信算法和MoE通信-计算重叠策略如何影响LLM推理服务的端到端性能？

### 1.2 研究目标

1. 扩展LLMServingSim的集合通信建模能力
2. 实现多种通信算法（Ring、Tree、Hierarchical）
3. 设计MoE通信-计算重叠调度策略
4. 在不同硬件配置和模型规模下进行系统性性能评估

### 1.3 预期贡献

- 可配置的集合通信算法框架（用于LLM服务模拟）
- MoE模型的通信-计算重叠调度策略
- 不同通信算法在LLM服务场景下的对比分析

---

## 2. 研究架构

### 2.1 阶段一：优化技术复现（验证）

**目标**：使用LLMServingSim复现和分析主流LLM推理优化技术的性能影响。

**复现的技术**：

1. **连续批处理（Continuous Batching）**
   - 对比连续批处理 vs 静态批处理的吞吐量
   - 分析批大小对TTFT/TPOT的影响
   - LLMServingSim已支持（vLLM/Orca风格）

2. **前缀缓存优化（Prefix Caching）**
   - 对比NPU-only vs NPU+CPU vs NPU+CXL三级缓存性能
   - 分析不同缓存命中率下的TTFT改善
   - 已支持（RadixAttention）

3. **预填充/解码分离（Prefill/Decode Disaggregation）**
   - 对比分离部署 vs 共存部署的性能
   - 分析KV Cache传输开销对TPOT的影响
   - 已支持

4. **MoE专家并行**
   - 对比不同专家数量（8/16/64）的性能
   - 分析专家路由策略（RR/RAND/FAST）的影响
   - 已支持

**验证方法**：
- 使用`evaluation/figure_5.sh`和`evaluation/figure_8.sh`的数据
- 与vLLM、SGLang、Orca论文中报告的数据对比

### 2.2 阶段二：集合通信算法优化（核心贡献）

**目标**：在LLMServingSim中实现多种集合通信算法，研究不同算法在LLM服务场景下的性能差异。

**待实现的算法**：

1. **Ring AllReduce**
   - 已实现（`total_ring_data()`）
   - 通信量：`2 * (N-1) * S`（S = L/N）

2. **Tree AllReduce**
   - 新实现
   - 通信量：`2 * log2(N) * S`
   - 适用于小消息、高延迟网络

3. **Hierarchical AllReduce**
   - 新实现
   - 节点内Ring + 节点间Tree
   - 适用于多节点拓扑

4. **Ring AllToAll**
   - 已实现
   - 通信量：`(N-1) * S`

5. **Direct AllToAll**
   - 新实现
   - 通信量：`(N-1) * S`（与Ring相同）
   - 延迟：`S / 带宽`（单跳）vs Ring的`(N-1) * S / 带宽`
   - 需要全交叉连接（full crossbar）
   - 适用于NVLink/NVSwitch等带宽均匀的拓扑

**扩展点**：

1. **`power_model.py` - `total_ring_data()`函数**
   - 扩展支持多种算法
   - 添加算法选择参数

2. **`trace_generator.py` - 通信建模**
   - 根据选择的算法生成不同的通信trace
   - 支持逐层算法选择

3. **`config_builder.py` - 配置扩展**
   - 添加集合通信算法配置项
   - 支持不同层使用不同算法

**评估指标**：
- 通信延迟占比
- 端到端TTFT/TPOT
- 不同NPU数量下的扩展性

### 2.3 阶段三：MoE通信-计算重叠（创新点）

**目标**：设计和评估MoE模型中ALLTOALL通信与专家计算的重叠策略。

**核心问题**：
在MoE推理中，ALLTOALL通信（专家路由）和专家计算是串行的。重叠这两者可以显著降低延迟。

**重叠策略**：

1. **细粒度重叠（Fine-grained Overlap）**
   - 将ALLTOALL通信分成小块
   - 每完成一块通信，立即开始对应专家的计算
   - 需要修改`trace_generator.py`中的MoE trace生成逻辑

2. **流水线重叠（Pipeline Overlap）**
   - 不同token的通信和计算重叠
   - Token 1的通信与Token 2的计算并行
   - 需要修改调度策略

3. **预测性重叠（Predictive Overlap）**
   - 离线profile每个专家在不同token数量下的计算时间
   - 构建查找表：`(expert_id, token_count) → computation_time`
   - 运行时，从查找表预测专家计算时间
   - 如果预测的计算时间超过通信时间，提前开始ALLTOALL通信
   - 需要将profile数据添加到性能模型目录

**实现点**：

1. **`trace_generator.py` - MoE trace生成**
   - 修改`_synthesize_trace()`函数
   - 支持通信-计算重叠的trace生成

2. **`scheduler.py` - 调度策略**
   - 添加重叠感知的批处理调度
   - 优先调度可以重叠的请求

3. **`power_model.py` - 通信建模**
   - 支持分块通信的能耗计算
   - 记录重叠比例和效率

**评估指标**：
- 重叠比例（Overlap Ratio）
- 端到端延迟改善
- 不同MoE模型（Mixtral-8x7B、Phi-mini-MoE）的收益

### 2.4 阶段四：模拟器精度提升（后续）

**目标**：提高LLMServingSim对真实硬件的模拟精度，特别是集合通信和MoE场景。

**任务**：

1. **集合通信延迟校准**
   - 在真实硬件（A6000、H100）上测量Ring AllReduce / AllToAll的实际延迟
   - 与LLMServingSim模拟结果对比
   - 调整`total_ring_data()`函数中的通信模型参数

2. **MoE专家路由延迟校准**
   - 测量不同专家数量（8/16/64）下的ALLTOALL延迟
   - 验证`gate_function.py`中路由策略的准确性
   - 校准`trace_generator.py`中的专家计算延迟

3. **注意力延迟预测改进**
   - 当前使用scikit-learn模型预测注意力延迟
   - 收集更多真实数据点以提高预测精度
   - 重点关注长序列场景（>4K tokens）

**验证方法**：
- 使用`evaluation/compare.sh`对比改进前后的精度
- 与真实系统的TTFT/TPOT/ITL指标对比

---

## 3. 实施计划

### 3.1 阶段一实施：优化技术复现

**需修改的文件**：
- 无需代码修改（现有功能）
- 使用现有评估脚本

**步骤**：
1. 运行`evaluation/figure_5.sh`进行吞吐量验证
2. 运行`evaluation/figure_8.sh`进行精度对比
3. 分析结果，识别优化机会
4. 记录发现

### 3.2 阶段二实施：集合通信算法优化

**需修改的文件**：
- `inference_serving/power_model.py` - 添加新通信算法
- `inference_serving/trace_generator.py` - 支持算法选择
- `inference_serving/config_builder.py` - 添加算法配置
- `cluster_config/*.json` - 添加算法字段

**步骤**：
1. 设计算法抽象接口
2. 实现Tree AllReduce算法
3. 实现Hierarchical AllReduce算法
4. 实现Direct AllToAll算法
5. 添加配置支持
6. 更新trace生成以使用选择的算法
7. 运行评估并对比算法

### 3.3 阶段三实施：MoE通信-计算重叠

**需修改的文件**：
- `inference_serving/trace_generator.py` - 重叠trace生成
- `inference_serving/scheduler.py` - 重叠感知调度
- `inference_serving/power_model.py` - 重叠能耗建模

**步骤**：
1. 设计重叠策略接口
2. 实现细粒度重叠
3. 实现流水线重叠
4. 实现预测性重叠
5. 添加重叠指标收集
6. 使用不同MoE模型运行评估

### 3.4 阶段四实施：模拟器精度提升（后续）

**需修改的文件**：
- `inference_serving/power_model.py` - 通信模型校准
- `inference_serving/trace_generator.py` - 专家延迟校准
- `inference_serving/attn_utils.py` - 注意力预测改进

**步骤**：
1. 搭建真实硬件测量环境（A6000、H100）
2. 测量实际集合通信延迟
3. 与模拟结果对比，识别差距
4. 调整模型参数以最小化误差
5. 使用`evaluation/compare.sh`验证

---

## 4. 评估计划

### 4.1 硬件配置

- **单节点**：A6000 (48GB)、H100 (80GB)
- **多节点**：2节点、4节点配置
- **NPU数量**：1、2、4、8

### 4.2 模型配置

- **Dense模型**：Llama-3.1-8B、Llama-3.1-70B
- **MoE模型**：Mixtral-8x7B、Phi-mini-MoE

### 4.3 工作负载配置

- **数据集**：ShareGPT traces（不同请求速率）
- **批大小**：1、4、8、16、32
- **序列长度**：128、512、1024、4096 tokens

### 4.4 评估指标

- **性能**：TTFT、TPOT、ITL、吞吐量（req/s）
- **通信**：通信延迟占比、重叠比例
- **能耗**：总能耗、每token能耗
- **扩展性**：不同NPU数量下的性能扩展

### 4.5 基线对比

- Ring AllReduce（当前实现）
- 静态批处理（无连续批处理）
- 无前缀缓存
- 无MoE重叠

---

## 5. 发表策略

### 5.1 阶段一-二：系统工具论文

**目标会议**：IISWC、CAL等
**标题**："LLMServingSim 3.0: Enhanced Collective Communication Modeling for LLM Inference Serving"
**重点**：优化技术复现和集合通信算法优化

### 5.2 阶段三-四：体系结构论文

**目标会议**：MICRO、HPCA或ISCA
**标题**："Communication-Optimized LLM Inference: A Study of Collective Algorithms and MoE Overlap Strategies"
**重点**：MoE重叠调度和模拟器精度提升

---

## 6. 风险评估

### 6.1 技术风险

1. **算法实现复杂性**：Tree/Hierarchical AllReduce可能较复杂
   - 缓解措施：从简化模型开始，逐步迭代

2. **重叠策略有效性**：重叠收益可能有限
   - 缓解措施：先profile通信-计算模式

3. **真实硬件测量复杂性**：可能需要特定硬件访问权限
   - 缓解措施：使用云实例（AWS、GCP）进行测量

### 6.2 进度风险

1. **阶段二-三集成**：新算法可能与现有代码冲突
   - 缓解措施：设计清晰的抽象接口

2. **阶段四持续时间**：校准可能比预期更长
   - 缓解措施：使用现有评估数据进行初步验证

---

## 7. 成功标准

### 7.1 阶段一成功标准

- 成功复现所有四种优化技术
- 结果与报告数据的误差在15%以内

### 7.2 阶段二成功标准

- 实现至少3种新通信算法
- 展示最优算法选择带来>10%的性能提升

### 7.3 阶段三成功标准

- 实现至少2种重叠策略
- 展示MoE模型>15%的延迟改善

### 7.4 阶段四成功标准（后续）

- 集合通信模拟精度提升>20%
- MoE专家路由延迟误差<10%

---

## 8. 参考文献

1. LLMServingSim: "A HW/SW Co-Simulation Infrastructure for LLM Inference Serving at Scale" (IISWC'24)
2. vLLM: "Efficient Memory Management for Large Language Model Serving" (SIGMOD'24)
3. SGLang: "Efficient Execution of Large Language Models with Structured Pruning" (OSDI'24)
4. Orca: "A Distributed Serving System for LLMs" (OSDI'23)
5. FlashAttention: "Fast and Memory-Efficient Exact Attention with IO-Awareness" (NeurIPS'22)
6. PagedAttention: "Efficient Memory Management for Large Language Model Serving" (SIGMOD'24)
