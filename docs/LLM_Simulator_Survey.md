# LLM模拟器分类调研报告

**更新时间**: 2025年4月
**调研目的**: 为LLMServingSim后续研究方向提供参考

---

## 一、按用途分类：训练 vs 推理

### 1.1 LLM训练模拟器

| 模拟器 | 研究机构 | 发表场合 | 特点 | 开源状态 |
|--------|----------|----------|------|----------|
| **SimAI** | 阿里云 | NSDI'25 | • 全栈高精度模拟<br>• 支持10,000+ GPU集群<br>• 集成训练框架/内核计算/集合通信库<br>• 统一架构设计与性能调优 | ✅ [github.com/aliyun/SimAI](https://github.com/aliyun/SimAI) |
| **Gem5-Aladdin** | UW-Madison | - | • GPU加速器建模<br>• ISA级精度<br>• 主要面向单卡 | ✅ 开源 |
| **Accel-Sim** | NVIDIA/UT Austin | - | • GPU ISA级模拟<br>• CUDA支持<br>• 不专用于LLM | ✅ 开源 |

### 1.2 LLM推理模拟器

| 模拟器 | 研究机构 | 发表场合 | 特点 | 开源状态 |
|--------|----------|----------|------|----------|
| **LLMServingSim** | KAIST | IISWC'24, ISPASS'26, CAL'25 | • 周期精确级<br>• MoE/PD分离/前缀缓存<br>• 功耗建模<br>• CXL/PIM支持 | ✅ [GitHub](https://github.com/casys-kaist/LLMServingSim) |
| **TokenSim** | Michigan | ATC'23 | • 快速估算<br>• Roofline模型<br>• 批处理优化 | ✅ 开源 |
| **APEX** | SNU | ATC'21 | • 性能建模框架<br>• 多架构支持 | ✅ 开源 |
| **Vidur** | Microsoft | - | • 服务级建模<br>• Azure生产验证<br>• Vidur-AlibabaCloud定制版 | ✅ 开源 |
| **Frontier** | UIUC | OSDI'25 | • P/D分离统一建模<br>• MoE原生支持<br>• 共存/分离架构 | 🔄 预期开源 |
| **SimODP** | CMU | - | • 在线数据并行<br>• 动态批处理 | 研究原型 |

### 1.3 评估/基准测试工具

| 工具 | 公司/机构 | 用途 | 特点 | 开源状态 |
|------|-----------|------|------|----------|
| **BytevalKit-LLM** | ByteDance | - | • 全流程评估框架<br>• 性能测试<br>• 基准集 | ✅ [github.com/bytedance/BytevalKit-LLM](https://github.com/bytedance/BytevalKit-LLM) |
| **AIBrix** | 社区 | ASPLOS'25 Tutorial | • 开源LLM推理平台<br>• 生产级解决方案<br>• 大规模部署支持 | ✅ [aibrix.github.io](https://aibrix.github.io/) |
| **xpu-perf** | ByteDance | - | • XPU性能分析<br>• 异构计算建模 | 内部工具 |

---

## 二、按模拟精度分类

### 2.1 周期精确级 (Cycle-Accurate)

对硬件行为进行细粒度建模，精确到时钟周期。

| 模拟器 | 后端/引擎 | 适用场景 |
|--------|-----------|----------|
| **LLMServingSim** | ASTRA-Sim (analytical/ns-3) | 网络时序敏感场景 |
| **Gem5-Aladdin** | Gem5 | ISA级研究 |
| **Accel-Sim** | GPU ISA | CUDA kernel优化 |

### 2.2 分析模型 (Analytical)

基于数学公式和性能模型进行快速估算。

| 模拟器 | 建模方法 | 精度vs速度 |
|--------|----------|------------|
| **TokenSim** | Roofline模型 | 快速/中等精度 |
| **APEX** | 性能计数器建模 | 中等/中高 |
| **Vidur** | 批处理策略模型 | 中等/中高 |
| **SimAI** | 选择性集成 (框架+内核+通信库) | 高精度/较快 |

### 2.3 混合/层次化 (Hybrid)

结合不同抽象层次。

| 模拟器 | 策略 |
|--------|------|
| **Frontier** | P/D分离关键路径精确，其他分析模型 |
| **SimAI** | 选择性集成关键组件 |

---

## 三、按支持的功能特性分类

### 3.1 前缀缓存 (Prefix Caching)

| 模拟器 | 实现方式 | 缓存层级 |
|--------|----------|----------|
| **LLMServingSim** | RadixAttention (来自SGLang) | NPU/CPU/CXL三级 |
| **vLLM** | PagedAttention | NPU/NVM两级 |
| **SGLang** | RadixAttention原生 | 自动前缀匹配 |
| **Frontier** | 支持前缀共享 | 内存共享 |
| **TokenSim** | ❌ 不支持 | - |
| **Vidur** | ❌ 不支持 | - |

### 3.2 MoE (Mixture of Experts)

| 模拟器 | 专家路由 | 专家并行 | 负载均衡 |
|--------|----------|----------|----------|
| **LLMServingSim** | RR/RAND/CUSTOM | ✅ ALLTOALL建模 | ✅ FAST策略 |
| **Frontier** | ✅ 原生支持 | ✅ | ✅ |
| **SimAI** | ✅ (训练场景) | ✅ | ✅ |
| **TokenSim** | ❌ | ❌ | ❌ |
| **Vidur** | ❌ | ❌ | ❌ |

### 3.3 P/D分离 (Prefill-Decode Disaggregation)

| 模拟器 | 实现方式 | KV传输 | 缓存一致性 |
|--------|----------|--------|------------|
| **LLMServingSim** | 独立Prefill/Decode实例 | ✅ | ❌ |
| **Frontier** | 共存/分离统一建模 | ✅ Shared Memory | ✅ |
| **Orca** (实际系统) | 分离部署 | ✅ | ✅ |
| **SimAI** | 训练场景的数据并行 | - | - |
| **TokenSim** | ❌ | ❌ | ❌ |

### 3.4 集合通信 (Collective Communication)

| 模拟器 | ALLREDUCE | ALLTOALL | 拓扑支持 |
|--------|-----------|----------|----------|
| **LLMServingSim** | ✅ Ring算法 | ✅ MoE路由 | ❌ 可扩展 |
| **ASTRA-Sim** (后端) | ✅ 解析网络 | ✅ | ✅ (含ns-3) |
| **Mago** | ✅ | ✅ | ✅ 多拓扑 |
| **SimAI** | ✅ 精确建模 | ✅ | ✅ 万卡集群 |
| **TokenSim** | ❌ | ❌ | ❌ |

### 3.5 内存层次 (Memory Hierarchy)

| 模拟器 | NPU | CPU | CXL | PIM | NVMe |
|--------|-----|-----|-----|-----|------|
| **LLMServingSim** | ✅ | ✅ | ✅ | ✅ | ❌ |
| **Frontier** | ✅ | ✅ | ❌ | ❌ | ✅ |
| **TokenSim** | ✅ | ✅ | ❌ | ❌ | ❌ |
| **Vidur** | ✅ | ✅ | ❌ | ❌ | ❌ |
| **SimAI** | ✅ HBM | ✅ | ❌ | ❌ | ✅ (训练检查点) |

---

## 四、按研究机构/公司分类

### 4.1 学术界

| 机构 | 模拟器 | 核心贡献 |
|------|--------|----------|
| **KAIST** | LLMServingSim | 推理服务周期精确模拟 |
| **UIUC** | Frontier | P/D分离统一建模 |
| **Michigan** | TokenSim | 快速性能估算 |
| **SNU** | APEX | 性能建模框架 |
| **CMU** | SimODP | 在线数据并行 |

### 4.2 工业界

| 公司 | 模拟器/工具 | 应用场景 |
|------|-------------|----------|
| **阿里云** | SimAI | 万卡集群训练优化 |
| **Microsoft** | Vidur | Azure推理服务优化 |
| **ByteDance** | BytevalKit-LLM, xpu-perf | 性能评估+异构计算 |
| **NVIDIA** | Accel-Sim, TensorRT-LLM | GPU优化 |
| **vLLM团队** | vLLM | 实际部署+调优 |

---

## 五、性能对比 (参考evaluation/figure_8)

归一化到vLLM的准确度对比：

| 场景 | TokenSim | Vidur | APEX | LLMServingSim |
|------|----------|-------|------|---------------|
| **TPS** | 0.75× | 0.95× | 1.02× | **1.00×** |
| **TTFT** | 3.33× | 1.18× | 0.74× | **1.00×** |
| **TPOT** | 6.73× | 1.11× | 0.99× | **1.00×** |

**关键发现**：
- LLMServingSim在准确度上最接近真实系统(vLLM)
- TokenSim牺牲精度换取速度
- APEX在某些场景过度估计性能

---

## 六、技术趋势与研究空白

### 6.1 当前热点 (2024-2025)

1. **P/D分离优化** - Frontier/Orca引领
2. **MoE推理模拟** - LLMServingSim/Frontier支持
3. **大规模训练模拟** - SimAI填补空白
4. **能效建模** - 碳感知、绿色计算
5. **异构计算** - CPU+NPU+PIM+TPU

### 6.2 研究空白点

#### 网络与通信
- ❌ 光互联低延迟特性建模
- ❌ CXL 3.0内存一致性协议
- ❌ Tree/Hierarchical AllReduce优化
- ❌ 通信-计算重叠优化
- ❌ 拓扑感知专家放置

#### 内存与缓存
- ❌ NVMe层KV持久化
- ❌ 非易失性内存作为KV缓存层
- ❌ 跨实例KV Cache一致性协议
- ❌ 硬件加速的KV压缩/稀疏化

#### 新兴技术
- ❌ 多模态模型(VL/Audio)推理模拟
- ❌ 超长上下文(1M+ tokens)的KV管理
- ❌ 稀疏MoE的动态专家选择
- ❌ 模型压缩/量化的性能影响

---

## 七、GitHub资源汇总

### 开源模拟器

| 项目 | Stars | 链接 |
|------|-------|------|
| **LLMServingSim** | - | [github.com/casys-kaist/LLMServingSim](https://github.com/casys-kaist/LLMServingSim) |
| **SimAI** | - | [github.com/aliyun/SimAI](https://github.com/aliyun/SimAI) |
| **BytevalKit-LLM** | - | [github.com/bytedance/BytevalKit-LLM](https://github.com/bytedance/BytevalKit-LLM) |
| **TokenSim** | - | 待补充 |
| **APEX** | - | 待补充 |
| **AIBrix** | - | [aibrix.github.io](https://aibrix.github.io/) |

---

## 八、总结：LLMServingSim的定位与优势

### 8.1 独特定位

| 维度 | LLMServingSim | 竞争对手对比 |
|------|---------------|--------------|
| **精度** | 周期精确 | TokenSim快但不精确 |
| **功能** | 集合通信+功耗+PIM | Vidur无通信/功耗 |
| **MoE** | 完整支持 | 大多数推理模拟器不支持 |
| **网络** | ns-3精确后端 | 分析模型忽略网络细节 |

### 8.2 相比阿里SimAI

| 对比项 | LLMServingSim | SimAI |
|--------|---------------|-------|
| **用途** | 推理服务 | 训练 |
| **规模** | 中小集群 | 万卡集群 |
| **精度** | 周期精确 | 选择性集成高精度 |
| **关注点** | 时序/功耗/通信 | 训练收敛/可扩展性 |

### 8.3 潜在改进方向

1. **仿真速度** - 并行化trace生成、分层仿真
2. **功能增强** - 新型集合通信、NVMe持久化
3. **易用性** - Web UI、自动化profiling、配置模板

---

**Sources**:
- [SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale LLM Training (NSDI'25)](https://github.com/aliyun/SimAI)
- [AIBrix: An Open Source Large-Scale LLM Inference Solution (ASPLOS'25 Tutorial)](https://aibrix.github.io/community/)
- [A Survey on Efficient Inference for Large Language Models (arXiv:2404.14294)](https://arxiv.org/abs/2404.14294)
- [AtLarge Research: On Simulating LLM Ecosystems](https://github.com/atlarge-research/On-Simulating-LLM-Ecosystems-under-Inference)

---

## 二、按模拟目标分类

### 2.1 性能预测导向

目标是准确预测TTFT、TPOT、吞吐量等性能指标。

| 模拟器 | 核心能力 | 典型应用 |
|--------|----------|----------|
| **TokenSim** | • Token级延迟预测<br>• Roofline模型 | • 服务配置优化<br>• 自动伸缩策略 |
| **Vidur** | • 批处理优化<br>• 请求调度模拟 | • 服务容量规划<br>• SLO保障 |
| **LLMServingSim** | • 周期精确时序<br>• 集合通信建模 | • 架构设计验证<br>• 新硬件评估 |

### 2.2 系统设计导向

目标是评估不同系统架构设计的性能影响。

| 模拟器 | 支持的架构特性 |
|--------|----------------|
| **LLMServingSim** | • P/D分离<br>• MoE专家并行<br>• CXL内存扩展<br>• PIM卸载 |
| **Frontier** | • 共存/分离架构<br>• MoE推理<br>• 内存共享 |
| **APEX** | • 多GPU配置<br>• 异构计算 |

### 2.3 能效/功耗导向

目标是建模能耗、评估能效优化策略。

| 模拟器 | 功耗建模能力 |
|--------|--------------|
| **LLMServingSim** | • NPU/CPU/DRAM/Link/NIC/Storage组件级功耗<br>• Standby状态建模<br>• 能耗时间序列 |
| **PowerInfer** | • GPU功耗预测<br>• 动态电压频率调节 |
| **CarbonSim** | • 碳足迹建模<br>• 可再生能源感知 |

---

## 三、按支持的功能特性分类

### 3.1 前缀缓存 (Prefix Caching)

| 模拟器 | 实现方式 | 复杂度 |
|--------|----------|--------|
| **LLMServingSim** | RadixAttention树 (来自SGLang)<br>• 三级缓存(NPU/CPU/CXL)<br>• 块级粒度 | 高 |
| **vLLM** | PagedAttention<br>• 块级管理<br>• 二级缓存 | 中 |
| **SGLang** | RadixAttention原生实现<br>• 自动前缀匹配 | 高 |
| **TokenSim** | 不支持 | - |
| **Vidur** | 不支持 | - |

### 3.2 MoE (Mixture of Experts)

| 模拟器 | 专家路由 | 专家并行 | 负载均衡 |
|--------|----------|----------|----------|
| **LLMServingSim** | ✅ RR/RAND/CUSTOM<br>• 每层token级路由 | ✅ 支持跨NPU分布<br>• ALLTOALL建模 | ✅ FAST策略 |
| **Frontier** | ✅ 原生支持 | ✅ | ✅ |
| **TokenSim** | ❌ | ❌ | ❌ |
| **Vidur** | ❌ | ❌ | ❌ |

### 3.3 P/D分离 (Prefill-Decode Disaggregation)

| 模拟器 | 实现方式 | 请求转移 | 缓存一致性 |
|--------|----------|----------|------------|
| **LLMServingSim** | ✅ 独立Prefill/Decode实例<br>• Router.transfer_prefill_request() | ✅ KV Cache传输 | ❌ 不支持 |
| **Frontier** | ✅ 共存/分离统一建模<br>• Shared Memory | ✅ | ✅ |
| **Orca** | 实际系统 | ✅ | ✅ |
| **TokenSim** | ❌ | ❌ | ❌ |

### 3.4 集合通信 (Collective Communication)

| 模拟器 | ALLREDUCE | ALLTOALL | 自定义拓扑 |
|--------|-----------|----------|------------|
| **LLMServingSim** | ✅ Ring算法<br>• TP并行同步<br>• 功耗建模 | ✅ MoE专家路由 | ❌ 可扩展 |
| **ASTRA-Sim** | ✅ 解析网络<br>• ns-3后端 | ✅ | ✅ |
| **Mago** | ✅ | ✅ | ✅ 多拓扑 |
| **TokenSim** | ❌ | ❌ | ❌ |

### 3.5 内存层次 (Memory Hierarchy)

| 模拟器 | NPU | CPU | CXL | PIM | NVMe |
|--------|-----|-----|-----|-----|------|
| **LLMServingSim** | ✅ | ✅ | ✅ | ✅ | ❌ |
| **Frontier** | ✅ | ✅ | ❌ | ❌ | ✅ |
| **TokenSim** | ✅ | ✅ | ❌ | ❌ | ❌ |
| **Vidur** | ✅ | ✅ | ❌ | ❌ | ❌ |

---

## 四、按应用场景分类

### 4.1 学术研究工具

主要用于论文实验、架构探索。

| 模拟器 | 发表场合 | 开源状态 |
|--------|----------|----------|
| **LLMServingSim** | IISWC'24, ISPASS'26, CAL'25 | ✅ GitHub开源 |
| **TokenSim** | ATC'23 | ✅ GitHub开源 |
| **APEX** | ATC'21 | ✅ GitHub开源 |
| **Frontier** | OSDI'25 | 🔄 预期开源 |

### 4.2 工业界工具

主要用于生产环境优化、容量规划。

| 工具 | 公司 | 用途 |
|------|------|------|
| **Vidur** | Microsoft | Azure服务优化 |
| **vLLM** | vLLM团队 | 实际部署+配置调优 |
| **TensorRT-LLM** | NVIDIA | GPU优化 |

---

## 五、性能对比 (参考evaluation/figure_8)

归一化到vLLM的准确度对比：

| 场景 | TokenSim | Vidur | APEX | LLMServingSim |
|------|----------|-------|------|---------------|
| **TPS** | 0.75× | 0.95× | 1.02× | **1.00×** |
| **TTFT** | 3.33× | 1.18× | 0.74× | **1.00×** |
| **TPOT** | 6.73× | 1.11× | 0.99× | **1.00×** |

仿真速度对比（越低越好）：

| 场景 | TokenSim | Vidur | APEX | LLMServingSim |
|------|----------|-------|------|---------------|
| Single Dense | 快 | 中 | 中 | 慢(周期精确) |
| Multi Dense | - | - | - | - |
| PDD | - | - | - | - |

**关键发现**：
- LLMServingSim在准确度上最接近真实系统(vLLM)
- TokenSim牺牲精度换取速度
- LLMServingSim的仿真时间较长，但提供了详细的硬件时序信息

---

## 六、技术趋势与空白点

### 6.1 当前热点

1. **MoE推理模拟** - Frontier、LLMServingSim支持
2. **P/D分离优化** - 实际系统(Orca)与模拟器同步发展
3. **能效建模** - 碳感知、绿色计算需求
4. **异构计算** - CPU+NPU+PIM协同

### 6.2 研究空白

1. **新型互连模拟**
   - 光互联低延迟特性
   - CXL 3.0内存一致性
   - NVLink替代方案

2. **集合通信优化**
   - Tree/Hierarchical AllReduce
   - 通信-计算重叠
   - 拓扑感知路由

3. **多模态模型**
   - VL/Language-Audio模型
   - 异构数据流建模

4. **超长上下文**
   - 1M+ tokens的KV管理
   - 分片注意力机制

---

## 七、推荐阅读

### 经典论文
1. **Orca**: "Orca: A Distributed Serving System for LLMs" (OSDI'23)
2. **vLLM**: "Efficient Memory Management for Large Language Model Serving" (SIGMOD'24)
3. **SGLang**: "SGLang: Efficient Execution of Large Language Models with Structured Pruning" (OSDI'24)

### 模拟器论文
1. **LLMServingSim**: "A HW/SW Co-Simulation Infrastructure for LLM Inference Serving at Scale" (IISWC'24)
2. **TokenSim**: "TokenSim: Efficient and Representative LLM Inference Simulation" (ATC'23)
3. **Frontier**: 待更新 (OSDI'25)

---

## 八、总结与建议

### 8.1 LLMServingSim的优势

| 维度 | 优势 |
|------|------|
| **精确度** | 周期精确，最接近真实系统 |
| **功能覆盖** | 集合通信/MoE/PD分离/前缀缓存/功耗 |
| **可扩展性** | 模块化设计，易于添加新硬件 |
| **学术认可** | 发表在多个顶会 |

### 8.2 潜在改进方向

1. **仿真速度优化**
   - 并行化trace生成
   - 缓存性能模型查询
   - 分层仿真(关键路径精确，其他分析模型)

2. **功能增强**
   - NVMe层KV持久化
   - 新型集合通信算法
   - 动态拓扑重配置

3. **易用性提升**
   - Web UI配置界面
   - 自动化硬件profiling工具
   - 预置配置模板库

---

**Sources**:
- [A Survey on Efficient Inference for Large Language Models (arXiv:2404.14294)](https://arxiv.org/abs/2404.14294)
- [Simulation Agent: Integrating Simulation and LLMs (arXiv:2505.13761)](https://arxiv.org/html/2505.13761v1)
- [LLM-based Simulation Framework (Emergent Mind)](https://www.emergentmind.com/topics/llm-based-simulation-framework)
- [AtLarge Research Project (GitHub)](https://github.com/atlarge-research/On-Simulating-LLM-Ecosystems-under-Inference)
