# LLMServingSim 2.0 代码框架与架构文档

**版本**: 2.0  
**更新时间**: 2025年4月  
**代码规模**: ~6929行Python核心代码  
**许可证**: Apache 2.0 (部分代码来自SGLang)

---

## 目录

1. [整体架构](#一整体架构)
2. [模块依赖关系](#二模块依赖关系)
3. [核心模块详解](#三核心模块详解)
4. [数据流与控制流](#四数据流与控制流)
5. [配置文件系统](#五配置文件系统)
6. [扩展接口](#六扩展接口)
7. [代码规范与约定](#七代码规范与约定)

---

## 一、整体架构

### 1.1 系统分层

```
┌─────────────────────────────────────────────────────────────┐
│                         main.py                             │
│                    (仿真入口与控制)                          │
└──────────────────────────┬──────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│    Router     │  │   Scheduler   │  │  Controller    │
│  (请求路由)    │  │  (批处理调度)  │  │ (ASTRA-Sim IPC)│
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        │                  │                  │
        ▼                  ▼                  ▼
┌───────────────────────────────────────────────────────────┐
│                      核心功能层                            │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │TraceGen  │ │ MemModel │ │RadixTree │ │PowerModel│  │
│  │性能追踪   │ │ 内存管理  │ │前缀缓存  │ │ 功耗建模  │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐                 │
│  │GateFunc  │ │ PIMModel │ │ConfigBldr│                 │
│  │专家路由   │ │ PIM设备   │ │ 配置构建  │                 │
│  └──────────┘ └──────────┘ └──────────┘                 │
└──────────────────────────┬────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│ GraphGenerator│  │   Utils       │  │    Logger     │
│ (Chakra图生成) │  │  (工具函数)    │  │   (日志系统)  │
└───────────────┘  └───────────────┘  └───────────────┘
                           │
                           ▼
              ┌────────────────────────────────┐
              │      ASTRA-Sim Backend         │
              │   (网络+时序模拟引擎)          │
              └────────────────────────────────┘
```

### 1.2 文件组织

```
LLMServingSim/
├── main.py                          # 仿真入口
├── compile.sh                       # 构建脚本
├── docker.sh                        # Docker环境
├── run.sh                           # 示例脚本
├── inference_serving/              # 核心模拟逻辑
│   ├── __init__.py
│   ├── request.py                  # Request/Batch数据类
│   ├── scheduler.py                # 调度器(批处理)
│   ├── router.py                   # 请求路由器
│   ├── controller.py               # ASTRA-Sim进程控制
│   ├── memory_model.py             # 内存模型(三层内存)
│   ├── trace_generator.py          # 性能追踪生成器
│   ├── graph_generator.py          # Chakra图生成器
│   ├── power_model.py               # 功耗模型
│   ├── gate_function.py            # MoE专家路由
│   ├── radix_tree.py               # RadixAttention前缀缓存
│   ├── pim_model.py                # PIM设备建模
│   ├── config_builder.py           # 配置文件构建
│   ├── utils.py                     # 工具函数
│   ├── attn_utils.py               # 注意力特征工程
│   └── logger.py                   # 日志系统
├── model_config/                   # 模型配置文件
│   ├── meta-llama/
│   │   ├── Llama-3.1-8B.json
│   │   └── Llama-3.1-70B.json
│   ├── microsoft/
│   │   └── Phi-mini-MoE-instruct.json
│   └── mistralai/
│       └── Mixtral-8x7B-v0.1.json
├── cluster_config/                # 集群配置文件
│   ├── single_node_single_instance.json
│   ├── single_node_multi_instance.json
│   ├── single_node_pd_instance.json
│   └── ...
├── dataset/                       # 数据集
│   ├── example_trace.jsonl
│   └── sharegpt_parser.py
├── pim_config/                    # PIM设备配置
│   ├── LPDDR4X_2GB_4266_pim.ini
│   └── ...
└── astra-sim/                     # ASTRA-Sim后端
```

---

## 二、模块依赖关系

### 2.1 依赖图

```
main.py
  ├── scheduler.py ──┬──> request.py
  ├── router.py ─────┼──> request.py
  ├── controller.py  │
  ├── memory_model.py │
  ├── trace_generator.py ├──> request.py
  ├── graph_generator.py │
  ├── power_model.py
  ├── config_builder.py
  ├── gate_function.py
  ├── pim_model.py
  ├── utils.py
  └── logger.py

memory_model.py ──> radix_tree.py
trace_generator.py ──> memory_model.py, gate_function.py, pim_model.py
```

### 2.2 模块职责表

| 模块 | 职责 | 输入 | 输出 |
|------|------|------|------|
| `main.py` | 仿真主循环控制 | args | 统计结果 |
| `router.py` | 请求分发 | dataset | scheduler.add_request() |
| `scheduler.py` | 批处理调度 | request队列 | Batch |
| `controller.py` | ASTRA-Sim IPC | workload路径 | cycle计数 |
| `trace_generator.py` | 生成执行trace | Batch+perf_db | .txt trace |
| `graph_generator.py` | 转换trace到图 | .txt trace | Chakra图 |
| `memory_model.py` | 内存管理 | allocate/free请求 | 内存状态 |
| `radix_tree.py` | 前缀缓存 | token序列 | 命中统计 |
| `power_model.py` | 功耗计算 | 操作类型 | 能耗值 |
| `gate_function.py` | 专家路由 | token数 | 专家分配 |
| `pim_model.py` | PIM延迟 | seq_len | 延迟ns |
| `config_builder.py` | 配置解析 | JSON | ASTRA-Sim配置 |

---

## 三、核心模块详解

### 3.1 request.py - 请求数据结构

**核心类**:

```python
class Request:
    """单个推理请求"""
    - id: 请求ID
    - input, output: 输入/输出token数
    - arrival: 到达时间(ns)
    - is_init: 是否为prefill阶段
    - ttft, tpot, itl: 性能指标
    - input_hash_ids: 前缀缓存hash
    - prefix_cache_hit: 缓存命中统计
    - evict: KV驱逐标记

class Batch:
    """调度批次"""
    - batch_id: 批次ID
    - total_len: 总token数
    - kv_len: KV cache长度
    - hit_len: 命中长度
    - kv_size, evict, load: 内存操作
    - q_list, k_list: 注意力特征
    - num_prefill, num_decode: P/D统计
```

**关键方法**:
- `add_latency(end_time)`: 计算延迟
- `add_itl(current)`: 记录token间延迟
- `set_ttft(current)`: 记录首token时间

---

### 3.2 scheduler.py - 调度器

**核心类**:

```python
class Scheduler:
    """Per-instance请求调度器"""
    
    def __init__(self, model, node_id, instance_id, 
                 max_batch, max_num_batched_tokens,
                 npu_num, npu_group, npu_mem, cpu_mem,
                 pd_type, fp, block_size, ...):
        # 调度约束
        self.max_batch = max_batch
        self.max_num_batched_tokens = max_num_batched_tokens
        
        # 请求队列
        self.request = []   # 等待队列
        self.inflight = []  # 执行中批次
        self.done = []      # 完成请求
        
        # 内存模型
        self.memory = MemoryModel(...)
        
        # 前缀缓存
        self.enable_prefix_caching = ...
        self.enable_prefix_sharing = ...
```

**调度流程**:

```
schedule(current, sys, batch_id):
    1. 检查arrival ≤ current的请求
    2. 应用max_batch限制
    3. 检查inflight ≤ npu_group
    4. 计算KV大小并检查NPU内存
    5. 内存不足时驱逐请求(evict)
    6. 检查max_num_batched_tokens
    7. 返回Batch或None
```

**关键方法**:
- `schedule_base()`: 基础调度
- `schedule_with_prefix()`: 前缀缓存调度
- `add_request()`: 添加新请求
- `add_done()`: 标记完成请求

---

### 3.3 router.py - 请求路由器

**核心类**:

```python
class Router:
    """跨实例请求路由"""
    
    def __init__(self, num_instances, schedulers, 
                 req_num, routing_policy="RR"):
        self.prefill_schedulers = [...]  # Prefill实例列表
        self.decode_schedulers = [...]   # Decode实例列表
        
        # 路由策略
        if routing_policy == "RR":
            self.routing_fn = self._rr_routing
        elif routing_policy == "RAND":
            self.routing_fn = self._rand_routing
        elif routing_policy == "CUSTOM":
            self.routing_fn = self._custom_routing_policy
```

**关键方法**:
- `_rr_routing()`: 轮询路由
- `_rand_routing()`: 随机路由
- `transfer_prefill_request()`: P/D请求转移
- `generate()`: 从dataset加载请求

---

### 3.4 controller.py - ASTRA-Sim进程控制器

**核心类**:

```python
class Controller:
    """ASTRA-Sim子进程通信管理"""
    
    def __init__(self, total_num):
        self.end_dict = {i: -1 for i in range(total_num)}
```

**IPC协议**:

```
stdin → workload图路径
stdout ← "sys[N] iteration I finished, C cycles, exposed_comm E cycles."
```

**关键方法**:
- `read_wait(p)`: 等待ASTRA-Sim就绪
- `write_flush(p, input)`: 发送workload路径
- `parse_output(output)`: 解析完成消息

---

### 3.5 memory_model.py - 内存模型

**核心类**:

```python
class Device(Enum):
    NPU = 1   # 本地高速
    CPU = 2   # 节点内共享
    CXL = 3   # 集群共享

class MemoryModel:
    """三层内存层次管理"""
    
    def __init__(self, model, instance_id, node_id,
                 npu_num, npu_group, npu_mem, cpu_mem,
                 block_size, fp, enable_prefix_caching, ...):
        # 权重内存
        self.weight = self.get_weight()
        self.npu_used = self.weight
        
        # 前缀缓存
        if enable_prefix_caching:
            self.npu_prefix_cache = RadixCache(...)
            self.second_tier_prefix_cache = RadixCache(...)
```

**内存操作API**:

```python
# 分配/释放
allocate(size, device)
free(size, device)

# 容量检查
is_avail(size, device)
get_free(device)

# KV Cache计算
get_block_kv(requests, num_reqs)
get_evict_kv(request)

# 前缀缓存
lookup_prefix(input_hash_ids)
insert_prefix(input_hash_ids, output_hash_ids)
evict_prefix(size)
```

---

### 3.6 trace_generator.py - 性能追踪生成器

**核心函数**:

```python
def generate_trace(batch, hardware, npu_num, npu_group, pd_type,
                     node_id, instance_id, max_num_batched_tokens,
                     placement, block_mode_on, expert_routing_policy,
                     enable_prefix_caching, enable_attn_offloading,
                     power_model, pim_model, enable_attn_prediction,
                     enable_sub_batch_interleaving, fp):
    """生成Chakra格式的执行trace"""
```

**生成流程**:

```
1. 加载性能数据库
   ├── layers.csv: 每层计算延迟
   └── attention.csv: 注意力延迟

2. 逐层生成trace块
   ├── Dense模型:
   │   ├── attn(qkv_proj + attn + o_proj)
   │   │   ├── ALLREDUCE同步(o_proj)
   │   └── ffn(gate_proj + up_proj + down_proj)
   │       └── ALLREDUCE同步(down_proj)
   │
   └── MoE模型:
       ├── gate + ALLTOALL
       ├── expert(w1+w2+w3) × npu_num
       └── ALLTOALL回收

3. 插入内存操作
   ├── kv_load: 从CPU/CXL加载
   └── kv_evict: 驱逐到CPU

4. PIM注意力卸载(可选)
   └── 子批交错: prefill || decode并行

5. 输出.trace文件
```

**Trace格式**:

```
layer_name latency(ns) src datasize src_unit \
dst datasize dst_unit comm_type comm_size comm_category
q_proj      5000       LOCAL 1024   LOCAL    \
4096   LOCAL  NONE    0       NONE
attn        8000       LOCAL 1024   LOCAL    \
1024   LOCAL  ALLREDUCE 4096    NONE
o_proj      3000       LOCAL 4096   REMOTE:0 1024   LOCAL  NONE    0       NONE
kv_load     0          LOCAL 0      CPU      8192   NONE   NONE    0       NONE
```

---

### 3.7 graph_generator.py - Chakra图生成器

**核心函数**:

```python
def generate_graph(batch, hardware, npu_num, node_id=0, 
                     instance_id=0, npu_offset=0, 
                     enable_local_offloading=False, event=False):
    """调用chakra.converter转换trace到workload图"""
```

**调用流程**:

```
1. 切换到chakra目录
2. 构造converter命令
   python -m chakra.src.converter.converter LLM \
       --input inputs/trace/{hardware}/{model}/instance{instance_id}_batch{batch_id}.txt \
       --output inputs/workload/{file_name}/llm \
       --num-npus {npu_num} \
       --npu-offset {npu_offset}
3. 执行转换
4. 返回原目录
```

---

### 3.8 power_model.py - 功耗模型

**核心类**:

```python
class PowerModel:
    """组件级功耗建模"""
    
    def __init__(self, power_configs):
        self.base_powers = [...]      # 基础功耗
        self.net_energies = [...]      # 累计能耗
        self.power_time_series = []  # 时间序列
```

**功耗计算API**:

```python
# NPU功耗
add_npu_active_energy_consumption(hardware, node_id, latency_ns, npu_nums)
add_npu_standby_energy_consumption(hardware, node_id, current, last_end, last_calc)

# DRAM功耗
add_dram_energy_consumption(node_id, data_size_bytes)

# PIM功耗
add_pim_active_energy_consumption(node_id, latency_ns)

# 互联功耗
add_link_energy_consumption(node_id, data_size_bytes)

# 查询
get_current_power(current_ns)
get_final_energy(total_ns)
```

**功耗模型公式**:

```
NPU Active Energy = (active_power - idle_power) × latency
NPU Standby Energy = (standby_power - idle_power) × min(duration, standby_duration)
DRAM Energy = energy_per_bit × data_size_bits
```

---

### 3.9 gate_function.py - MoE专家路由

**核心类**:

```python
class GateRouter:
    """MoE专家路由器"""
    
    def __init__(self, node_id, instance_id, num_local_experts,
                 num_experts_per_tok=1, routing_policy="RR"):
        self.E = int(num_local_experts)      # 专家总数
        self.k = max(1, min(int(num_experts_per_tok), self.E))
        
        # 路由策略
        if routing_policy == "RR":
            self.routing_fn = self._rr_routing
        elif routing_policy == "RAND" or "FAST":
            self.routing_fn = self._rand_routing
        elif routing_policy == "CUSTOM":
            self.routing_fn = self._custom_gate_function
```

**路由算法**:

```python
def _rr_routing(self, token_idx, E, k):
    """轮询: base = token_idx % E"""
    base = token_idx % E
    return [(base + o) % E for o in range(k)]

def _rand_routing(self, token_idx, E, k):
    """随机: 从E个专家中选k个"""
    return self.rnd.sample(range(E), k)

def route(self, layer_num, batch_id, total_len):
    """返回每个专家分配的token数"""
    counts = [0] * self.E
    for t in range(int(total_len)):
        exps = self.routing_fn(t, self.E, self.k)
        for e in exps:
            counts[e] += 1
    return counts
```

---

### 3.10 radix_tree.py - 前缀缓存

**核心类**:

```python
class MatchResult(NamedTuple):
    """前缀匹配结果"""
    last_device_node: TreeNode  # 最深匹配节点
    hit_length: int            # 命中token数

class TreeNode:
    """Radix树节点"""
    children: dict               # 子节点映射
    parent: TreeNode
    hash_value: List[str]       # 页面hash
    hit_count: int
    lock_ref: int               # 防驱逐锁

class RadixCache:
    """RadixAttention前缀缓存"""
    
    def __init__(self, node_id, device, page_size, capacity, kv_size):
        self.page_size = page_size          # 块大小(16)
        self.capacity = capacity            # 容量
        self.kv_size = kv_size              # 单token KV大小
```

**缓存操作API**:

```python
# 查找匹配
def match(self, key: List[int]) -> MatchResult:
    """查找最长公共前缀"""
    
# 插入
def insert(self, key: List[int], value=None):
    """插入token序列"""
    
# 查找/插入(合并操作)
def lookup_or_insert(self, key: List[int]):
    """查找并插入未命中部分"""

# 块级操作
def allocate_block(size: int) -> List[int]:
    """分配缓存块"""
```

---

### 3.11 pim_model.py - PIM设备建模

**核心类**:

```python
class PIMModel:
    """PIM(Processing-In-Memory)延迟建模"""
    
    def __init__(self, node_id, mem_size, pim_config_path):
        self.spec_name = ...     # PIM设备规格
        self.init_dram_params()  # DRAM参数
        
    def init_dram_params(self):
        """解析PIM INI配置文件"""
        pim_config = load_flat_config(self.logger, pim_config_path)
        self.ch_bw = ...         # 通道带宽
        self.read_latency = ...  # 读取延迟
        
    def get_pim_latency(self, n_head, kv_head, head_dim, L, channel_split=1):
        """线性估计延迟: latency = slope × L + intercept"""
        return self.estimate_with_linear(n_head, kv_head, head_dim, L, channel_split)
```

**支持的PIM设备**:

| 规格 | slope (ns/token) | intercept (ns) |
|------|-----------------|---------------|
| LPDDR4X_2GB_4266_pim | 432.45 | 33918.17 |
| DDR4_8GB_3200_pim | 333.25 | 30675.27 |
| LPDDR5_2GB_6400_pim | 282.43 | 15996.70 |
| HBM2_1GB_2000_pim | 242.05 | 14513.50 |

---

### 3.12 config_builder.py - 配置构建

**核心函数**:

```python
def build_cluster_config(astra_sim, cluster_config_path, 
                          enable_local_offloading, enable_attn_offloading):
    """解析cluster_config并生成ASTRA-Sim配置"""
    
    # 1. 解析JSON配置
    cluster_config = json.load(open(cluster_config_path))
    
    # 2. 提取网络参数
    link_bw = cluster_config["link_bw"]
    link_latency = cluster_config["link_latency"]
    
    # 3. 解析节点配置
    for node_config in cluster_config["nodes"]:
        cpu_mem = node_config["cpu_mem"]
        instances = node_config["instances"]
        power = node_config.get("power", {})
        
        for instance in instances:
            model_name = instance["model_name"]
            hardware = instance["hardware"]
            npu_mem = instance["npu_mem"]
            pd_type = instance.get("pd_type")
            placement = instance.get("placement", {})
    
    # 4. 生成ASTRA-Sim配置文件
    #    - inputs/network/network.yml
    #    - inputs/system/system.json
    #    - inputs/memory/memory_expansion.json
    
    return cluster_info_dict
```

**cluster_config结构**:

```json
{
  "num_nodes": 2,
  "link_bw": 112,
  "link_latency": 0,
  "nodes": [
    {
      "num_instances": 2,
      "cpu_mem": {"mem_size": 128, "mem_bw": 256, "mem_latency": 0},
      "instances": [
        {
          "model_name": "meta-llama/Llama-3.1-8B",
          "hardware": "A6000",
          "npu_mem": {"mem_size": 40, "mem_bw": 768, "mem_latency": 0},
          "npu_num": 1,
          "npu_group": 1,
          "pd_type": null,
          "placement": {...},  // 可选
          "pim_config": "...", // 可选
          "power": {...}      // 可选
        }
      ],
      "power": {...}  // 可选
    }
  ],
  "cxl_mem": {...}  // 可选
}
```

---

### 3.13 logger.py - 日志系统

**核心类**:

```python
class LLMServingSimFormatter(logging.Formatter):
    """自定义日志格式: [时间] [组件] [node=X,inst=Y] [级别] 消息"""
    
class ComponentLoggerAdapter(logging.LoggerAdapter):
    """注入组件和node/instance信息的LoggerAdapter"""

def configure_logger(level="INFO", log_file=None):
    """配置根日志"""

def get_logger(component=None, node_id=None, instance_id=None):
    """获取带上下文的logger"""
```

**日志示例**:

```
[2025-12-01 14:47:13.208] [Scheduler] [node=0,inst=1] [INFO] iteration 0 finished
[2025-12-01 14:47:13.210] [MemoryModel] [node=0,inst=1] [WARNING] NPU memory 80% used
```

---

## 四、数据流与控制流

### 4.1 仿真主循环 (main.py)

```
┌────────────────────────────────────────────────────────────────┐
│ 1. 初始化阶段                                                  │
│    build_cluster_config() → 提取拓扑/实例/内存配置            │
│    创建Scheduler/Controller/Router/PowerModel实例            │
│    router.generate() → 加载dataset到各Scheduler               │
└───────────────────────────┬────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────┐
│ 2. ASTRA-Sim进程启动                                          │
│    generate_event() → 生成event trace                        │
│    generate_graph(event=True) → 生成event workload            │
│    subprocess.Popen(astra_sim_binary) → 启动后端               │
└───────────────────────────┬────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────┐
│ 3. 主仿真循环 (每个iteration一次)                             │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ controller.read_wait() → 等待ASTRA-Sim完成            │ │
│    │ controller.parse_output() → 提取cycle计数            │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ scheduler.add_done() → 标记完成请求                   │ │
│    │ router.transfer_prefill_request() → P/D请求转移       │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ scheduler.schedule() → 生成新Batch                    │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ generate_trace() → 生成.trace文件                     │ │
│    │   ├── 加载perf_db (layers.csv, attention.csv)        │ │
│    │   ├── 逐层生成compute + comm操作                       │ │
│    │   ├── 插入kv_load/kv_evict                            │ │
│    │   └── 调用power_model.add_*_energy()                  │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ generate_graph() → trace → Chakra图                   │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ controller.write_flush(workload) → 发送workload路径   │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 定期输出吞吐量/内存/功耗统计                          │ │
│    └────────────────────────────────────────────────────────┘ │
└───────────────────────────┬────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────┐
│ 4. 仿真结束                                                    │
│    controller.write_flush("exit") → 通知ASTRA-Sim退出         │
│    收集前缀缓存统计                                              │
│    scheduler.print_result() → 输出每实例统计                 │
│    power_model.print_power_summary() → 输出功耗统计           │
│    scheduler.save_output() → 保存CSV结果                    │
└────────────────────────────────────────────────────────────────┘
```

### 4.2 Batch处理流程

```
┌────────────────────────────────────────────────────────────────┐
│ scheduler.schedule(current, sys, batch_id)                    │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 1. 筛选request: arrival ≤ current                        │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 2. 应用max_batch约束                                      │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 3. 检查inflight ≤ npu_group                               │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 4. 计算KV大小并检查NPU内存                              │ │
│    │    memory.get_block_kv()                               │ │
│    │    memory.is_avail()                                   │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 5. 内存不足时驱逐                                        │ │
│    │    按LRU顺序驱逐decode请求                            │ │
│    │    memory.allocate(CPU), memory.free(NPU)              │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 6. 检查max_num_batched_tokens                            │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 7. 前缀缓存匹配(可选)                                   │ │
│    │    radix_cache.match(input_hash_ids)                   │ │
│    │    radix_cache.lookup_or_insert()                      │ │
│    └────────────────────────────────────────────────────────┘ │
│    ┌────────────────────────────────────────────────────────┐ │
│    │ 8. 返回Batch对象                                          │ │
│    └────────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────┘
```

### 4.3 Trace生成流程

```
_synthesize_trace(batch, hardware, npu_num, npu_group, ...):
    ┌────────────────────────────────────────────────────────┐
    │ 加载性能数据库                                            │
    │ ├── _load_perf_db() → perf_db缓存                       │
    │ └── layers.csv: {layer_name, latency(ns)}                │
    └──────────────────────────┬─────────────────────────────┘
                               │
                               ▼
    ┌────────────────────────────────────────────────────────┐
    │ 逐层生成trace块                                           │
    │ for layer_idx in range(num_hidden_layers):              │
    │   ┌────────────────────────────────────────────────────┐ │
    │   │ Dense模型:                                             │ │
    │   │   qkv_proj → attn → o_proj                          │ │
    │   │   ffn: gate_proj → up_proj → down_proj               │ │
    │   │                                                        │ │
    │   │ MoE模型:                                               │ │
    │   │   gate → expert(w1+w2+w3) × npu_num → post          │ │
    │   └────────────────────────────────────────────────────┘ │
    │   ├── 插入ALLREDUCE/ALLTOALL集合通信                      │
    │   ├── 调用calculate_sizes()计算张量大小                    │
    │   ├── 调用total_ring_data()计算通信流量                    │
    │   └── 调用power_model.add_*_energy()记录功耗              │
    └──────────────────────────┬─────────────────────────────┘
                               │
                               ▼
    ┌────────────────────────────────────────────────────────┐
    │ 插入内存操作                                                │
    │ if load_size > 0:                                        │
    │   append("kv_load ..., LOCAL, 0, CPU, {load_size}")      │
    │ if evict_size > 0:                                       │
    │   append("kv_evict ..., {device}, {evict_size}, CPU")    │
    └──────────────────────────┬─────────────────────────────┘
                               │
                               ▼
    ┌────────────────────────────────────────────────────────┐
    │ 写入.trace文件                                              │
    │ f.writelines(block_res)                                  │
    │ f.flush()                                                 │
    └────────────────────────────────────────────────────────┘
```

---

## 五、配置文件系统

### 5.1 model_config/*.json

**模型配置结构**:

```json
{
  "model_type": "llama",
  "num_hidden_layers": 32,
  "hidden_size": 4096,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "vocab_size": 128256,
  "max_position_embeddings": 131072,
  "num_local_experts": null,  // MoE专用
  "num_experts_per_tok": null
}
```

**支持的模型**:
- `meta-llama/Llama-3.1-8B`
- `meta-llama/Llama-3.1-70B`
- `microsoft/Phi-mini-MoE-instruct`
- `mistralai/Mixtral-8x7B-v0.1`

### 5.2 cluster_config/*.json

**配置层级**:

```
cluster_config/
├── 拓扑层
│   ├── num_nodes
│   ├── link_bw
│   └── link_latency
├── 节点层
│   ├── num_instances
│   ├── cpu_mem (mem_size, mem_bw, mem_latency)
│   └── power (可选)
└── 实例层
    ├── model_name
    ├── hardware (影响perf_db路径)
    ├── npu_mem (mem_size, mem_bw, mem_latency)
    ├── npu_num, npu_group
    ├── pd_type (null/prefill/decode)
    ├── placement (可选: 分层放置规则)
    ├── pim_config (可选: PIM设备路径)
    └── power (可选: 硬件功耗参数)
```

### 5.3 pim_config/*.ini

**PIM设备配置格式**:

```ini
# DRAM基本参数
bankgroups=2
banks_per_group=8
bus_width=64
device_width=16
columns=16384
rows=65536
channel_size=16
data_rate=6400

# 时序参数
CL=36
tCK=0.745

# 功耗参数
idle_power=5000
peak_power=15000
```

---

## 六、扩展接口

### 6.1 自定义请求路由

**文件**: `inference_serving/router.py`

```python
class Router:
    def _custom_routing_policy(self, request_ctr, num_instances):
        """实现自定义路由逻辑"""
        # 示例: 基于负载均衡选择最空闲实例
        min_load = min([len(sched.inflight) for sched in self.schedulers])
        return self.schedulers.index(min_load_scheduler)
```

### 6.2 自定义专家路由

**文件**: `inference_serving/gate_function.py`

```python
class GateRouter:
    def _custom_gate_function(self, token_idx, E, k):
        """实现自定义专家路由逻辑"""
        # 示例: 负载感知路由
        expert_loads = self.get_expert_loads()  # 需要实现
        selected = heapq.nsmallest(k, range(E), 
                                    key=lambda e: expert_loads[e])
        return selected
```

### 6.3 新硬件支持

**步骤**:

1. **运行profiling** (`llm_profile/`):
   ```bash
   cd llm_profile
   ./profile_layers.sh    # 生成perf_models/{hardware}/{model}/tp*/
   ./profile_attn.sh      # 生成attention.csv
   ./build_predictor.sh   # 训练attention predictor
   ```

2. **添加模型配置** (`model_config/`):
   ```json
   {
     "model_type": "new_model",
     "num_hidden_layers": ...,
     "hidden_size": ...
   }
   ```

3. **添加模型代码** (`llm_profile/models/`):
   ```python
   # new_model.py
   def get_layer_info(model, layer_name, hidden_size, num_layers, ...):
       # 返回各层配置
   ```

4. **创建cluster_config**:
   ```json
   {
     "instances": [{
       "model_name": "org/new_model",
       "hardware": "new_hardware",
       ...
     }]
   }
   ```

### 6.4 新集合通信算法

**文件**: `inference_serving/power_model.py`

```python
def total_ring_data(L_bytes: float, N: int, collective: str):
    """计算Ring算法的通信流量"""
    if collective.lower() == "allreduce":
        # 扩展: 支持Tree AllReduce
        return tree_allreduce_data(L_bytes, N)
    elif collective.lower() == "alltoall":
        return (N - 1) * L_bytes / N
    # 添加新算法...
```

---

## 七、代码规范与约定

### 7.1 命名约定

| 类型 | 约定 | 示例 |
|------|------|------|
| 类名 | PascalCase | `Scheduler`, `MemoryModel` |
| 函数名 | snake_case | `get_config()`, `schedule_base()` |
| 常量 | UPPER_SNAKE_CASE | `GB_TO_BYTE`, `FREQ` |
| 私有方法 | 前导下划线 | `_rr_routing()`, `_synthesize_trace()` |

### 7.2 单位约定

| 物理量 | 单位 | 常量 |
|--------|------|------|
| 时间 | ns (纳秒) | `FREQ = 1_000_000_000` (1GHz) |
| 内存 | Byte | `GB_TO_BYTE`, `MB_TO_BYTE` |
| 功耗 | W (瓦特), J (焦耳) | 功率×时间=能耗 |
| 带宽 | GB/s | `mem_bw` |

### 7.3 数据格式约定

**Trace格式**:
```
layer_name latency(ns) src datasize src_unit dst datasize dst_unit comm_type comm_size comm_category
```

**Dataset格式** (.jsonl):
```json
{"input_toks": 128, "output_toks": 512, "arrival_time_ns": 0.0, 
 "input_tok_ids": [1, 2, 3], "output_tok_ids": [4, 5]}
```

### 7.4 日志约定

```python
# 使用上下文logger
self.logger = get_logger(self.__class__, node_id=node_id, instance_id=instance_id)

# 日志级别
logger.debug("详细调试信息")
logger.info("常规信息")
logger.warning("警告信息")
logger.error("错误信息")
```

### 7.5 错误处理约定

```python
# 配置文件错误
raise FileNotFoundError(f"Config file for '{model_name}' not found at {config_path}")

# 内存不足
raise RuntimeError(f"Tried to allocate {size/MB_TO_BYTE:.2f}MB "
                       f"but only {available/MB_TO_BYTE:.2f}MB is available")

# 不支持的功能
raise NotImplementedError(f"Prefix storage type {prefix_storage} is not supported")
```

---

## 八、关键数据结构总览

### 8.1 Request (request.py)

```python
Request:
    输入: [id, model, input, output, arrival, instance_id, 
           input_hash_ids, output_hash_ids]
    状态: arrival → [scheduled] → [inflight] → [done]
    输出: [ttft, tpot, itl, latency, queuing_delay, 
           npu_cache_hit, storage_cache_hit]
```

### 8.2 Batch (request.py)

```python
Batch:
    组成: List[Request]
    属性:
      - total_len: sum(req.input for req in requests if req.is_init) 
               + sum(1 for req in requests if not req.is_init)
      - kv_len: sum(req.input + req.output for req in requests)
      - hit_len: prefix缓存命中token数
      - kv_size: 实际KV cache大小(考虑evict后)
      - evict: 被驱逐的KV大小
      - load: 从二级缓存加载的大小
```

### 8.3 RadixCache (radix_tree.py)

```python
RadixCache:
    结构: RadixTree based on token hash ids
    操作:
      - match(key): 返回最长公共前缀
      - insert(key, value): 插入新token序列
      - allocate_block(size): 分配缓存块
    统计:
      - total_requested_tokens
      - total_hit_tokens
```

---

## 九、性能相关常量

```python
# 时间频率
FREQ = 1000_000_000  # 1 GHz (1e9 Hz)

# 内存单位
GB_TO_BYTE = 1024 * 1024 * 1024
MB_TO_BYTE = 1024 * 1024
KB_TO_BYTE = 1024

# 默认值
DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048
DEFAULT_BLOCK_SIZE = 16
DEFAULT_FP = 16
```

---

## 十、ASTRA-Sim集成

### 10.1 IPC协议

**发送**:
```
stdin → "/path/to/workload/llm"
```

**接收**:
```
stdout → "sys[0] iteration 0 finished, 12345 cycles, exposed_comm 100 cycles."
```

### 10.2 工作负载文件

**路径**: `astra-sim/inputs/workload/{hardware}/{model}/instance{instance_id}_batch{batch_id}/llm`

**格式**: Chakra workload graph (protobuf)

---

## 附录A: 完整类图

```
┌─────────────────────────────────────────────────────────────┐
│                         main.py                                │
└──────────────────────────┬──────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┬──────────────┐
        ▼                  ▼                  ▼              │
┌───────────────┐  ┌───────────────┐  ┌──────────────┐  │
│ Router        │  │ Scheduler    │  │ Controller    │  │
│ ┌───────────┐│  │ ┌───────────┐│  │ ┌───────────┐│  │
│ │_rr_routing││  │ │schedule   ││  │ │read_wait  ││  │
│ │_rand_routing│ │  │ │_with_prefix││  │ │write_flush││  │
│ │CUSTOM     ││  │ │schedule_base││  │ │parse_output││  │
│ └───────────┘│  │ └───────────┘│  │ └───────────┘│  │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘  │
        │                  │                  │          │
        ▼                  ▼                  ▼          │
┌───────────────────────────────────────────────────────┐  │
│              Request + Batch                        │  │
│  ┌─────────────────────────────────────────────────┐ │  │
│  │ id, input, output, arrival, ttft, tpot, itl       │ │  │
│  │ batch_id, total_len, kv_len, hit_len, kv_size     │ │  │
│  └─────────────────────────────────────────────────┘ │  │
└────────────────────────┬────────────────────────────┘  │
                         │                                │
        ┌────────────────┴────────────────┐            │
        ▼                                  ▼            │
┌───────────────┐                 ┌───────────────┐      │
│ MemoryModel  │                 │ RadixCache    │      │
│ ┌───────────┐│                 │ ┌───────────┐│      │
│ │allocate   ││                 │ │match      ││      │
│ │free       ││                 │ │insert     ││      │
│ │is_avail   ││                 │ │lookup_or  ││      │
│ │get_block_kv││                 │ │insert     ││      │
│ └───────────┘│                 │ └───────────┘│      │
└───────────────┘                 └───────────────┘      │
                                                    │
┌───────────────────────────────────────────────────────┘
│
│ Trace Generator
│ ┌─────────────────────────────────────────────────────┐
│ │ _synthesize_trace()                                │
│ │   ├── _load_perf_db()                               │
│ │   ├── for each layer:                                 │
│ │   │   ├── calculate_sizes()                        │
│ │   │   ├── ALLREDUCE/ALLTOALL                        │
│ │   │   └── power_model.add_*_energy()              │
│ │   └── memory operations (kv_load/evict)            │
│ └─────────────────────────────────────────────────────┘
```

---

## 附录B: 文件大小与复杂度

| 文件 | 行数 | 类数 | 函数数 | 复杂度 |
|------|------|------|--------|--------|
| main.py | 546 | 0 | 2 | 高(主循环) |
| scheduler.py | 400+ | 1 | 10+ | 高(调度逻辑) |
| trace_generator.py | 800+ | 0 | 5+ | 极高(核心) |
| memory_model.py | 400+ | 2 | 15+ | 高 |
| radix_tree.py | 600+ | 3 | 20+ | 高 |
| router.py | 93 | 1 | 5 | 低 |
| controller.py | 60 | 1 | 4 | 低 |
| power_model.py | 200+ | 1 | 10+ | 中 |
| gate_function.py | 60 | 1 | 4 | 低 |

---

**文档结束**

**下一步建议**:
1. 基于`trace_generator.py`理解性能建模细节
2. 基于`memory_model.py`理解内存管理策略
3. 基于`radix_tree.py`理解前缀缓存实现
4. 查看`evaluation/`目录了解验证流程
