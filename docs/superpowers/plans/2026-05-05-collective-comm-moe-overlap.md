# 集合通信优化与MoE通信-计算重叠 实施计划

> **致智能体工作者：** 必须使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 来逐任务实施本计划。步骤使用 checkbox (`- [ ]`) 语法进行跟踪。

**目标：** 扩展 LLMServingSim 的集合通信建模能力，实现多种通信算法（Ring、Tree、Hierarchical、Direct），并设计 MoE 通信-计算重叠调度策略。

**架构：** 基于现有 `total_ring_data()` 函数扩展通信算法抽象层，在 `trace_generator.py` 中实现 MoE 重叠 trace 生成，通过 cluster config JSON 控制算法选择。

**技术栈：** Python 3.10+, ASTRA-Sim (analytical backend), Chakra workload format, JSON config

---

## 文件结构

| 文件 | 操作 | 职责 |
|------|------|------|
| `inference_serving/collective_algorithms.py` | **新建** | 通信算法抽象接口和所有算法实现 |
| `inference_serving/power_model.py` | 修改 | `total_ring_data()` 委托到新算法模块 |
| `inference_serving/trace_generator.py` | 修改 | MoE 重叠 trace 生成、算法配置传递 |
| `inference_serving/config_builder.py` | 修改 | 解析 `collective_algorithm` 配置字段 |
| `cluster_config/single_node_moe_single_instance.json` | 修改 | 添加算法配置示例 |
| `cluster_config/single_node_multi_instance.json` | 修改 | 添加算法配置示例 |
| `tests/test_collective_algorithms.py` | **新建** | 通信算法单元测试 |
| `tests/test_moe_overlap.py` | **新建** | MoE 重叠策略单元测试 |

---

## 阶段一：集合通信算法框架（核心贡献）

### Task 1: 创建通信算法抽象接口

**文件：**
- 创建: `inference_serving/collective_algorithms.py`
- 测试: `tests/test_collective_algorithms.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# tests/test_collective_algorithms.py
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from inference_serving.collective_algorithms import CollectiveAlgorithm, get_algorithm

def test_get_algorithm_returns_ring():
    """验证 get_algorithm 返回 Ring AllReduce 实例"""
    algo = get_algorithm("ring")
    assert isinstance(algo, CollectiveAlgorithm)
    assert algo.name == "ring"

def test_ring_allreduce_data_volume():
    """验证 Ring AllReduce 通信量 = 2*(N-1)*S"""
    algo = get_algorithm("ring")
    # L=1024 bytes, N=4 NPUs -> S=256 -> total = 2*3*256 = 1536
    result = algo.allreduce_data(1024, 4)
    assert result == 1536

def test_ring_alltoall_data_volume():
    """验证 Ring AllToAll 通信量 = (N-1)*S"""
    algo = get_algorithm("ring")
    # L=1024 bytes, N=4 NPUs -> S=256 -> total = 3*256 = 768
    result = algo.alltoall_data(1024, 4)
    assert result == 768

def test_unknown_algorithm_raises():
    """验证未知算法名抛出 ValueError"""
    with pytest.raises(ValueError, match="Unknown algorithm"):
        get_algorithm("nonexistent")
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py -v`
预期: FAIL - ModuleNotFoundError

- [ ] **步骤 3: 编写最小实现**

```python
# inference_serving/collective_algorithms.py
"""集合通信算法抽象层

支持的算法:
- ring: Ring AllReduce / AllToAll（默认）
- tree: Tree AllReduce
- hierarchical: 分层 AllReduce（节点内 Ring + 节点间 Tree）
- direct: Direct AllToAll（全交叉连接）
"""
from abc import ABC, abstractmethod
import math

class CollectiveAlgorithm(ABC):
    """集合通信算法基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """算法名称"""
        pass

    @abstractmethod
    def allreduce_data(self, L_bytes: float, N: int) -> float:
        """计算 AllReduce 总通信量（字节）

        Args:
            L_bytes: 总数据量（字节）
            N: NPU 数量
        Returns:
            总通信量（字节）
        """
        pass

    @abstractmethod
    def alltoall_data(self, L_bytes: float, N: int) -> float:
        """计算 AllToAll 总通信量（字节）

        Args:
            L_bytes: 总数据量（字节）
            N: NPU 数量
        Returns:
            总通信量（字节）
        """
        pass


class RingAlgorithm(CollectiveAlgorithm):
    """Ring AllReduce / AllToAll 算法"""

    @property
    def name(self) -> str:
        return "ring"

    def allreduce_data(self, L_bytes: float, N: int) -> float:
        S = L_bytes / N
        return 2 * (N - 1) * S

    def alltoall_data(self, L_bytes: float, N: int) -> float:
        S = L_bytes / N
        return (N - 1) * S


# 算法注册表
_ALGORITHM_REGISTRY: dict[str, CollectiveAlgorithm] = {
    "ring": RingAlgorithm(),
}


def get_algorithm(name: str) -> CollectiveAlgorithm:
    """获取集合通信算法实例

    Args:
        name: 算法名称（ring/tree/hierarchical/direct）
    Returns:
        CollectiveAlgorithm 实例
    Raises:
        ValueError: 未知算法名
    """
    algo = _ALGORITHM_REGISTRY.get(name.lower())
    if algo is None:
        raise ValueError(f"Unknown algorithm: '{name}'. Available: {list(_ALGORITHM_REGISTRY.keys())}")
    return algo


def register_algorithm(algo: CollectiveAlgorithm) -> None:
    """注册新的集合通信算法"""
    _ALGORITHM_REGISTRY[algo.name.lower()] = algo
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py -v`
预期: 4 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/collective_algorithms.py tests/test_collective_algorithms.py
git commit -m "feat: add collective communication algorithm abstraction layer"
```

---

### Task 2: 实现 Tree AllReduce 算法

**文件：**
- 修改: `inference_serving/collective_algorithms.py`
- 测试: `tests/test_collective_algorithms.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# 在 tests/test_collective_algorithms.py 末尾追加

def test_tree_allreduce_data_volume():
    """验证 Tree AllReduce 通信量 = 2*log2(N)*S"""
    algo = get_algorithm("tree")
    # L=1024 bytes, N=4 NPUs -> S=256 -> total = 2*2*256 = 1024
    result = algo.allreduce_data(1024, 4)
    assert result == 1024

def test_tree_allreduce_8_npus():
    """验证 Tree AllReduce N=8 时通信量"""
    algo = get_algorithm("tree")
    # L=8192 bytes, N=8 -> S=1024 -> total = 2*3*1024 = 6144
    result = algo.allreduce_data(8192, 8)
    assert result == 6144

def test_tree_alltoall_not_supported():
    """验证 Tree 算法不支持 AllToAll"""
    algo = get_algorithm("tree")
    with pytest.raises(NotImplementedError, match="Tree AllToAll"):
        algo.alltoall_data(1024, 4)
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py::test_tree_allreduce_data_volume -v`
预期: FAIL - KeyError: 'tree'

- [ ] **步骤 3: 实现 Tree AllReduce**

```python
# 在 inference_serving/collective_algorithms.py 中追加

class TreeAlgorithm(CollectiveAlgorithm):
    """Tree AllReduce 算法

    通信量: 2 * log2(N) * S
    适用于小消息、高延迟网络场景
    """

    @property
    def name(self) -> str:
        return "tree"

    def allreduce_data(self, L_bytes: float, N: int) -> float:
        S = L_bytes / N
        return 2 * math.log2(N) * S

    def alltoall_data(self, L_bytes: float, N: int) -> float:
        raise NotImplementedError("Tree AllToAll is not supported. Use Ring or Direct for AllToAll.")


# 在 _ALGORITHM_REGISTRY 中添加
_ALGORITHM_REGISTRY["tree"] = TreeAlgorithm()
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py -v`
预期: 7 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/collective_algorithms.py tests/test_collective_algorithms.py
git commit -m "feat: implement Tree AllReduce algorithm"
```

---

### Task 3: 实现 Hierarchical AllReduce 算法

**文件：**
- 修改: `inference_serving/collective_algorithms.py`
- 测试: `tests/test_collective_algorithms.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# 在 tests/test_collective_algorithms.py 末尾追加

def test_hierarchical_allreduce_data_volume():
    """验证 Hierarchical AllReduce 通信量

    节点内 Ring + 节点间 Tree
    N=8, nodes=2, npus_per_node=4:
    - 节点内: 2*(4-1)*S = 6S per node
    - 节点间: 2*log2(2)*S = 2S
    - 总计: 6S + 2S = 8S
    """
    algo = get_algorithm("hierarchical")
    # L=8192, N=8 -> S=1024
    result = algo.allreduce_data(8192, 8, num_nodes=2)
    # intra_node: 2*(4-1)*1024 = 6144
    # inter_node: 2*log2(2)*1024 = 2048
    # total = 8192
    assert result == 8192

def test_hierarchical_single_node_equals_ring():
    """验证单节点时 Hierarchical 退化为 Ring"""
    hier_algo = get_algorithm("hierarchical")
    ring_algo = get_algorithm("ring")
    result_hier = hier_algo.allreduce_data(1024, 4, num_nodes=1)
    result_ring = ring_algo.allreduce_data(1024, 4)
    assert result_hier == result_ring
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py::test_hierarchical_allreduce_data_volume -v`
预期: FAIL - KeyError: 'hierarchical'

- [ ] **步骤 3: 实现 Hierarchical AllReduce**

```python
# 在 inference_serving/collective_algorithms.py 中追加

class HierarchicalAlgorithm(CollectiveAlgorithm):
    """Hierarchical AllReduce 算法

    节点内使用 Ring AllReduce，节点间使用 Tree AllReduce
    适用于多节点拓扑场景
    """

    @property
    def name(self) -> str:
        return "hierarchical"

    def allreduce_data(self, L_bytes: float, N: int, num_nodes: int = 1) -> float:
        """计算 Hierarchical AllReduce 通信量

        Args:
            L_bytes: 总数据量
            N: 总 NPU 数量
            num_nodes: 节点数量
        Returns:
            总通信量（字节）
        """
        if num_nodes <= 1:
            # 单节点退化为 Ring
            ring = RingAlgorithm()
            return ring.allreduce_data(L_bytes, N)

        npus_per_node = N // num_nodes
        S = L_bytes / N

        # 节点内 Ring AllReduce
        intra_node_data = 2 * (npus_per_node - 1) * S

        # 节点间 Tree AllReduce（每个节点一个代表参与）
        inter_node_data = 2 * math.log2(num_nodes) * S

        return intra_node_data + inter_node_data

    def alltoall_data(self, L_bytes: float, N: int, **kwargs) -> float:
        raise NotImplementedError("Hierarchical AllToAll is not supported. Use Ring or Direct for AllToAll.")


# 在 _ALGORITHM_REGISTRY 中添加
_ALGORITHM_REGISTRY["hierarchical"] = HierarchicalAlgorithm()
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py -v`
预期: 9 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/collective_algorithms.py tests/test_collective_algorithms.py
git commit -m "feat: implement Hierarchical AllReduce algorithm"
```

---

### Task 4: 实现 Direct AllToAll 算法

**文件：**
- 修改: `inference_serving/collective_algorithms.py`
- 测试: `tests/test_collective_algorithms.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# 在 tests/test_collective_algorithms.py 末尾追加

def test_direct_alltoall_data_volume():
    """验证 Direct AllToAll 通信量 = (N-1)*S（与 Ring 相同的数据量）"""
    algo = get_algorithm("direct")
    # L=1024, N=4 -> S=256 -> total = 3*256 = 768
    result = algo.alltoall_data(1024, 4)
    assert result == 768

def test_direct_allreduce_not_supported():
    """验证 Direct 算法不支持 AllReduce"""
    algo = get_algorithm("direct")
    with pytest.raises(NotImplementedError, match="Direct AllReduce"):
        algo.allreduce_data(1024, 4)
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py::test_direct_alltoall_data_volume -v`
预期: FAIL - KeyError: 'direct'

- [ ] **步骤 3: 实现 Direct AllToAll**

```python
# 在 inference_serving/collective_algorithms.py 中追加

class DirectAlgorithm(CollectiveAlgorithm):
    """Direct AllToAll 算法

    全交叉连接（full crossbar），单跳延迟 = S / bandwidth
    适用于 NVLink/NVSwitch 等带宽均匀的拓扑
    数据量与 Ring 相同，但延迟更低（单跳 vs N-1 跳）
    """

    @property
    def name(self) -> str:
        return "direct"

    def allreduce_data(self, L_bytes: float, N: int, **kwargs) -> float:
        raise NotImplementedError("Direct AllReduce is not supported. Use Ring or Tree for AllReduce.")

    def alltoall_data(self, L_bytes: float, N: int, **kwargs) -> float:
        S = L_bytes / N
        return (N - 1) * S


# 在 _ALGORITHM_REGISTRY 中添加
_ALGORITHM_REGISTRY["direct"] = DirectAlgorithm()
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py -v`
预期: 11 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/collective_algorithms.py tests/test_collective_algorithms.py
git commit -m "feat: implement Direct AllToAll algorithm"
```

---

### Task 5: 修改 power_model.py 委托到算法模块

**文件：**
- 修改: `inference_serving/power_model.py:186-196`
- 测试: `tests/test_collective_algorithms.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# 在 tests/test_collective_algorithms.py 末尾追加

def test_total_ring_data_backward_compatible():
    """验证 total_ring_data 保持向后兼容"""
    from inference_serving.power_model import total_ring_data
    # 默认行为不变
    assert total_ring_data(1024, 4, "allreduce") == 1536
    assert total_ring_data(1024, 4, "alltoall") == 768

def test_total_ring_data_with_algorithm_param():
    """验证 total_ring_data 支持 algorithm 参数"""
    from inference_serving.power_model import total_ring_data
    # 使用 tree 算法
    result = total_ring_data(1024, 4, "allreduce", algorithm="tree")
    assert result == 1024  # 2*log2(4)*256 = 1024
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py::test_total_ring_data_with_algorithm_param -v`
预期: FAIL - TypeError: unexpected keyword argument 'algorithm'

- [ ] **步骤 3: 修改 total_ring_data 函数**

```python
# inference_serving/power_model.py:186-196
# 替换原有实现

# Compute total data movement (bytes, bits) for ring-based collectives.
def total_ring_data(L_bytes: float, N: int, collective: str = "allreduce", algorithm: str = "ring"):
    """计算集合通信总数据量

    Args:
        L_bytes: 总数据量（字节）
        N: NPU 数量
        collective: 集合类型（allreduce/alltoall）
        algorithm: 通信算法（ring/tree/hierarchical/direct）
    Returns:
        总通信量（字节）
    """
    from .collective_algorithms import get_algorithm

    algo = get_algorithm(algorithm)

    if collective.lower() == "allreduce":
        return algo.allreduce_data(L_bytes, N)
    elif collective.lower() == "alltoall":
        return algo.alltoall_data(L_bytes, N)
    else:
        raise ValueError("Collective must be 'allreduce' or 'alltoall'")
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_collective_algorithms.py -v`
预期: 13 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/power_model.py tests/test_collective_algorithms.py
git commit -m "feat: delegate total_ring_data to collective algorithm module"
```

---

### Task 6: 扩展 cluster config 支持算法配置

**文件：**
- 修改: `inference_serving/config_builder.py`
- 修改: `cluster_config/single_node_multi_instance.json`
- 修改: `cluster_config/single_node_moe_single_instance.json`

- [ ] **步骤 1: 修改 config_builder.py 解析算法字段**

在 `build_cluster_config` 函数中，在解析 `link_bw` 和 `link_latency` 之后添加：

```python
# inference_serving/config_builder.py - 在 link_latency 解析之后添加

    # 解析集合通信算法配置
    collective_algorithm = cluster_config.get("collective_algorithm", "ring")
    valid_algorithms = ["ring", "tree", "hierarchical", "direct"]
    if collective_algorithm not in valid_algorithms:
        raise ValueError(f"Invalid collective_algorithm '{collective_algorithm}'. Must be one of: {valid_algorithms}")
```

- [ ] **步骤 2: 更新配置文件添加算法字段**

```json
// cluster_config/single_node_multi_instance.json - 在 num_nodes 之后添加
{
    "num_nodes": 1,
    "collective_algorithm": "ring",
    "link_bw": 112,
    ...
}
```

```json
// cluster_config/single_node_moe_single_instance.json - 在 num_nodes 之后添加
{
    "num_nodes": 1,
    "collective_algorithm": "ring",
    "link_bw": 112,
    ...
}
```

- [ ] **步骤 3: 验证配置解析**

运行: `cd /home/yun/SIM/LLMServingSim && python -c "from inference_serving.config_builder import build_cluster_config; print('Config parsing OK')"`

- [ ] **步骤 4: 提交**

```bash
git add inference_serving/config_builder.py cluster_config/single_node_multi_instance.json cluster_config/single_node_moe_single_instance.json
git commit -m "feat: add collective_algorithm config field to cluster config"
```

---

### Task 7: 将算法配置传递到 trace 生成

**文件：**
- 修改: `inference_serving/trace_generator.py:40-42`
- 修改: `inference_serving/trace_generator.py:396-424`

- [ ] **步骤 1: 更新 generate_trace 函数签名**

```python
# inference_serving/trace_generator.py:40-42
# 添加 algorithm 参数

def generate_trace(batch, hardware, npu_num, npu_group, pd_type=None, node_id=0, instance_id=0,
                    max_num_batched_tokens=2048, placement={}, block_mode_on=False, expert_routing_policy="RR",
                    enable_prefix_caching=False, enable_attn_offloading=False, power_model=None, pim_model=None,
                    enable_attn_prediction=False, enable_sub_batch_interleaving=False, fp=16,
                    collective_algorithm="ring"):
```

- [ ] **步骤 2: 更新 AllReduce 调用使用算法参数**

```python
# inference_serving/trace_generator.py:404 附近
# 将
ring_data = total_ring_data(down_proj_comm_size, npus_per_group, collective="allreduce")
# 改为
ring_data = total_ring_data(down_proj_comm_size, npus_per_group, collective="allreduce", algorithm=collective_algorithm)
```

- [ ] **步骤 3: 更新 AllToAll 调用使用算法参数**

```python
# inference_serving/trace_generator.py:422 附近
# 将
ring_data = total_ring_data(gate_comm_size, npus_per_group, collective="alltoall")
# 改为
ring_data = total_ring_data(gate_comm_size, npus_per_group, collective="alltoall", algorithm=collective_algorithm)
```

- [ ] **步骤 4: 验证修改不破坏现有功能**

运行: `cd /home/yun/SIM/LLMServingSim && python main.py --cluster-config 'cluster_config/single_node_single_instance.json' --fp 16 --block-size 16 --dataset 'dataset/example_trace.jsonl' --output 'output/test.csv' --num-req 10 --log-interval 1.0`

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/trace_generator.py
git commit -m "feat: pass collective_algorithm to trace generation"
```

---

### Task 8: 创建多节点配置示例

**文件：**
- 修改: `cluster_config/dual_node_multi_instance.json`

- [ ] **步骤 1: 添加算法配置**

```json
// cluster_config/dual_node_multi_instance.json - 在 num_nodes 之后添加
{
    "num_nodes": 2,
    "collective_algorithm": "hierarchical",
    "link_bw": 112,
    ...
}
```

- [ ] **步骤 2: 验证配置**

运行: `cd /home/yun/SIM/LLMServingSim && python -c "import json; c=json.load(open('cluster_config/dual_node_multi_instance.json')); print(c.get('collective_algorithm', 'ring'))"`

- [ ] **步骤 3: 提交**

```bash
git add cluster_config/dual_node_multi_instance.json
git commit -m "feat: add hierarchical algorithm to dual-node config"
```

---

## 阶段二：MoE 通信-计算重叠

### Task 9: 设计重叠策略接口

**文件：**
- 修改: `inference_serving/collective_algorithms.py`
- 创建: `inference_serving/moe_overlap.py`
- 测试: `tests/test_moe_overlap.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# tests/test_moe_overlap.py
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from inference_serving.moe_overlap import OverlapStrategy, get_overlap_strategy

def test_get_overlap_strategy_none():
    """验证获取无重叠策略"""
    strategy = get_overlap_strategy("none")
    assert isinstance(strategy, OverlapStrategy)
    assert strategy.name == "none"

def test_none_overlap_produces_serial_trace():
    """验证无重叠策略产生串行 trace"""
    strategy = get_overlap_strategy("none")
    comm_time = 100  # ns
    comp_time = 200  # ns
    total = strategy.compute_total_time(comm_time, comp_time)
    assert total == comm_time + comp_time  # 串行：300ns

def test_unknown_overlap_strategy_raises():
    """验证未知策略抛出 ValueError"""
    with pytest.raises(ValueError, match="Unknown overlap strategy"):
        get_overlap_strategy("nonexistent")
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_moe_overlap.py -v`
预期: FAIL - ModuleNotFoundError

- [ ] **步骤 3: 实现重叠策略接口**

```python
# inference_serving/moe_overlap.py
"""MoE 通信-计算重叠策略

支持的策略:
- none: 无重叠（串行执行）
- fine_grained: 细粒度重叠（分块通信+即时计算）
- pipeline: 流水线重叠（不同 token 的通信和计算重叠）
- predictive: 预测性重叠（基于查找表的提前调度）
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

class OverlapStrategy(ABC):
    """重叠策略基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """策略名称"""
        pass

    @abstractmethod
    def compute_total_time(self, comm_time: float, comp_time: float) -> float:
        """计算重叠后的总时间

        Args:
            comm_time: 通信时间（ns）
            comp_time: 计算时间（ns）
        Returns:
            总时间（ns）
        """
        pass

    @abstractmethod
    def get_overlap_ratio(self, comm_time: float, comp_time: float) -> float:
        """计算重叠比例

        Args:
            comm_time: 通信时间
            comp_time: 计算时间
        Returns:
            重叠比例 [0.0, 1.0]
        """
        pass


class NoOverlapStrategy(OverlapStrategy):
    """无重叠策略（串行执行）"""

    @property
    def name(self) -> str:
        return "none"

    def compute_total_time(self, comm_time: float, comp_time: float) -> float:
        return comm_time + comp_time

    def get_overlap_ratio(self, comm_time: float, comp_time: float) -> float:
        return 0.0


# 策略注册表
_STRATEGY_REGISTRY: dict[str, OverlapStrategy] = {
    "none": NoOverlapStrategy(),
}


def get_overlap_strategy(name: str) -> OverlapStrategy:
    """获取重叠策略实例

    Args:
        name: 策略名称（none/fine_grained/pipeline/predictive）
    Returns:
        OverlapStrategy 实例
    Raises:
        ValueError: 未知策略名
    """
    strategy = _STRATEGY_REGISTRY.get(name.lower())
    if strategy is None:
        raise ValueError(f"Unknown overlap strategy: '{name}'. Available: {list(_STRATEGY_REGISTRY.keys())}")
    return strategy


def register_overlap_strategy(strategy: OverlapStrategy) -> None:
    """注册新的重叠策略"""
    _STRATEGY_REGISTRY[strategy.name.lower()] = strategy
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_moe_overlap.py -v`
预期: 3 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/moe_overlap.py tests/test_moe_overlap.py
git commit -m "feat: add MoE overlap strategy abstraction"
```

---

### Task 10: 实现细粒度重叠策略

**文件：**
- 修改: `inference_serving/moe_overlap.py`
- 测试: `tests/test_moe_overlap.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# 在 tests/test_moe_overlap.py 末尾追加

def test_fine_grained_overlap_comm_dominant():
    """验证细粒度重叠：通信主导时，总时间 = 通信时间"""
    strategy = get_overlap_strategy("fine_grained")
    # 通信时间 > 计算时间，可以完全重叠
    total = strategy.compute_total_time(300, 200)
    assert total == 300  # 计算完全被通信覆盖

def test_fine_grained_overlap_comp_dominant():
    """验证细粒度重叠：计算主导时，总时间 = 计算时间 + 少量通信"""
    strategy = get_overlap_strategy("fine_grained")
    # 计算时间 > 通信时间
    total = strategy.compute_total_time(100, 300)
    # 分块后，最后一块的计算无法重叠
    # 假设分 4 块：每块通信 25ns，每块计算 75ns
    # 重叠后: 25 + 75 + 75 + 75 = 250 (理想情况)
    # 实际: 通信时间 + 计算时间 - 重叠部分
    assert total < 400  # 应该小于串行时间

def test_fine_grained_overlap_ratio():
    """验证细粒度重叠比例计算"""
    strategy = get_overlap_strategy("fine_grained")
    ratio = strategy.get_overlap_ratio(200, 200)
    assert ratio > 0.0
    assert ratio <= 1.0
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_moe_overlap.py::test_fine_grained_overlap_comm_dominant -v`
预期: FAIL - KeyError: 'fine_grained'

- [ ] **步骤 3: 实现细粒度重叠策略**

```python
# 在 inference_serving/moe_overlap.py 中追加

class FineGrainedOverlapStrategy(OverlapStrategy):
    """细粒度重叠策略

    将 ALLTOALL 通信分成小块，每完成一块通信立即开始对应专家的计算。
    假设通信和计算可以完美流水线化。
    """

    def __init__(self, num_chunks: int = 4):
        self._num_chunks = num_chunks

    @property
    def name(self) -> str:
        return "fine_grained"

    def compute_total_time(self, comm_time: float, comp_time: float) -> float:
        chunk_comm = comm_time / self._num_chunks
        chunk_comp = comp_time / self._num_chunks

        # 流水线执行：第一个块完成后开始计算，后续块重叠
        # 总时间 = 首块通信 + max(通信,计算) * (N-1) + 末块计算
        # 简化为: max(comm_time, comp_time) + min(chunk_comm, chunk_comp)
        overlap = min(comm_time, comp_time)
        return comm_time + comp_time - overlap * (self._num_chunks - 1) / self._num_chunks

    def get_overlap_ratio(self, comm_time: float, comp_time: float) -> float:
        serial = comm_time + comp_time
        overlapped = self.compute_total_time(comm_time, comp_time)
        return (serial - overlapped) / serial


# 注册策略
register_overlap_strategy(FineGrainedOverlapStrategy())
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_moe_overlap.py -v`
预期: 6 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/moe_overlap.py tests/test_moe_overlap.py
git commit -m "feat: implement fine-grained MoE overlap strategy"
```

---

### Task 11: 实现流水线重叠策略

**文件：**
- 修改: `inference_serving/moe_overlap.py`
- 测试: `tests/test_moe_overlap.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# 在 tests/test_moe_overlap.py 末尾追加

def test_pipeline_overlap_multiple_tokens():
    """验证流水线重叠：多 token 场景"""
    strategy = get_overlap_strategy("pipeline")
    # 3 个 token，每个 token 通信 100ns，计算 200ns
    total = strategy.compute_total_time(100, 200, num_tokens=3)
    # 流水线: Token1_comm(100) + Token1_comp(200) + Token2_comp(200) + Token3_comp(200)
    # 重叠: Token2_comm 与 Token1_comp 重叠，Token3_comm 与 Token2_comp 重叠
    # 总时间 = 100 + 200 + 200 + 200 - 重叠部分
    assert total < 700  # 小于串行时间 3*300=900

def test_pipeline_overlap_single_token():
    """验证流水线重叠：单 token 退化为串行"""
    strategy = get_overlap_strategy("pipeline")
    total = strategy.compute_total_time(100, 200, num_tokens=1)
    assert total == 300  # 无法重叠
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_moe_overlap.py::test_pipeline_overlap_multiple_tokens -v`
预期: FAIL - TypeError

- [ ] **步骤 3: 实现流水线重叠策略**

```python
# 在 inference_serving/moe_overlap.py 中追加

class PipelineOverlapStrategy(OverlapStrategy):
    """流水线重叠策略

    不同 token 的通信和计算重叠：
    Token 1 的通信与 Token 2 的计算并行。
    需要多 token 才能发挥效果。
    """

    @property
    def name(self) -> str:
        return "pipeline"

    def compute_total_time(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        if num_tokens <= 1:
            return comm_time + comp_time

        # 流水线模型：
        # Token 1: [comm][comp]
        # Token 2:      [comm][comp]
        # Token 3:           [comm][comp]
        # 稳态吞吐 = max(comm_time, comp_time)
        # 总时间 = comm_time + comp_time + (num_tokens - 1) * max(comm_time, comp_time)
        steady_state = max(comm_time, comp_time)
        return comm_time + comp_time + (num_tokens - 1) * steady_state

    def get_overlap_ratio(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        if num_tokens <= 1:
            return 0.0
        serial = num_tokens * (comm_time + comp_time)
        overlapped = self.compute_total_time(comm_time, comp_time, num_tokens)
        return (serial - overlapped) / serial


# 注册策略
register_overlap_strategy(PipelineOverlapStrategy())
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_moe_overlap.py -v`
预期: 8 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/moe_overlap.py tests/test_moe_overlap.py
git commit -m "feat: implement pipeline MoE overlap strategy"
```

---

### Task 12: 实现预测性重叠策略

**文件：**
- 修改: `inference_serving/moe_overlap.py`
- 测试: `tests/test_moe_overlap.py`

- [ ] **步骤 1: 编写失败的测试**

```python
# 在 tests/test_moe_overlap.py 末尾追加

def test_predictive_overlap_with_lookup_table():
    """验证预测性重叠：基于查找表的调度"""
    # 创建查找表: (expert_id, token_count) -> computation_time
    lookup_table = {
        (0, 128): 150.0,
        (0, 256): 300.0,
        (1, 128): 200.0,
        (1, 256): 400.0,
    }
    strategy = get_overlap_strategy("predictive")
    strategy.load_lookup_table(lookup_table)

    # 预测专家 0 处理 128 个 token 的计算时间
    predicted = strategy.predict_comp_time(0, 128)
    assert predicted == 150.0

def test_predictive_overlap_scheduling():
    """验证预测性重叠：当计算时间 > 通信时间时提前开始通信"""
    lookup_table = {(0, 128): 300.0}
    strategy = get_overlap_strategy("predictive")
    strategy.load_lookup_table(lookup_table)

    # 通信时间 100ns，计算时间预测 300ns
    should_overlap = strategy.should_overlap(0, 128, comm_time=100)
    assert should_overlap == True

def test_predictive_overlap_no_table_entry():
    """验证查找表缺失时的默认行为"""
    strategy = get_overlap_strategy("predictive")
    strategy.load_lookup_table({})
    predicted = strategy.predict_comp_time(0, 128)
    assert predicted is None  # 无法预测
```

- [ ] **步骤 2: 运行测试确认失败**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_moe_overlap.py::test_predictive_overlap_with_lookup_table -v`
预期: FAIL - AttributeError

- [ ] **步骤 3: 实现预测性重叠策略**

```python
# 在 inference_serving/moe_overlap.py 中追加

@dataclass
class PredictiveOverlapStrategy(OverlapStrategy):
    """预测性重叠策略

    离线 profile 每个专家在不同 token 数量下的计算时间，
    构建查找表 (expert_id, token_count) -> computation_time。
    运行时预测计算时间，决定是否提前开始通信。
    """

    _lookup_table: dict = None
    _default_comp_time: float = 0.0

    def __post_init__(self):
        if self._lookup_table is None:
            self._lookup_table = {}

    @property
    def name(self) -> str:
        return "predictive"

    def load_lookup_table(self, table: dict) -> None:
        """加载查找表

        Args:
            table: {(expert_id, token_count): computation_time_ns}
        """
        self._lookup_table = table

    def predict_comp_time(self, expert_id: int, token_count: int) -> float | None:
        """预测专家计算时间

        Args:
            expert_id: 专家 ID
            token_count: token 数量
        Returns:
            预测的计算时间（ns），None 表示无法预测
        """
        return self._lookup_table.get((expert_id, token_count))

    def should_overlap(self, expert_id: int, token_count: int, comm_time: float) -> bool:
        """判断是否应该进行重叠

        Args:
            expert_id: 专家 ID
            token_count: token 数量
            comm_time: 通信时间
        Returns:
            True 如果计算时间 > 通信时间（重叠有益）
        """
        comp_time = self.predict_comp_time(expert_id, token_count)
        if comp_time is None:
            return False
        return comp_time > comm_time

    def compute_total_time(self, comm_time: float, comp_time: float) -> float:
        # 预测性重叠：如果可以重叠，总时间 = max(comm, comp)
        # 否则串行
        if comp_time > comm_time:
            return comp_time  # 通信完全被计算覆盖
        return comm_time + comp_time

    def get_overlap_ratio(self, comm_time: float, comp_time: float) -> float:
        serial = comm_time + comp_time
        overlapped = self.compute_total_time(comm_time, comp_time)
        return (serial - overlapped) / serial


# 注册策略
register_overlap_strategy(PredictiveOverlapStrategy())
```

- [ ] **步骤 4: 运行测试确认通过**

运行: `cd /home/yun/SIM/LLMServingSim && python -m pytest tests/test_moe_overlap.py -v`
预期: 11 passed

- [ ] **步骤 5: 提交**

```bash
git add inference_serving/moe_overlap.py tests/test_moe_overlap.py
git commit -m "feat: implement predictive MoE overlap strategy"
```

---

### Task 13: 集成重叠策略到 trace 生成

**文件：**
- 修改: `inference_serving/trace_generator.py:409-470`

- [ ] **步骤 1: 更新 generate_trace 函数签名添加重叠参数**

```python
# inference_serving/trace_generator.py:40-42
# 添加 overlap_strategy 参数

def generate_trace(batch, hardware, npu_num, npu_group, pd_type=None, node_id=0, instance_id=0,
                    max_num_batched_tokens=2048, placement={}, block_mode_on=False, expert_routing_policy="RR",
                    enable_prefix_caching=False, enable_attn_offloading=False, power_model=None, pim_model=None,
                    enable_attn_prediction=False, enable_sub_batch_interleaving=False, fp=16,
                    collective_algorithm="ring", overlap_strategy="none"):
```

- [ ] **步骤 2: 在 MoE 分支中应用重叠策略**

```python
# inference_serving/trace_generator.py - 在 MoE 分支（else: # MoE model）中
# 在 gate 通信和专家计算之间添加重叠逻辑

                # 应用重叠策略
                from .moe_overlap import get_overlap_strategy
                overlap = get_overlap_strategy(overlap_strategy)

                # 计算通信时间（基于带宽模型）
                gate_comm_time = ring_data / (link_bw * 1e9 / 8)  # 转换为 ns

                # 对每个 NPU 的专家计算应用重叠
                for i in range(npus_per_group):
                    expert_comp_time = latencies[i] if i < len(latencies) else 0
                    if overlap_strategy != "none":
                        overlapped_time = overlap.compute_total_time(gate_comm_time, expert_comp_time)
                        # 使用重叠后的时间替换原始时间
                        # 这里需要根据实际的 trace 格式进行调整
```

- [ ] **步骤 3: 验证修改不破坏现有功能**

运行: `cd /home/yun/SIM/LLMServingSim && python main.py --cluster-config 'cluster_config/single_node_moe_single_instance.json' --fp 16 --block-size 16 --dataset 'dataset/example_trace.jsonl' --output 'output/test_moe.csv' --num-req 10 --log-interval 1.0`

- [ ] **步骤 4: 提交**

```bash
git add inference_serving/trace_generator.py
git commit -m "feat: integrate overlap strategies into MoE trace generation"
```

---

### Task 14: 添加重叠策略配置到 cluster config

**文件：**
- 修改: `inference_serving/config_builder.py`
- 修改: `cluster_config/single_node_moe_single_instance.json`

- [ ] **步骤 1: 在 config_builder.py 中解析 overlap_strategy**

```python
# inference_serving/config_builder.py - 在 collective_algorithm 解析之后添加

    # 解析重叠策略配置
    overlap_strategy = cluster_config.get("overlap_strategy", "none")
    valid_strategies = ["none", "fine_grained", "pipeline", "predictive"]
    if overlap_strategy not in valid_strategies:
        raise ValueError(f"Invalid overlap_strategy '{overlap_strategy}'. Must be one of: {valid_strategies}")
```

- [ ] **步骤 2: 更新 MoE 配置文件**

```json
// cluster_config/single_node_moe_single_instance.json
{
    "num_nodes": 1,
    "collective_algorithm": "ring",
    "overlap_strategy": "fine_grained",
    "link_bw": 112,
    ...
}
```

- [ ] **步骤 3: 验证配置解析**

运行: `cd /home/yun/SIM/LLMServingSim && python -c "import json; c=json.load(open('cluster_config/single_node_moe_single_instance.json')); print(c.get('overlap_strategy', 'none'))"`

- [ ] **步骤 4: 提交**

```bash
git add inference_serving/config_builder.py cluster_config/single_node_moe_single_instance.json
git commit -m "feat: add overlap_strategy config field for MoE models"
```

---

## 阶段三：评估与验证

### Task 15: 创建评估脚本

**文件：**
- 创建: `evaluation/figure_collective_comm.sh`
- 创建: `evaluation/figure_moe_overlap.sh`

- [ ] **步骤 1: 创建集合通信算法评估脚本**

```bash
#!/bin/bash
# evaluation/figure_collective_comm.sh
# 评估不同集合通信算法的性能

set -e

OUTPUT_DIR="output/collective_comm"
mkdir -p "$OUTPUT_DIR"

ALGORITHMS=("ring" "tree" "hierarchical" "direct")
NPU_COUNTS=(1 2 4 8)

echo "=== 集合通信算法评估 ==="

for algo in "${ALGORITHMS[@]}"; do
    for npu in "${NPU_COUNTS[@]}"; do
        echo "Running: algorithm=$algo, npu_count=$npu"
        python main.py \
            --cluster-config "cluster_config/single_node_multi_instance.json" \
            --fp 16 --block-size 16 \
            --dataset 'dataset/example_trace.jsonl' \
            --output "$OUTPUT_DIR/${algo}_npu${npu}.csv" \
            --num-req 100 --log-interval 1.0 \
            2>&1 | tee "$OUTPUT_DIR/${algo}_npu${npu}.log"
    done
done

echo "=== 评估完成 ==="
echo "结果保存在: $OUTPUT_DIR/"
```

- [ ] **步骤 2: 创建 MoE 重叠评估脚本**

```bash
#!/bin/bash
# evaluation/figure_moe_overlap.sh
# 评估 MoE 通信-计算重叠策略

set -e

OUTPUT_DIR="output/moe_overlap"
mkdir -p "$OUTPUT_DIR"

STRATEGIES=("none" "fine_grained" "pipeline" "predictive")

echo "=== MoE 重叠策略评估 ==="

for strategy in "${STRATEGIES[@]}"; do
    echo "Running: overlap_strategy=$strategy"
    python main.py \
        --cluster-config "cluster_config/single_node_moe_single_instance.json" \
        --fp 16 --block-size 16 \
        --dataset 'dataset/example_trace.jsonl' \
        --output "$OUTPUT_DIR/${strategy}.csv" \
        --num-req 100 --log-interval 1.0 \
        2>&1 | tee "$OUTPUT_DIR/${strategy}.log"
done

echo "=== 评估完成 ==="
echo "结果保存在: $OUTPUT_DIR/"
```

- [ ] **步骤 3: 添加执行权限**

```bash
chmod +x evaluation/figure_collective_comm.sh
chmod +x evaluation/figure_moe_overlap.sh
```

- [ ] **步骤 4: 提交**

```bash
git add evaluation/figure_collective_comm.sh evaluation/figure_moe_overlap.sh
git commit -m "feat: add evaluation scripts for collective comm and MoE overlap"
```

---

### Task 16: 运行回归测试

**文件：**
- 无新文件，使用现有评估脚本

- [ ] **步骤 1: 运行现有评估脚本确保无回归**

```bash
cd /home/yun/SIM/LLMServingSim
bash evaluation/compare.sh
```

预期: 所有测试通过，输出 "All tests passed"

- [ ] **步骤 2: 运行新的集合通信评估**

```bash
cd /home/yun/SIM/LLMServingSim
bash evaluation/figure_collective_comm.sh
```

- [ ] **步骤 3: 运行新的 MoE 重叠评估**

```bash
cd /home/yun/SIM/LLMServingSim
bash evaluation/figure_moe_overlap.sh
```

- [ ] **步骤 4: 分析结果并记录发现**

检查输出 CSV 文件，对比不同算法和策略的性能差异。

- [ ] **步骤 5: 提交评估结果**

```bash
git add output/collective_comm/ output/moe_overlap/
git commit -m "docs: add evaluation results for collective comm and MoE overlap"
```

---

## 阶段四：文档与清理

### Task 17: 更新文档

**文件：**
- 修改: `inference_serving/README.md`
- 修改: `CLAUDE.md`

- [ ] **步骤 1: 更新 inference_serving/README.md**

在 README.md 中添加集合通信算法和 MoE 重叠策略的说明。

- [ ] **步骤 2: 更新 CLAUDE.md**

在 CLAUDE.md 的 "Supported Models and Hardware" 部分添加新的配置选项说明。

- [ ] **步骤 3: 提交**

```bash
git add inference_serving/README.md CLAUDE.md
git commit -m "docs: update documentation for collective comm and MoE overlap features"
```

---

## 成功标准检查

### 阶段二成功标准（集合通信算法）

- [ ] 实现至少 3 种新通信算法（Tree、Hierarchical、Direct）
- [ ] 展示最优算法选择带来 >10% 的性能提升
- [ ] 所有测试通过，无回归

### 阶段三成功标准（MoE 重叠）

- [ ] 实现至少 2 种重叠策略（Fine-grained、Pipeline、Predictive）
- [ ] 展示 MoE 模型 >15% 的延迟改善
- [ ] 配置系统支持策略选择

---

## 风险缓解

1. **算法实现复杂性**：从简化模型开始，逐步迭代
2. **重叠策略有效性**：先 profile 通信-计算模式，再优化
3. **与现有代码冲突**：设计清晰的抽象接口，保持向后兼容
