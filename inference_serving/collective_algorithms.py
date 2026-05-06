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
    def allreduce_data(self, L_bytes: float, N: int, **kwargs) -> float:
        """计算 AllReduce 总通信量（字节）

        Args:
            L_bytes: 总数据量（字节）
            N: NPU 数量
            **kwargs: 额外参数（如 num_nodes 用于分层算法）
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

    def allreduce_data(self, L_bytes: float, N: int, **kwargs) -> float:
        S = L_bytes / N
        return 2 * (N - 1) * S

    def alltoall_data(self, L_bytes: float, N: int) -> float:
        S = L_bytes / N
        return (N - 1) * S


class TreeAlgorithm(CollectiveAlgorithm):
    """Tree AllReduce 算法

    通信量: 2 * log2(N) * S
    适用于小消息、高延迟网络场景
    """

    @property
    def name(self) -> str:
        return "tree"

    def allreduce_data(self, L_bytes: float, N: int, **kwargs) -> float:
        S = L_bytes / N
        return 2 * math.log2(N) * S

    def alltoall_data(self, L_bytes: float, N: int) -> float:
        raise NotImplementedError("Tree AllToAll is not supported. Use Ring or Direct for AllToAll.")


class HierarchicalAlgorithm(CollectiveAlgorithm):
    """Hierarchical AllReduce 算法

    节点内使用 Ring AllReduce，节点间使用 Tree AllReduce
    适用于多节点拓扑场景
    """

    @property
    def name(self) -> str:
        return "hierarchical"

    def allreduce_data(self, L_bytes: float, N: int, **kwargs) -> float:
        """计算 Hierarchical AllReduce 通信量

        Args:
            L_bytes: 总数据量
            N: 总 NPU 数量
            num_nodes: 节点数量（通过 kwargs 传入）
        Returns:
            总通信量（字节）
        """
        num_nodes = kwargs.get("num_nodes", 1)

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

    def alltoall_data(self, L_bytes: float, N: int) -> float:
        raise NotImplementedError("Hierarchical AllToAll is not supported. Use Ring or Direct for AllToAll.")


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

    def alltoall_data(self, L_bytes: float, N: int) -> float:
        S = L_bytes / N
        return (N - 1) * S


# 算法注册表
_ALGORITHM_REGISTRY: dict[str, CollectiveAlgorithm] = {
    "ring": RingAlgorithm(),
    "tree": TreeAlgorithm(),
    "hierarchical": HierarchicalAlgorithm(),
    "direct": DirectAlgorithm(),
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
