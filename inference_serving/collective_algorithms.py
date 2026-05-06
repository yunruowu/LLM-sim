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


# 算法注册表
_ALGORITHM_REGISTRY: dict[str, CollectiveAlgorithm] = {
    "ring": RingAlgorithm(),
    "tree": TreeAlgorithm(),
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
