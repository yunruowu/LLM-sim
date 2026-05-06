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
