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
    def compute_total_time(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        """计算重叠后的总时间

        Args:
            comm_time: 通信时间（ns）
            comp_time: 计算时间（ns）
            num_tokens: token 数量（流水线策略使用）
        Returns:
            总时间（ns）
        """
        pass

    @abstractmethod
    def get_overlap_ratio(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        """计算重叠比例

        Args:
            comm_time: 通信时间
            comp_time: 计算时间
            num_tokens: token 数量（流水线策略使用）
        Returns:
            重叠比例 [0.0, 1.0]
        """
        pass


class NoOverlapStrategy(OverlapStrategy):
    """无重叠策略（串行执行）"""

    @property
    def name(self) -> str:
        return "none"

    def compute_total_time(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        return num_tokens * (comm_time + comp_time)

    def get_overlap_ratio(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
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


class FineGrainedOverlapStrategy(OverlapStrategy):
    """细粒度重叠策略

    将 ALLTOALL 通信分成小块，每完成一块通信立即开始对应专家的计算。
    假设通信和计算可以完美流水线化，使用独立资源（NIC 与 NPU）并行执行。

    当通信主导时，计算完全被通信覆盖；当计算主导时，计算为瓶颈。
    流水线启动开销随分块数增加而减小。
    """

    def __init__(self, num_chunks: int = 4):
        self._num_chunks = num_chunks

    @property
    def name(self) -> str:
        return "fine_grained"

    def compute_total_time(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        chunk_comm = comm_time / self._num_chunks
        chunk_comp = comp_time / self._num_chunks

        # 流水线执行模型：
        # 首块: 通信 + 计算 (串行)
        # 后续 N-1 块: 通信与计算并行 (独立资源)，取每块较大值
        # 结果上限为 max(comm, comp)——当一方主导时另一方完全隐藏
        pipeline = (chunk_comm + chunk_comp) + (self._num_chunks - 1) * max(chunk_comm, chunk_comp)
        single_token = min(pipeline, max(comm_time, comp_time))
        return num_tokens * single_token

    def get_overlap_ratio(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        serial = num_tokens * (comm_time + comp_time)
        overlapped = self.compute_total_time(comm_time, comp_time, num_tokens)
        return (serial - overlapped) / serial


# 注册细粒度策略
register_overlap_strategy(FineGrainedOverlapStrategy())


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


# 注册流水线策略
register_overlap_strategy(PipelineOverlapStrategy())


class PredictiveOverlapStrategy(OverlapStrategy):
    """预测性重叠策略

    离线 profile 每个专家在不同 token 数量下的计算时间，
    构建查找表 (expert_id, token_count) -> computation_time。
    运行时预测计算时间，决定是否提前开始通信。
    """

    def __init__(self):
        self._lookup_table: dict = {}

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

    def compute_total_time(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        # 预测性重叠：如果可以重叠，总时间 = max(comm, comp)
        # 否则串行
        if comp_time > comm_time:
            return num_tokens * comp_time  # 通信完全被计算覆盖
        return num_tokens * (comm_time + comp_time)

    def get_overlap_ratio(self, comm_time: float, comp_time: float, num_tokens: int = 1) -> float:
        serial = num_tokens * (comm_time + comp_time)
        overlapped = self.compute_total_time(comm_time, comp_time, num_tokens)
        return (serial - overlapped) / serial


# 注册预测性策略
register_overlap_strategy(PredictiveOverlapStrategy())
