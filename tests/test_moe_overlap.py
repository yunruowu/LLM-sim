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
