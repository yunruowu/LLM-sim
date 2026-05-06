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


def test_fine_grained_overlap_comm_dominant():
    """验证细粒度重叠：通信主导时，总时间 = 通信时间"""
    strategy = get_overlap_strategy("fine_grained")
    # 通信时间 > 计算时间，可以完全重叠
    total = strategy.compute_total_time(300, 200)
    assert total == 300  # 计算完全被通信覆盖


def test_fine_grained_overlap_comp_dominant():
    """验证细粒度重叠：计算主导时，总时间 < 串行时间"""
    strategy = get_overlap_strategy("fine_grained")
    # 计算时间 > 通信时间
    total = strategy.compute_total_time(100, 300)
    assert total < 400  # 应该小于串行时间


def test_fine_grained_overlap_ratio():
    """验证细粒度重叠比例计算"""
    strategy = get_overlap_strategy("fine_grained")
    ratio = strategy.get_overlap_ratio(200, 200)
    assert ratio > 0.0
    assert ratio <= 1.0


def test_pipeline_overlap_multiple_tokens():
    """验证流水线重叠：多 token 场景"""
    strategy = get_overlap_strategy("pipeline")
    # 3 个 token，每个 token 通信 100ns，计算 200ns
    total = strategy.compute_total_time(100, 200, num_tokens=3)
    # 流水线: Token1_comm(100) + Token1_comp(200) + Token2_comp(200) + Token3_comp(200)
    # 重叠: Token2_comm 与 Token1_comp 重叠，Token3_comm 与 Token2_comp 重叠
    # 总时间 = 100 + 200 + 200 + 200 - 重叠部分
    assert total <= 700  # 小于串行时间 3*300=900

def test_pipeline_overlap_single_token():
    """验证流水线重叠：单 token 退化为串行"""
    strategy = get_overlap_strategy("pipeline")
    total = strategy.compute_total_time(100, 200, num_tokens=1)
    assert total == 300  # 无法重叠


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
