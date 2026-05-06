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
