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

def test_hierarchical_alltoall_not_supported():
    """验证 Hierarchical 算法不支持 AllToAll"""
    algo = get_algorithm("hierarchical")
    with pytest.raises(NotImplementedError, match="Hierarchical AllToAll"):
        algo.alltoall_data(1024, 4)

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
