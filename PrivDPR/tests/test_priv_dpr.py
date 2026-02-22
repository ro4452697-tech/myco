import pytest
import networkx as nx
from src.model.priv_dpr import PrivDPR
from src.evaluation.metrics import compute_graph_metrics


@pytest.fixture
def priv_dpr_instance():
    """创建PrivDPR实例"""
    return PrivDPR(epsilon=1.0, alpha=0.85)


def test_dataset_loading():
    """测试数据集加载（需确保data目录有测试数据）"""
    try:
        from src.data.dataset import GraphDataset
        dataset = GraphDataset(data_root="./data")
        # 测试加载cora数据集（示例）
        graph = dataset.load_dataset("cora")
        assert isinstance(graph, nx.Graph)
        assert graph.number_of_nodes() > 0
        assert graph.number_of_edges() > 0
    except FileNotFoundError:
        pytest.skip("数据集文件未找到，跳过测试")


def test_synthetic_graph_generation(priv_dpr_instance):
    """测试合成图生成"""
    try:
        synthetic_graph, meta_info = priv_dpr_instance.generate_private_synthetic_graph("cora")
        assert isinstance(synthetic_graph, nx.Graph)
        assert synthetic_graph.number_of_nodes() > 0
        assert meta_info["epsilon"] == 1.0
        assert meta_info["alpha"] == 0.85
    except FileNotFoundError:
        pytest.skip("数据集文件未找到，跳过测试")


def test_metrics_computation(priv_dpr_instance):
    """测试评估指标计算"""
    # 构建测试图
    original_graph = nx.erdos_renyi_graph(n=100, p=0.1)
    synthetic_graph = nx.erdos_renyi_graph(n=100, p=0.1)

    metrics = compute_graph_metrics(original_graph, synthetic_graph)
    assert "edge_overlap" in metrics
    assert "pagerank_mse" in metrics
    assert 0.0 <= metrics["edge_overlap"] <= 1.0