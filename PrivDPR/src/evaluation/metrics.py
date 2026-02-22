from typing import Dict
import networkx as nx
import numpy as np
from sklearn.metrics import roc_auc_score
from src.data.graph_util import graph_to_adjacency



def compute_graph_metrics(original_graph: nx.Graph, synthetic_graph: nx.Graph) -> Dict[str, float]:
    """
    计算合成图与原始图的相似度指标

    Args:
        original_graph: 原始图
        synthetic_graph: 合成图

    Returns:
        评估指标字典
    """
    # 1. 基本结构指标
    metrics = {
        "node_overlap": 1.0 if original_graph.number_of_nodes() == synthetic_graph.number_of_nodes() else 0.0,
        "edge_overlap": len(set(original_graph.edges()) & set(synthetic_graph.edges())) / len(
            set(original_graph.edges()) | set(synthetic_graph.edges())),
        "avg_degree_original": 2 * original_graph.number_of_edges() / original_graph.number_of_nodes(),
        "avg_degree_synthetic": 2 * synthetic_graph.number_of_edges() / synthetic_graph.number_of_nodes(),
        "degree_distribution_mse": _compute_degree_dist_mse(original_graph, synthetic_graph)
    }

    # 2. 高阶结构指标（PageRank相似度）
    pr_original = nx.pagerank(original_graph)
    pr_synthetic = nx.pagerank(synthetic_graph)
    pr_values_original = np.array([pr_original[n] for n in original_graph.nodes()])
    pr_values_synthetic = np.array([pr_synthetic[n] for n in synthetic_graph.nodes()])
    metrics["pagerank_mse"] = np.mean((pr_values_original - pr_values_synthetic) ** 2)

    return metrics


def _compute_degree_dist_mse(original_graph: nx.Graph, synthetic_graph: nx.Graph) -> float:
    """计算度分布的均方误差"""
    max_degree = max(
        max(dict(original_graph.degree()).values()),
        max(dict(synthetic_graph.degree()).values())
    )

    # 构建度分布直方图
    deg_original = np.zeros(max_degree + 1)
    deg_synthetic = np.zeros(max_degree + 1)

    for d in dict(original_graph.degree()).values():
        deg_original[d] += 1
    deg_original = deg_original / original_graph.number_of_nodes()

    for d in dict(synthetic_graph.degree()).values():
        deg_synthetic[d] += 1
    deg_synthetic = deg_synthetic / synthetic_graph.number_of_nodes()

    return np.mean((deg_original - deg_synthetic) ** 2)


def compute_mre(original_vals: np.ndarray, synthetic_vals: np.ndarray) -> float:
    """
    原论文标准MRE计算（Mean Relative Error）
    核心：对齐长度 + 防除0 + 归一化
    Args:
        original_vals: 原始图指标值
        synthetic_vals: 合成图指标值
    Returns:
        归一化后的MRE值（0-1之间，越小越好）
    """
    # 1. 对齐两个数组的长度（取较短的，避免维度不匹配）
    min_len = min(len(original_vals), len(synthetic_vals))
    original_vals = np.array(original_vals)[:min_len]
    synthetic_vals = np.array(synthetic_vals)[:min_len]

    # 2. 防除0（加极小值，避免分母为0）
    original_vals = original_vals + 1e-8
    synthetic_vals = synthetic_vals + 1e-8

    # 3. 计算相对误差并取平均（原论文公式）
    relative_error = np.abs(original_vals - synthetic_vals) / original_vals
    mre = np.mean(relative_error)

    # 4. 归一化到[0,1]（原论文处理，避免数值爆炸）
    mre = np.clip(mre, 0, 1)
    return mre

def compute_link_prediction_auc(train_graph: nx.Graph, test_edges: list, seed: int = 42) -> float:
    """
    计算链路预测的AUC值（评估合成图与原始图的结构相似度）

    Args:
        train_graph: 训练集图（nx.Graph）
        test_edges: 测试集边列表
        seed: 随机种子（保证可复现）

    Returns:
        链路预测AUC值（0~1之间，越高越好）
    """
    adj_matrix = graph_to_adjacency(train_graph, normalize=True)
    num_nodes = train_graph.number_of_nodes()

    # 生成正负样本
    pos_scores = []
    neg_scores = []
    # 正样本得分
    for u, v in test_edges:
        pos_scores.append(np.dot(adj_matrix[u], adj_matrix[v]))
    # 负样本得分（随机生成非边）
    np.random.seed(seed)
    while len(neg_scores) < len(pos_scores):
        u = np.random.randint(0, num_nodes)
        v = np.random.randint(0, num_nodes)
        if u != v and not train_graph.has_edge(u, v) and (u, v) not in test_edges:
            neg_scores.append(np.dot(adj_matrix[u], adj_matrix[v]))

    # 计算AUC
    y_true = [1] * len(pos_scores) + [0] * len(neg_scores)
    y_score = pos_scores + neg_scores
    return roc_auc_score(y_true, y_score)

# 保留原有的 compute_graph_metrics、compute_mre 等函数