from typing import Tuple, Dict, List, Union
import numpy as np
import networkx as nx
import scipy.sparse as sp
import tensorflow as tf


def graph_to_adjacency(
        graph: nx.Graph,
        sparse: bool = False,
        normalize: bool = True
) -> Union[np.ndarray, sp.csr_matrix]:
    """
    将NetworkX图转换为邻接矩阵（支持稀疏/稠密、归一化）

    Args:
        graph: NetworkX图对象
        sparse: 是否返回稀疏矩阵
        normalize: 是否对邻接矩阵做对称归一化（PageRank常用）

    Returns:
        邻接矩阵（稠密/稀疏）
    """
    # 基础邻接矩阵
    adj = nx.adjacency_matrix(graph) if sparse else nx.adjacency_matrix(graph).toarray()

    if normalize:
        # 对称归一化：D^-0.5 * A * D^-0.5（深度PageRank核心预处理）
        if sparse:
            adj = adj.astype(np.float32)
            row_sum = np.array(adj.sum(1)).flatten()
            d_inv_sqrt = np.power(row_sum, -0.5).flatten()
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            adj = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
        else:
            adj = adj.astype(np.float32)
            row_sum = np.sum(adj, axis=1)
            d_inv_sqrt = np.power(row_sum, -0.5).reshape(-1, 1)
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
            adj = d_inv_sqrt * adj * d_inv_sqrt.T

    return adj


def adjacency_to_graph(adj_matrix: Union[np.ndarray, sp.csr_matrix], threshold: float = 0.5) -> nx.Graph:
    """
    从邻接矩阵还原为NetworkX图（支持二值化阈值）

    Args:
        adj_matrix: 邻接矩阵（稠密/稀疏）
        threshold: 二值化阈值（>阈值为边，≤为无）

    Returns:
        NetworkX图对象
    """
    # 稀疏矩阵转稠密
    if sp.issparse(adj_matrix):
        adj_matrix = adj_matrix.toarray()

    # 二值化（处理加噪后的浮点邻接矩阵）
    adj_binary = (adj_matrix > threshold).astype(np.int32)
    # 构建图
    graph = nx.Graph()
    num_nodes = adj_binary.shape[0]
    graph.add_nodes_from(range(num_nodes))
    # 遍历上三角矩阵添加边（避免重复）
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if adj_binary[i][j] == 1:
                graph.add_edge(i, j)
    return graph


def extract_graph_features(graph: nx.Graph) -> Dict[str, float]:
    """
    提取图的核心结构特征（用于评估合成图保真度）
    对应原仓库的图特征计算逻辑

    Args:
        graph: NetworkX图对象

    Returns:
        图特征字典（包含PageRank、聚类系数、平均路径长度等）
    """
    features = {}
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()

    # 基础特征
    features["num_nodes"] = num_nodes
    features["num_edges"] = num_edges
    features["density"] = nx.density(graph)
    features["avg_degree"] = 2 * num_edges / num_nodes if num_nodes > 0 else 0.0

    # 高阶特征（处理孤立图避免报错）
    try:
        features["avg_clustering_coeff"] = nx.average_clustering(graph)
    except:
        features["avg_clustering_coeff"] = 0.0

    try:
        # 只计算最大连通分量的平均路径长度
        largest_cc = max(nx.connected_components(graph), key=len)
        subgraph = graph.subgraph(largest_cc)
        features["avg_path_length"] = nx.average_shortest_path_length(subgraph)
    except:
        features["avg_path_length"] = 0.0

    # PageRank特征
    pr = nx.pagerank(graph, alpha=0.85)
    features["avg_pagerank"] = np.mean(list(pr.values()))
    features["std_pagerank"] = np.std(list(pr.values()))

    return features


def train_test_split_edges(
        graph: nx.Graph,
        test_ratio: float = 0.2,
        val_ratio: float = 0.1,
        seed: int = 42
) -> Tuple[nx.Graph, List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    拆分图的边为训练/验证/测试集（用于链路预测评估）

    Args:
        graph: 原始图
        test_ratio: 测试集比例
        val_ratio: 验证集比例
        seed: 随机种子

    Returns:
        训练图（移除测试/验证边）、验证边列表、测试边列表
    """
    np.random.seed(seed)
    edges = list(graph.edges())
    np.random.shuffle(edges)

    # 计算拆分数量
    total_edges = len(edges)
    test_size = int(total_edges * test_ratio)
    val_size = int(total_edges * val_ratio)

    # 拆分边
    test_edges = edges[:test_size]
    val_edges = edges[test_size:test_size + val_size]
    train_edges = edges[test_size + val_size:]

    # 构建训练图（只保留训练边）
    train_graph = nx.Graph()
    train_graph.add_nodes_from(graph.nodes())
    train_graph.add_edges_from(train_edges)

    return train_graph, val_edges, test_edges


def sparse_to_tensor(sparse_matrix: sp.csr_matrix) -> tf.SparseTensor:
    """
    稀疏矩阵转换为TensorFlow SparseTensor（适配TF2.x）

    Args:
        sparse_matrix: 稀疏矩阵

    Returns:
        TF稀疏张量
    """
    coo = sparse_matrix.tocoo()
    indices = np.array([coo.row, coo.col]).T
    values = coo.data
    shape = coo.shape
    return tf.sparse.SparseTensor(indices, values, shape)