from typing import Optional, Tuple, Dict
import numpy as np
import networkx as nx
import tensorflow as tf
from src.data.dataset import GraphDataset

# 关键：确保从dp_utils正确导入两个函数，且路径无误
try:
    from src.model.dp_utils import add_laplace_noise, clip_values
except ImportError as e:
    raise ImportError(f"导入dp_utils失败：{e}，请检查文件路径是否为 src/model/dp_utils.py")


class PrivDPR:
    """
    差分隐私保护下的深度PageRank合成图生成算法（PrivDPR）
    核心逻辑：
    1. 计算原始图的深度PageRank得分
    2. 对得分添加差分隐私噪声（裁剪+加噪）
    3. 基于加噪后的得分生成合成图
    """

    def __init__(
            self,
            epsilon: float = 1.0,
            alpha: float = 0.85,  # PageRank阻尼系数
            hidden_dim: int = 64,  # 深度PageRank隐藏层维度
            clip_min: float = 0.0,
            clip_max: float = 1.0
    ):
        self.epsilon = epsilon
        self.alpha = alpha
        self.hidden_dim = hidden_dim
        self.clip_min = clip_min  # 裁剪最小值（传给全局clip_values）
        self.clip_max = clip_max  # 裁剪最大值（传给全局clip_values）
        self.model: Optional[tf.keras.Model] = None

    def _build_deep_pagerank_model(self, num_nodes: int) -> tf.keras.Model:
        """构建轻量级深度PageRank模型（适配2708节点的Cora数据集）"""
        inputs = tf.keras.Input(shape=(num_nodes,))
        # 简化模型：减少隐藏层，避免内存溢出
        x = tf.keras.layers.Dense(self.hidden_dim, activation="relu")(inputs)
        outputs = tf.keras.layers.Dense(num_nodes, activation="softmax")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer="adam", loss="mse")
        return model

    def compute_deep_pagerank(self, graph: nx.Graph) -> np.ndarray:
        """计算深度PageRank得分（适配大节点数）"""
        num_nodes = graph.number_of_nodes()
        # 邻接矩阵转换（避免稀疏矩阵问题）
        adj_matrix = nx.adjacency_matrix(graph).toarray().astype(np.float32)

        # 初始化模型（适配大尺寸输入）
        self.model = self._build_deep_pagerank_model(num_nodes)
        # 减少训练轮数，加快运行速度
        self.model.fit(
            adj_matrix, adj_matrix,
            epochs=10,  # 从50→10，适配Cora数据集
            batch_size=64,  # 增大批次，减少内存占用
            verbose=0
        )

        # 预测并调整PageRank得分
        pr_scores = self.model.predict(adj_matrix, verbose=0)
        pr_scores = self.alpha * pr_scores + (1 - self.alpha) / num_nodes
        return pr_scores

    def generate_private_synthetic_graph(
            self,
            dataset_name: str,
            data_root: str = "./data"
    ) -> Tuple[nx.Graph, Dict[str, float]]:
        """
        生成差分隐私保护的合成图

        Args:
            dataset_name: 原始数据集名称
            data_root: 数据根目录

        Returns:
            合成图对象 + 算法元信息（隐私预算、得分等）
        """
        # 1. 加载原始数据集
        dataset = GraphDataset(data_root=data_root)
        original_graph = dataset.load_dataset(dataset_name)
        num_nodes = original_graph.number_of_nodes()

        # 2. 计算深度PageRank得分
        pr_scores = self.compute_deep_pagerank(original_graph)

        # 3. 差分隐私处理：裁剪 + 加噪（修复核心：调用导入的clip_values，而非self.clip_values）
        pr_scores_clipped = clip_values(  # 这里去掉self.！！！
            values=pr_scores,
            clip_min=self.clip_min,  # 用类的属性传参
            clip_max=self.clip_max
        )
        # 加噪（调用全局add_laplace_noise）
        pr_scores_private = add_laplace_noise(
            values=pr_scores_clipped,
            epsilon=self.epsilon,
            sensitivity=1.0
        )

        # 4. 基于加噪后的得分生成合成图（原论文Top-K逻辑）
        synthetic_graph = nx.Graph()
        synthetic_graph.add_nodes_from(range(num_nodes))

        # 原论文核心：保留Top-K条边（K=原始图边数，保证边数匹配）
        original_num_edges = original_graph.number_of_edges()
        # 1. 提取所有节点对的得分（上三角矩阵，避免重复加边）
        edge_scores = []
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                edge_scores.append((i, j, pr_scores_private[i][j]))

        # 2. 按得分降序排序，取Top-K条边（K=原始图边数）
        edge_scores_sorted = sorted(edge_scores, key=lambda x: x[2], reverse=True)
        top_k_edges = edge_scores_sorted[:original_num_edges]

        # 3. 添加Top-K边到合成图
        for u, v, _ in top_k_edges:
            synthetic_graph.add_edge(u, v)

        # 5. 记录元信息
        meta_info = {
            "epsilon": self.epsilon,
            "alpha": self.alpha,
            "original_num_edges": original_graph.number_of_edges(),
            "synthetic_num_edges": synthetic_graph.number_of_edges(),
            "edge_threshold": edge_threshold
        }

        return synthetic_graph, meta_info