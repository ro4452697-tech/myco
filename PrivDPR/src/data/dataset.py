from typing import Dict, List, Tuple
import os
import networkx as nx
import numpy as np


class GraphDataset:
    """图数据集加载器，适配带权重的.txt边列表格式（如cora.txt）"""

    DATASETS = ["chicago", "citeseer", "cora", "p2p"]

    def __init__(self, data_root: str = "./data"):
        self.data_root = data_root
        self._check_data_root()

    def _check_data_root(self) -> None:
        """检查数据目录是否存在"""
        if not os.path.exists(self.data_root):
            raise FileNotFoundError(f"数据根目录不存在: {self.data_root}")

        for ds in self.DATASETS:
            ds_path = os.path.join(self.data_root, ds)
            # 适配：检查数据集目录下是否有.txt文件（如cora/cora.txt）
            txt_files = [f for f in os.listdir(ds_path) if f.endswith(".txt")] if os.path.exists(ds_path) else []
            if not txt_files:
                raise FileNotFoundError(f"数据集 {ds} 目录下未找到.txt边列表文件: {ds_path}")

    def load_dataset(self, dataset_name: str) -> nx.Graph:
        """
        加载指定的图数据集（适配带权重的.txt边列表格式）

        Args:
            dataset_name: 数据集名称（chicago/citeseer/cora/p2p）

        Returns:
            加载后的networkx图对象（无权重，因为你的数据权重都是1.0）
        """
        if dataset_name not in self.DATASETS:
            raise ValueError(f"不支持的数据集，可选：{self.DATASETS}")

        # 1. 拼接数据集路径（如./data/cora/cora.txt）
        ds_dir = os.path.join(self.data_root, dataset_name)
        # 找目录下的.txt文件（默认取第一个）
        txt_file = [f for f in os.listdir(ds_dir) if f.endswith(".txt")][0]
        txt_path = os.path.join(ds_dir, txt_file)

        # 2. 加载带权重的边列表（核心适配逻辑）
        # 格式：每行 源节点 目标节点 权重，用空格分隔
        # 因为你的权重都是1.0，所以加载后忽略权重，构建无向图
        graph = nx.Graph()
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                # 去除空白字符并分割
                parts = line.strip().split()
                if len(parts) != 3:
                    raise ValueError(f"行格式错误（需3列：源节点 目标节点 权重）: {line}")
                # 转换为整数节点ID（忽略权重）
                u = int(parts[0])
                v = int(parts[1])
                graph.add_edge(u, v)

        # 3. 可选：检查图的完整性（避免空图）
        if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
            raise RuntimeError(f"加载的 {dataset_name} 数据集为空图")

        print(f"成功加载 {dataset_name} 数据集：节点数={graph.number_of_nodes()}，边数={graph.number_of_edges()}")
        return graph

    def get_graph_info(self, graph: nx.Graph) -> Dict[str, int]:
        """获取图的基本信息"""
        return {
            "num_nodes": graph.number_of_nodes(),
            "num_edges": graph.number_of_edges(),
            "avg_degree": 2 * graph.number_of_edges() / graph.number_of_nodes()
        }