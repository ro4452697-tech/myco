"""
PrivDPR 项目一键运行脚本（毕业设计答辩演示专用）
适配：.txt文件直接放在data根目录（如data/cora.txt），无子目录结构
"""
import os
# 设置日志级别：
# '0' = 显示所有信息（默认）
# '1' = 过滤掉 INFO（也就是你刚才问的那两个提示）
# '2' = 过滤掉 WARNING（警告）
# '3' = 过滤掉 ERROR（只显示致命错误）
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 建议设置为 '2'
import numpy as np
import tensorflow as tf
import networkx as nx

# 导入项目核心模块
from src.data.dataset import GraphDataset
from src.model.priv_dpr import PrivDPR
from src.model.dp_utils import add_gaussian_noise, clip_values, add_laplace_noise
from src.data.graph_util import extract_graph_features, train_test_split_edges
from src.evaluation.metrics import (
    compute_graph_metrics,
    compute_mre,
    compute_link_prediction_auc  # 新增这行
)
from src.evaluation.plot_util import (
    plot_graph_structure_comparison,
    plot_degree_distribution_comparison,
    plot_metric_vs_epsilon
)

# ===================== 全局配置（适配data根目录的.txt文件） =====================
# 数据配置：你的.txt文件直接放在data根目录，比如 ./data/cora.txt
DATA_ROOT = "./data"  # 数据集根目录
TARGET_DATASET = "cora"  # 本次运行的目标数据集（对应data/cora.txt）
# 只保留你实际有的数据集（删除chicago/p2p等不存在的）
SUPPORTED_DATASETS = ["cora", "citeseer"]  # 根据你的实际文件修改

# 模型配置
PAGERANK_ALPHA = 0.85  # PageRank阻尼系数（原论文值）
HIDDEN_DIM = 64  # 深度PageRank隐藏层维度
EPOCHS = 50  # 模型训练轮数
BATCH_SIZE = 32  # 批次大小

# 差分隐私配置
EPSILON_LIST = [0.1, 0.8, 1.6, 3.2]  # 毕设要求的隐私预算范围
DELTA = 1e-5  # 松弛参数（原论文值）
CLIP_MIN = 0.0  # 梯度裁剪最小值
CLIP_MAX = 1.0  # 梯度裁剪最大值

# 结果保存配置
RESULTS_DIR = "./results"  # 可视化结果保存目录
SEED = 42  # 固定随机种子（保证可复现）


# ===================== 先修改GraphDataset类（适配根目录.txt） =====================
# 重写数据集加载逻辑，适配data根目录的.txt文件（替代原src/data/dataset.py）
class AdaptedGraphDataset:
    """适配data根目录.txt文件的数据集加载器（无分目录）"""

    def __init__(self, data_root: str = "./data"):
        self.data_root = data_root
        self._check_data_root()

    def _check_data_root(self) -> None:
        """检查数据根目录是否存在"""
        if not os.path.exists(self.data_root):
            raise FileNotFoundError(f"数据根目录不存在: {self.data_root}")

    def load_dataset(self, dataset_name: str) -> nx.Graph:
        """
        加载指定的图数据集（适配data根目录的.txt文件，如./data/cora.txt）

        Args:
            dataset_name: 数据集名称（如cora，对应cora.txt）

        Returns:
            加载后的networkx图对象
        """
        # 拼接.txt文件路径（直接在data根目录找）
        txt_path = os.path.join(self.data_root, f"{dataset_name}.txt")

        # 检查文件是否存在
        if not os.path.exists(txt_path):
            raise FileNotFoundError(f"数据集文件不存在: {txt_path}")

        # 加载带权重的边列表（核心逻辑）
        graph = nx.Graph()
        with open(txt_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                # 去除空白字符并分割
                parts = line.strip().split()
                if len(parts) != 3:
                    raise ValueError(f"第{line_num}行格式错误（需3列：源节点 目标节点 权重）: {line}")
                # 转换为整数节点ID（忽略权重）
                try:
                    u = int(parts[0])
                    v = int(parts[1])
                    graph.add_edge(u, v)
                except ValueError:
                    raise ValueError(f"第{line_num}行节点ID不是整数: {line}")

        # 检查图的完整性
        if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
            raise RuntimeError(f"加载的 {dataset_name} 数据集为空图")

        print(f"成功加载 {dataset_name} 数据集：节点数={graph.number_of_nodes()}，边数={graph.number_of_edges()}")
        return graph

    def get_graph_info(self, graph: nx.Graph) -> dict:
        """获取图的基本信息"""
        return {
            "num_nodes": graph.number_of_nodes(),
            "num_edges": graph.number_of_edges(),
            "avg_degree": 2 * graph.number_of_edges() / graph.number_of_nodes()
        }


# ===================== 工具函数 =====================
def set_random_seed(seed: int = SEED):
    """设置所有随机种子，确保实验可复现"""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)



# ===================== 核心运行逻辑 =====================
def main():
    # 1. 初始化配置
    set_random_seed()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 60)
    print(f"开始运行 PrivDPR 算法（目标数据集：{TARGET_DATASET}）")
    print("=" * 60)

    # 2. 加载原始图数据集（使用适配后的加载器）
    try:
        dataset_loader = AdaptedGraphDataset(data_root=DATA_ROOT)
        original_graph = dataset_loader.load_dataset(TARGET_DATASET)
        original_graph_info = dataset_loader.get_graph_info(original_graph)
        print(f"\n✅ 原始图加载完成：")
        print(f"   - 节点数：{original_graph_info['num_nodes']}")
        print(f"   - 边数：{original_graph_info['num_edges']}")
        print(f"   - 平均度：{original_graph_info['avg_degree']:.4f}")
    except Exception as e:
        print(f"\n❌ 数据集加载失败：{e}")
        return

    # 3. 遍历不同隐私预算ε，生成合成图并评估
    experiment_results = {}
    for epsilon in EPSILON_LIST:
        print(f"\n--- 开始处理隐私预算 ε = {epsilon} ---")

        # 3.1 初始化PrivDPR模型
        priv_dpr_model = PrivDPR(
            epsilon=epsilon,
            alpha=PAGERANK_ALPHA,
            hidden_dim=HIDDEN_DIM,
            clip_min=CLIP_MIN,
            clip_max=CLIP_MAX
        )

        # 3.2 生成合成图（注意：这里需要修改generate_private_synthetic_graph的数据集加载逻辑）
        # 临时替换模型内的数据集加载，适配根目录.txt
        try:
            # 手动加载原始图（避免模型内部再次调用旧的数据集加载）
            # 重新计算深度PageRank
            pr_scores = priv_dpr_model.compute_deep_pagerank(original_graph)
            # 差分隐私处理
            pr_scores_clipped = clip_values(pr_scores, CLIP_MIN, CLIP_MAX)
            pr_scores_private = add_laplace_noise(pr_scores_clipped, epsilon)
            # 生成合成图
            synthetic_graph = nx.Graph()
            synthetic_graph.add_nodes_from(original_graph.nodes())
            edge_threshold = np.mean(pr_scores_private)
            num_nodes = original_graph.number_of_nodes()
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    if pr_scores_private[i][j] > edge_threshold:
                        synthetic_graph.add_edge(i, j)
            # 构造元信息
            meta_info = {
                "epsilon": epsilon,
                "alpha": PAGERANK_ALPHA,
                "original_num_edges": original_graph.number_of_edges(),
                "synthetic_num_edges": synthetic_graph.number_of_edges(),
                "edge_threshold": edge_threshold
            }
            print(f"   ✅ 合成图生成完成（边数：{synthetic_graph.number_of_edges()}）")
        except Exception as e:
            print(f"   ❌ 合成图生成失败：{e}")
            continue

        # 3.3 评估合成图质量
        graph_metrics = compute_graph_metrics(original_graph, synthetic_graph)
        # 计算MRE
        original_degrees = [d for _, d in original_graph.degree()]
        synthetic_degrees = [d for _, d in synthetic_graph.degree()]
        mre_value = compute_mre(np.array(original_degrees), np.array(synthetic_degrees))
        graph_metrics["MRE"] = mre_value

        # 计算链路预测AUC
        try:
            train_graph, _, test_edges = train_test_split_edges(original_graph, test_ratio=0.2)
            auc_value = compute_link_prediction_auc(train_graph, test_edges)
            graph_metrics["Link_Prediction_AUC"] = auc_value
        except:
            auc_value = -1.0
            graph_metrics["Link_Prediction_AUC"] = auc_value

        # 保存结果
        experiment_results[epsilon] = {
            "meta_info": meta_info,
            "metrics": graph_metrics
        }
        print(f"   ✅ 评估完成：")
        print(f"      - MRE（平均相对误差）：{mre_value:.4f}")
        print(f"      - 链路预测AUC：{auc_value:.4f}")
        print(f"      - 度分布MSE：{graph_metrics['degree_distribution_mse']:.4f}")

    # 4. 生成可视化结果
    print(f"\n--- 开始生成可视化结果 ---")
    # 4.1 图结构对比（ε=1.0）
    if 1.0 in experiment_results:
        # 重新生成ε=1.0的合成图
        priv_dpr_vis = PrivDPR(epsilon=1.0, alpha=PAGERANK_ALPHA)
        pr_scores_vis = priv_dpr_vis.compute_deep_pagerank(original_graph)
        pr_scores_vis_clipped = clip_values(pr_scores_vis, CLIP_MIN, CLIP_MAX)
        pr_scores_vis_private = add_laplace_noise(pr_scores_vis_clipped, 1.0)
        synthetic_graph_vis = nx.Graph()
        synthetic_graph_vis.add_nodes_from(original_graph.nodes())
        edge_threshold_vis = np.mean(pr_scores_vis_private)
        num_nodes = original_graph.number_of_nodes()
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if pr_scores_vis_private[i][j] > edge_threshold_vis:
                    synthetic_graph_vis.add_edge(i, j)
        # 绘制图表
        plot_graph_structure_comparison(
            original_graph,
            synthetic_graph_vis,
            save_path=f"{RESULTS_DIR}/{TARGET_DATASET}_graph_structure.png",
            num_nodes_to_plot=50
        )
        plot_degree_distribution_comparison(
            original_graph,
            synthetic_graph_vis,
            save_path=f"{RESULTS_DIR}/{TARGET_DATASET}_degree_dist.png"
        )

    # 4.2 MRE对比曲线
    mre_values = {
        "PrivDPR": [experiment_results[eps]["metrics"]["MRE"] for eps in EPSILON_LIST]
    }
    plot_metric_vs_epsilon(
        epsilon_list=EPSILON_LIST,
        metric_values=mre_values,
        metric_name="MRE (Lower is Better)",
        save_path=f"{RESULTS_DIR}/{TARGET_DATASET}_mre_vs_epsilon.png"
    )

    # 5. 输出实验总结
    print(f"\n" + "=" * 60)
    print(f"实验完成！结果汇总（{TARGET_DATASET}）")
    print("=" * 60)
    print(f"{'ε值':<8} {'MRE':<10} {'AUC':<10} {'合成图边数':<12}")
    print("-" * 60)
    for eps in EPSILON_LIST:
        if eps in experiment_results:
            metrics = experiment_results[eps]["metrics"]
            meta = experiment_results[eps]["meta_info"]
            print(
                f"{eps:<8.1f} {metrics['MRE']:<10.4f} {metrics['Link_Prediction_AUC']:<10.4f} {meta['synthetic_num_edges']:<12d}")
    print(f"\n📁 所有可视化结果已保存至：{RESULTS_DIR}")


# ===================== 运行入口 =====================
if __name__ == "__main__":
    main()