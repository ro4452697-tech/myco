from typing import Dict, List, Union
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from src.evaluation.metrics import compute_graph_metrics

# 设置全局绘图样式（论文风格）
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300


def plot_metric_vs_epsilon(
        epsilon_list: List[float],
        metric_values: Dict[str, List[float]],
        metric_name: str,
        save_path: str = "./results/metric_vs_epsilon.png"
) -> None:
    """
    绘制「隐私预算ε vs 评估指标」曲线（核心对比图）

    Args:
        epsilon_list: 隐私预算列表（如[0.1, 0.8, 1.6, 3.2]）
        metric_values: 不同方法的指标值，格式：{方法名: [指标值列表]}
        metric_name: 指标名称（如"MRE"、"AUC"、"F1"）
        save_path: 图片保存路径
    """
    plt.figure(figsize=(8, 5))

    # 定义颜色和线型（区分不同方法）
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"]
    linestyles = ["-", "--", "-.", ":"]
    methods = list(metric_values.keys())

    for i, method in enumerate(methods):
        values = metric_values[method]
        plt.plot(
            epsilon_list, values,
            label=method,
            color=colors[i % len(colors)],
            linestyle=linestyles[i % len(linestyles)],
            linewidth=2,
            marker="o",
            markersize=6
        )

    # 图表美化
    plt.xlabel("Privacy Budget (ε)", fontsize=14)
    plt.ylabel(metric_name, fontsize=14)
    plt.title(f"{metric_name} vs Privacy Budget", fontsize=16, pad=15)
    plt.grid(True, alpha=0.3, linestyle="-")
    plt.legend(loc="best", frameon=True, shadow=True)
    plt.tight_layout()

    # 保存图片
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_graph_structure_comparison(
        original_graph: nx.Graph,
        synthetic_graph: nx.Graph,
        save_path: str = "./results/graph_comparison.png",
        num_nodes_to_plot: int = 50
) -> None:
    """
    可视化对比原始图和合成图的结构（随机采样节点）

    Args:
        original_graph: 原始图
        synthetic_graph: 合成图
        save_path: 图片保存路径
        num_nodes_to_plot: 采样节点数（避免节点过多导致图混乱）
    """
    # 随机采样节点（保证两张图采样相同节点）
    all_nodes = list(original_graph.nodes())
    np.random.shuffle(all_nodes)
    sample_nodes = all_nodes[:num_nodes_to_plot]

    # 子图提取
    original_subgraph = original_graph.subgraph(sample_nodes)
    synthetic_subgraph = synthetic_graph.subgraph(sample_nodes)

    # 绘图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 原始图
    pos = nx.spring_layout(original_subgraph, seed=42)
    nx.draw_networkx_nodes(original_subgraph, pos, ax=ax1, node_size=100, node_color="#2E86AB", alpha=0.8)
    nx.draw_networkx_edges(original_subgraph, pos, ax=ax1, alpha=0.5, edge_color="#000000")
    ax1.set_title("Original Graph", fontsize=14)
    ax1.axis("off")

    # 合成图
    nx.draw_networkx_nodes(synthetic_subgraph, pos, ax=ax2, node_size=100, node_color="#F18F01", alpha=0.8)
    nx.draw_networkx_edges(synthetic_subgraph, pos, ax=ax2, alpha=0.5, edge_color="#000000")
    ax2.set_title("Synthetic Graph (PrivDPR)", fontsize=14)
    ax2.axis("off")

    # 保存
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_degree_distribution_comparison(
        original_graph: nx.Graph,
        synthetic_graph: nx.Graph,
        save_path: str = "./results/degree_dist.png"
) -> None:
    """
    对比原始图和合成图的度分布（核心评估可视化）

    Args:
        original_graph: 原始图
        synthetic_graph: 合成图
        save_path: 图片保存路径
    """
    # 计算度分布
    original_degrees = np.array([d for n, d in original_graph.degree()])
    synthetic_degrees = np.array([d for n, d in synthetic_graph.degree()])

    # 计算最大度（对齐bins）
    max_degree = max(np.max(original_degrees), np.max(synthetic_degrees))
    bins = np.arange(0, max_degree + 2)

    # 绘图
    plt.figure(figsize=(8, 5))
    plt.hist(original_degrees, bins=bins, alpha=0.6, label="Original", color="#2E86AB", density=True)
    plt.hist(synthetic_degrees, bins=bins, alpha=0.6, label="Synthetic", color="#F18F01", density=True)

    plt.xlabel("Node Degree", fontsize=14)
    plt.ylabel("Density", fontsize=14)
    plt.title("Degree Distribution Comparison", fontsize=16, pad=15)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()

    # 保存
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_experiment_summary(
        results: Dict[str, Dict[float, Dict[str, float]]],
        save_dir: str = "./results/"
) -> None:
    """
    批量生成实验总结图表（一键生成所有核心可视化）

    Args:
        results: 实验结果字典，格式：{方法名: {ε值: {指标名: 指标值}}}
        save_dir: 保存目录
    """
    # 提取ε列表（所有方法共用）
    epsilon_list = sorted(list(next(iter(results.values())).keys()))

    # 1. MRE对比图
    mre_values = {method: [results[method][eps]["MRE"] for eps in epsilon_list] for method in results}
    plot_metric_vs_epsilon(epsilon_list, mre_values, "MRE", f"{save_dir}/mre_vs_epsilon.png")

    # 2. AUC对比图
    auc_values = {method: [results[method][eps]["Link_Prediction_AUC"] for eps in epsilon_list] for method in results}
    plot_metric_vs_epsilon(epsilon_list, auc_values, "Link Prediction AUC", f"{save_dir}/auc_vs_epsilon.png")

    # 3. F1对比图
    f1_values = {method: [results[method][eps]["Node_Classification_F1"] for eps in epsilon_list] for method in results}
    plot_metric_vs_epsilon(epsilon_list, f1_values, "Node Classification F1", f"{save_dir}/f1_vs_epsilon.png")
    print(f"所有总结图表已保存至：{save_dir}")