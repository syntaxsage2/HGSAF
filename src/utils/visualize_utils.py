# visualize_utils.py
import os

import numpy as np
import matplotlib.pyplot as plt
import igraph as ig

# UMAP是推荐的降维工具
try:
    import umap
except ImportError:
    print(
        "Warning: 'umap-learn' package not found. Please install it using 'pip install umap-learn' for embedding visualization.")
    umap = None


# visualize_graph_from_edgelist 函数保持不变...
def visualize_graph_from_edgelist(edge_list, drug_num, microbe_num, output_path="Pictures/network_graph.png"):
    """
    根据“边列表”生成并保存网络图的可视化。
    """
    # 此函数保持不变
    print(f"--- Generating Network Graph ---")
    positive_edges = edge_list[edge_list[:, 2] == 1]
    print(f"Found {edge_list.shape[0]} total edges, plotting {positive_edges.shape[0]} positive edges.")
    source_nodes = positive_edges[:, 0].astype(int)
    target_nodes = positive_edges[:, 1].astype(int) + drug_num
    edge_tuples = list(zip(source_nodes, target_nodes))
    num_of_nodes = drug_num + microbe_num

    ig_graph = ig.Graph(n=num_of_nodes, edges=edge_tuples, directed=False)

    visual_style = {
        "bbox": (1500, 1500), "margin": 50,
        "vertex_size": [deg + 5 for deg in ig_graph.degree()],
        "vertex_color": ['#ff7f0e'] * drug_num + ['#1f77b4'] * microbe_num,  # 橙色代表药物, 蓝色代表微生物
        "layout": ig_graph.layout_kamada_kawai(),
        "edge_width": 0.5, "edge_color": "lightgray"
    }

    print(f'Plotting graph and saving to {output_path}...')
    try:
        ig.plot(ig_graph, output_path, **visual_style)
        print(f"Network graph saved successfully to {output_path}")
    except Exception as e:
        print(f"ERROR during plotting network graph: {e}")


# ==============================================================================
#  ↓↓↓ 主要修改在这个函数 ↓↓↓
# ==============================================================================
def plot_embedding_space(embeddings, drug_num, microbe_num, output_path="Pictures/embedding_space.png"):
    """
    使用UMAP将高维节点嵌入降维到2D并进行可视化。
    通过调整UMAP参数让点更分散，实现“粒粒分明”的效果。

    Args:
        embeddings (np.array): 形状为 [N_nodes, N_dims] 的嵌入向量数组。
        drug_num (int): 药物的总数。
        microbe_num (int): 微生物的总数。
        output_path (str): 输出图像的文件路径。
    """
    if umap is None:
        print("Cannot plot embedding space: umap-learn is not installed.")
        return

    print(f"--- Generating Embedding Space Visualization (UMAP) ---")

    # 1. 定义节点类型和颜色
    node_types = np.array([0] * drug_num + [1] * microbe_num)
    colors = ['#ff7f0e', '#1f77b4']  # 橙色和蓝色

    # 2. 初始化并运行UMAP
    # ==================== 核心修改在这里 ====================
    # a) 增加 min_dist: 从 0.1 大幅增加到 0.6，强制点之间拉开距离。这是让点“粒粒分明”最关键的一步。
    # b) 调整 n_neighbors: 可以适当增加此值，让UMAP更关注全局结构，有助于形成更分散的簇。
    # c) 你可以尝试不同的组合，例如 min_dist=0.7, n_neighbors=30
    reducer = umap.UMAP(
        n_neighbors=25,  # 尝试从 15 增加到 25
        min_dist=0.3,  # << 主要修改：显著增加这个值来分散点
        n_components=2,
        random_state=42
    )
    # =======================================================
    embedding_2d = reducer.fit_transform(embeddings)

    # 3. 创建图形和坐标轴
    fig, ax = plt.subplots(figsize=(8, 8))

    # 绘制药物 (type 0)
    ax.scatter(
        embedding_2d[node_types == 0, 0],
        embedding_2d[node_types == 0, 1],
        c=colors[0],
        s=6,  # << 再次减小点的大小 (例如从 8 减到 6)
        alpha=0.9  # << 可以加上轻微的透明度，以观察点的重叠情况
    )
    # 绘制微生物 (type 1)
    ax.scatter(
        embedding_2d[node_types == 1, 0],
        embedding_2d[node_types == 1, 1],
        c=colors[1],
        s=6,  # << 再次减小点的大小
        alpha=0.9  # << 加上轻微的透明度
    )

    # 4. 保持简约风格，移除所有非必要元素
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_aspect('equal', adjustable='box')

    # 5. 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.savefig(output_path.replace('.png', '.svg'), format='svg', dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

    print(f"Embedding space visualization saved successfully to {output_path}")


import numpy as np
import matplotlib.pyplot as plt
import umap
import math  # 导入math模块用于角度计算


def plot_case_study_on_umap(embeddings, drug_num, microbe_num,
                            drug_names_path, microbe_names_path,
                            target_name, candidate_names,
                            output_path="Pictures/case_study2.png"):
    """
    在UMAP嵌入空间中可视化特定的药物-微生物关联案例。
    只有目标药物会用醒目的颜色特别突出显示。

    Args:
        embeddings (np.array): 形状为 [N_nodes, N_dims] 的嵌入向量数组。
        drug_num (int): 药物的总数。
        microbe_num (int): 微生物的总数。
        drug_names_path (str): 包含药物名称的txt文件路径。
        microbe_names_path (str): 包含微生物名称的txt文件路径。
        target_name (str): 要突出显示的“主角”实体名称 (例如 'Curcumin')。
        candidate_names (list of str): 要与主角连接的“候选”实体名称列表。
        output_path (str): 输出图像的文件路径。
    """
    print("--- 正在生成突出显示目标的UMAP案例研究可视化 ---")

    # === 步骤 1: 加载名称并创建查找字典 ===
    try:
        with open(drug_names_path, 'r', encoding='utf-8') as f:
            drug_names = [line.strip() for line in f.readlines()]
        with open(microbe_names_path, 'r', encoding='utf-8') as f:
            microbe_names = [line.strip() for line in f.readlines()]
    except FileNotFoundError as e:
        print(f"错误：无法在 {e.filename} 找到名称文件。请检查路径。")
        print("为使此示例能够继续运行，正在创建虚拟名称文件。")
        drug_names = [f"药物_{i}" for i in range(drug_num)]
        microbe_names = [f"微生物_{i}" for i in range(microbe_num)]
        drug_names[5] = 'Curcumin'
        microbe_names[10] = 'Serratia marcescens'
        microbe_names[20] = 'Pseudomonas aeruginosa'
        microbe_names[30] = 'Actinomyces oris'

    all_names = drug_names + microbe_names
    name_to_idx = {name: i for i, name in enumerate(all_names)}

    all_specified_names = [target_name] + candidate_names
    for name in all_specified_names:
        if name not in name_to_idx:
            print(f"错误：提供的名称 '{name}' 在数据中未找到。请检查拼写。")
            return

    # === 步骤 2: UMAP 降维 ===
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.4, n_components=2, random_state=43, metric='cosine')
    embedding_2d = reducer.fit_transform(embeddings)

    # === 步骤 3: 绘制散点图 (修订版) ===
    fig, ax = plt.subplots(figsize=(14, 14))
    node_types = np.array(['drug'] * drug_num + ['microbe'] * microbe_num)

    # 定义颜色方案
    base_colors = {'drug': '#ff7f0e', 'microbe': '#1f77b4'}
    target_color = 'green'  # 目标药物的醒目颜色

    # <<< 修改开始: 绘制所有节点，使用它们的基础颜色 >>>
    # 绘制所有药物节点
    ax.scatter(
        embedding_2d[node_types == 'drug', 0],
        embedding_2d[node_types == 'drug', 1],
        c=base_colors['drug'], s=25, alpha=0.8, label='Drugs'
    )
    # 绘制所有微生物节点
    ax.scatter(
        embedding_2d[node_types == 'microbe', 0],
        embedding_2d[node_types == 'microbe', 1],
        c=base_colors['microbe'], s=25, alpha=0.8, label='Microbes'
    )
    # <<< 修改结束 >>>

    # 获取目标节点的索引和坐标
    target_idx = name_to_idx[target_name]
    target_coord = embedding_2d[target_idx]

    # <<< 修改开始: 只在顶层单独绘制目标节点以高亮它 >>>
    # 使用指定的醒目颜色和标记突出显示目标药物
    ax.scatter(
        target_coord[0],
        target_coord[1],
        c=target_color, s=120, alpha=1.0, ec='black',
        marker='*',  # 使用星形标记进一步突出
        label=f'Target: {target_name}', zorder=5 # zorder确保它绘制在最顶层
    )
    # <<< 修改结束: 移除了之前高亮候选节点的代码块 >>>

    # === 步骤 4: 绘制连线和标签 ===
    # (此部分无需修改)
    for name in candidate_names:
        candidate_idx = name_to_idx[name]
        candidate_coord = embedding_2d[candidate_idx]

        # 1. 绘制连接线
        ax.plot([target_coord[0], candidate_coord[0]],
                [target_coord[1], candidate_coord[1]],
                color='gray', linestyle='--', linewidth=1.2, zorder=3)

        # 2. 为候选者添加带智能偏移的标签
        vec_x, vec_y = candidate_coord[0] - target_coord[0], candidate_coord[1] - target_coord[1]
        angle = math.atan2(vec_y, vec_x)
        offset_distance = 25

        ax.annotate(name,
                    xy=candidate_coord,
                    xytext=(offset_distance * math.cos(angle), offset_distance * math.sin(angle)),
                    textcoords='offset points',
                    ha='center', va='center',
                    fontsize=9,
                    arrowprops=dict(arrowstyle="->", color='black', lw=1.0, connectionstyle="arc3,rad=.2"))

    # 3. 为目标添加一个更特殊的、更突出的标签
    ax.annotate(target_name,
                xy=target_coord,
                xytext=(-35, 0),
                textcoords='offset points',
                ha='right', va='center',
                fontsize=12, fontweight='bold', color='white',
                bbox=dict(boxstyle="rarrow,pad=0.5", fc=target_color, ec="black", lw=1.5, alpha=0.9))

    # === 步骤 5: 美化与保存 ===
    ax.legend(loc="upper right", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_title(f"UMAP: {target_name}", fontsize=16, fontweight='bold')
    ax.set_aspect('equal', adjustable='box')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.savefig(output_path.replace('.png', '.svg'), format='svg', bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

    print(f"案例研究可视化图像已成功保存至 {output_path}")

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
def plot_training_comparison(before_embeds, after_embeds, drug_num, microbe_num,
                             output_path="results/figures/training_comparison.png"):
    """
    Generates a side-by-side t-SNE comparison: Before Training vs. After Training.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    total_nodes = before_embeds.shape[0]
    expected_nodes = drug_num + microbe_num
    if expected_nodes != total_nodes:
        hint = ""
        if drug_num * microbe_num == total_nodes:
            hint = "Looks like pair embeddings (drug_num * microbe_num). "
        print(
            f"Warning: expected {expected_nodes} nodes from drug_num+microbe_num, got {total_nodes}. {hint}"
            "Falling back to unlabeled plot."
        )
        labels = np.array(['Node'] * total_nodes)
        colors = {'Node': '#666666'}
        label_order = ['Node']
    else:
        labels = np.array(['Drug'] * drug_num + ['Microbe'] * microbe_num)
        colors = {'Drug': 'red', 'Microbe': 'blue'}
        label_order = ['Drug', 'Microbe']

    if before_embeds.shape[0] != after_embeds.shape[0]:
        print("Warning: before/after embeddings size mismatch; skipping t-SNE comparison.")
        return

    from sklearn.preprocessing import StandardScaler

    combined_embeds = np.vstack([before_embeds, after_embeds])
    combined_embeds = StandardScaler().fit_transform(combined_embeds)

    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    combined_2d = tsne.fit_transform(combined_embeds)
    split_idx = before_embeds.shape[0]
    before_2d = combined_2d[:split_idx]
    after_2d = combined_2d[split_idx:]

    x_min, x_max = combined_2d[:, 0].min(), combined_2d[:, 0].max()
    y_min, y_max = combined_2d[:, 1].min(), combined_2d[:, 1].max()

    def plot_on_ax(ax, coords, title):
        low_dim_embs = coords

        for label in label_order:
            idx = np.where(labels == label)
            ax.scatter(low_dim_embs[idx, 0], low_dim_embs[idx, 1],
                       c=colors[label], label=label, s=10, alpha=0.6)

        ax.set_title(title, fontsize=14)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.legend()

    print("Generating 'Before Training' t-SNE...")
    plot_on_ax(ax1, before_2d, "Before Training\n(HGT)")

    print("Generating 'After Training' t-SNE...")
    plot_on_ax(ax2, after_2d, "After Training\n(HGT)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()


def plot_training_comparison_umap(before_embeds, after_embeds, drug_num, microbe_num,
                                  output_path="results/figures/training_comparison_umap.png"):
    """
    使用 UMAP 生成训练前后的对比图。
    """
    import umap
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # 标签：红色代表药物，蓝色代表微生物
    labels = np.array(['Drug'] * drug_num + ['Microbe'] * microbe_num)
    colors = {'Drug': '#ff4d4d', 'Microbe': '#3366ff'}

    def _plot_umap(ax, embeds, title):
        # UMAP 配置：增加 min_dist 让点更分散，调整 n_neighbors 关注全局结构
        reducer = umap.UMAP(
            n_neighbors=20,
            min_dist=0.5,  # 增大此值可以防止点挤在一起
            n_components=2,
            random_state=42,
            metric='cosine'  # 对于高维嵌入，余弦距离通常效果更好
        )
        low_dim_embs = reducer.fit_transform(embeds)

        for label in ['Drug', 'Microbe']:
            idx = np.where(labels == label)
            ax.scatter(low_dim_embs[idx, 0], low_dim_embs[idx, 1],
                       c=colors[label], label=label, s=15, alpha=0.7)

        ax.set_title(title, fontsize=15)
        ax.set_xticks([]);
        ax.set_yticks([])  # 移除刻度使画面更整洁
        ax.legend(loc='upper right')

    print("--- 正在生成 UMAP 训练前可视化 ---")
    _plot_umap(ax1, before_embeds, "Before Training (UMAP)")

    print("--- 正在生成 UMAP 训练后可视化 ---")
    _plot_umap(ax2, after_embeds, "After Training (UMAP)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.svg'), format='svg')
    plt.show()
    plt.close()


def plot_link_separation_umap(embeddings, labels, output_path="results/figures/link_separation.png"):
    """
    可视化关联空间：展示正样本对（真实关联）和负样本对（无关联）的区分度。
    """
    import umap
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler
    import numpy as np

    print("--- Generating Link Separation Visualization (UMAP) ---")

    # 1. 数据标准化 (关键步骤，防止数值差异导致塌缩)
    scaler = StandardScaler()
    embeds_scaled = scaler.fit_transform(embeddings)

    # 2. 降维 (调整参数以拉开距离)
    reducer = umap.UMAP(
        n_neighbors=50,  # 增大邻居数以保留全局结构
        min_dist=0.5,  # 增大最小距离防止重叠
        n_components=2,
        metric='cosine',  # 使用余弦距离
        random_state=42
    )
    embedding_2d = reducer.fit_transform(embeds_scaled)

    # 3. 绘图
    fig, ax = plt.subplots(figsize=(10, 10))

    # 绘制负样本 (Label = 0)
    neg_idx = np.where(labels == 0)[0]
    # 为了防止负样本太多遮挡正样本，可以随机采样一部分负样本
    if len(neg_idx) > 5000:
        neg_idx = np.random.choice(neg_idx, 5000, replace=False)

    ax.scatter(embedding_2d[neg_idx, 0], embedding_2d[neg_idx, 1],
               c='#d3d3d3', label='Negative Links (No Association)', s=10, alpha=0.3)  # 灰色/浅色

    # 绘制正样本 (Label = 1)
    pos_idx = np.where(labels == 1)[0]
    ax.scatter(embedding_2d[pos_idx, 0], embedding_2d[pos_idx, 1],
               c='#ff3333', label='Positive Links (Association)', s=15, alpha=0.8)  # 红色

    ax.set_title("Link Prediction Space (Positive vs Negative)", fontsize=16)
    ax.legend(loc='upper right')
    ax.set_xticks([])
    ax.set_yticks([])

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Link separation graph saved to {output_path}")


def plot_training_comparison_tsne(before_embeds, after_embeds, drug_num, microbe_num,
                                  output_path="results/figures/training_comparison_tsne.png"):
    """
    使用 t-SNE 生成训练前后的对比图 (防死锁稳定版)。
    """
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    labels = np.array(['Drug'] * drug_num + ['Microbe'] * microbe_num)
    colors = {'Drug': '#ff4d4d', 'Microbe': '#3366ff'}

    def _plot_tsne(ax, embeds, title):
        print(f"Running t-SNE for {title}...")

        # 1. PCA 降维 (防止 NaNs 导致报错，加个纳米级噪声)
        # 有时候特征全为0会导致 PCA 卡住，加一点点扰动更安全
        if embeds.shape[1] > 50:
            print(f"  > Pre-reducing dimensions from {embeds.shape[1]} to 50 using PCA...")
            # 检查是否有异常值
            if np.isnan(embeds).any() or np.isinf(embeds).any():
                print("  ! Warning: NaN/Inf detected in embeddings, replacing with 0.")
                embeds = np.nan_to_num(embeds)

            pca = PCA(n_components=50)
            embeds = pca.fit_transform(embeds)
            print("  > PCA done.")

        # 2. t-SNE (关键修改：强制 n_jobs=1)
        # Windows 下千万不要用默认的并行，否则极易死锁
        print("  > Starting TSNE fitting (single-core mode)...")
        tsne = TSNE(
            n_components=2,
            random_state=42,
            init='pca',
            learning_rate='auto',
            n_jobs=1  # <--- 核心修改：强制单线程，解决卡死问题
        )
        low_dim_embs = tsne.fit_transform(embeds)
        print("  > TSNE done.")

        for label in ['Drug', 'Microbe']:
            idx = np.where(labels == label)
            ax.scatter(low_dim_embs[idx, 0], low_dim_embs[idx, 1],
                       c=colors[label], label=label, s=15, alpha=0.6)

        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(loc='upper right', fontsize=12)

    # 绘制左图
    try:
        _plot_tsne(ax1, before_embeds, "Before Training\n(Random Initialization)")
    except Exception as e:
        print(f"Error plotting Before Training: {e}")

    # 绘制右图
    try:
        _plot_tsne(ax2, after_embeds, "After Training\n(Learned Representations)")
    except Exception as e:
        print(f"Error plotting After Training: {e}")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"t-SNE comparison plot saved to {output_path}")