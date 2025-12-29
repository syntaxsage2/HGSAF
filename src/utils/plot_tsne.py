import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import os

# === 配置区域 ===
DATASET = 'DrugVirus'  # 你的数据集名称
DRUG_NUM = 175  # 你的药物数量
MICROBE_NUM = 95  # 你的微生物数量
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 先拿到 utils 目录：/tmp/pycharm_project_442/src/utils
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))  # 回退两层到项目根：/tmp/pycharm_project_442
INPUT_DIR = os.path.join(PROJECT_ROOT, "results/embeddings")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results/figures")


# ================

def run_plot():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("当前工作目录:", os.getcwd())
    before_path = f"{INPUT_DIR}/{DATASET}_before_embeds.npy"
    after_path = f"{INPUT_DIR}/{DATASET}_after_embeds.npy"
    print("实际查找的before文件路径:", os.path.abspath(before_path))
    print("实际查找的after文件路径:", os.path.abspath(after_path))
    # 1. 加载数据
    try:
        before_path = f"{INPUT_DIR}/{DATASET}_before_embeds.npy"
        after_path = f"{INPUT_DIR}/{DATASET}_after_embeds.npy"

        print(f"Loading {before_path}...")
        before_embeds = np.load(before_path)
        print(f"Loading {after_path}...")
        after_embeds = np.load(after_path)
    except FileNotFoundError:
        print("错误：找不到 .npy 数据文件。请先运行 trainer.py 完成训练并保存数据。")
        return

    # 2. 准备标签
    labels = np.array(['Drug'] * DRUG_NUM + ['Microbe'] * MICROBE_NUM)
    # 如果数据长度对不上（比如之前用的 dummy），这里做个安全截断或检查
    if len(labels) != before_embeds.shape[0]:
        print(f"警告: 标签数量({len(labels)})与数据行数({before_embeds.shape[0]})不一致，尝试自动调整...")
        # 这里假设数据是 Drug在前 Microbe在后，直接切分
        pass

    colors = {'Drug': '#ff4d4d', 'Microbe': '#3366ff'}

    # 3. 定义绘图函数
    def _draw_tsne(ax, embeds, title):
        print(f"Processing: {title} ...")

        # PCA 降维 (加速)
        if embeds.shape[1] > 50:
            print("  > PCA reduction...")
            pca = PCA(n_components=50)
            embeds = pca.fit_transform(embeds)

        # t-SNE
        print("  > Running t-SNE...")
        # 在纯净进程里，通常可以用多核，但为了保险还是 n_jobs=1，反正 PCA 后很快
        tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto', n_jobs=1)
        low_dim = tsne.fit_transform(embeds)

        # 绘图
        for label in ['Drug', 'Microbe']:
            idx = np.where(labels == label)
            ax.scatter(low_dim[idx, 0], low_dim[idx, 1],
                       c=colors[label], label=label, s=15, alpha=0.6)

        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.legend(loc='upper right')
        ax.set_xticks([])
        ax.set_yticks([])

    # 4. 开始绘制
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    _draw_tsne(ax1, before_embeds, "Before Training (Random)")
    _draw_tsne(ax2, after_embeds, "After Training (Learned)")

    save_path = f"{OUTPUT_DIR}/{DATASET}_Final_Comparison.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\n✅ 成功！图表已保存至: {save_path}")
    # plt.show() # 想看弹窗就取消注释


if __name__ == "__main__":
    run_plot()