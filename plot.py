import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from matplotlib.colors import ListedColormap
import os
import pandas as pd



def analyze_confidence(model, data, device, 
                       save_plot="./figures/confidence_distribution111.png",
                       save_csv="./figures/confidence_data111.csv"):
    """
    计算并分析模型的置信度分布（排除无标签样本），输出详细统计信息，并存储数据到 CSV 文件。

    :param model: 训练好的模型
    :param data: 图数据
    :param device: 计算设备（CPU/GPU）
    :param save_plot: 置信度直方图保存路径
    :param save_csv: 置信度数据 CSV 保存路径
    """
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_prop = fm.FontProperties(fname=font_path)  # 载入中文字体

    model.eval()
    with torch.no_grad():
        out = model(data)  # 获取模型输出
        confidences = torch.exp(out).max(dim=1).values  # 置信度 = softmax 最大值
        predictions = out.argmax(dim=1)  # 预测类别
        labels = data['domain_node'].y  # 真实标签

    # 创建掩码排除无标签样本（标签为2）
    # mask = labels != 2
    # confidences = confidences[mask]
    # predictions = predictions[mask]
    # labels = labels[mask]

    # 置信度数据（基于预测类别）
    conf_class_0 = confidences[predictions == 0].cpu().numpy()
    conf_class_1 = confidences[predictions == 1].cpu().numpy()

    # 统计数据
    stats = {
        "类别": ["0", "1"],
        "平均值": [conf_class_0.mean(), conf_class_1.mean()],
        "方差": [conf_class_0.var(), conf_class_1.var()],
        "中位数": [np.median(conf_class_0), np.median(conf_class_1)],
        "最小值": [conf_class_0.min(), conf_class_1.min()],
        "最大值": [conf_class_0.max(), conf_class_1.max()]
    }

    df_stats = pd.DataFrame(stats)
    print("\n置信度统计数据（已排除无标签样本）：")
    print(df_stats)

    # 存储 CSV 文件（自动排除无标签样本）
    df_confidence = pd.DataFrame({
        "预测类别": predictions.cpu().numpy(),
        "真实类别": labels.cpu().numpy(),
        "置信度": confidences.cpu().numpy()
    })
    os.makedirs(os.path.dirname(save_csv), exist_ok=True)
    df_confidence.to_csv(save_csv, index=False)
    print(f"置信度数据已存储至: {save_csv}")

    # 绘制直方图
    plt.figure(figsize=(8, 5))
    plt.hist(conf_class_0, bins=30, alpha=0.7, label="类别 0（蓝色）", color='#1f77b4')
    plt.hist(conf_class_1, bins=30, alpha=0.7, label="类别 1（黄色）", color='#ffcc00')

    plt.xlabel("置信度分数", fontproperties=font_prop, fontsize=12)
    plt.ylabel("样本数量", fontproperties=font_prop, fontsize=12)
    plt.title("不同预测类别的置信度分布（已排除无标签样本）", fontproperties=font_prop, fontsize=14)
    plt.legend(prop=font_prop, fontsize=12)

    # 保存图片
    os.makedirs(os.path.dirname(save_plot), exist_ok=True)
    plt.savefig(save_plot, dpi=300)
    print(f"置信度分布图已保存至: {save_plot}")

    plt.show()

def plot_tsne(
    features,
    labels,
    title="t-SNE",
    save_path=None,
    perplexity=25,
    n_iter=1500,
    learning_rate=500,
    early_exagg=4.0,
    metric='euclidean',
    init='pca',
    random_state=42,
    point_size=10,
    alpha=0.8,
    show_legend=True,
    enable_pca_preprocess=True
):

    # 输入数据标准化处理
    if isinstance(features, np.ndarray):
        embeddings = features.copy()
    else:  # 假设是PyTorch Tensor
        embeddings = features.cpu().numpy()
    
    # 可选PCA预处理（针对高维数据）
    if enable_pca_preprocess and embeddings.shape[1] > 100:
        embeddings = PCA(n_components=50).fit_transform(embeddings)
    
    # 数据标准化
    embeddings = StandardScaler().fit_transform(embeddings)
    
    # 检查perplexity合法性
    n_samples = embeddings.shape[0]
    if perplexity >= n_samples:
        raise ValueError(f"Perplexity ({perplexity}) must be < n_samples ({n_samples})")
    
    # 配置t-SNE参数（移除cmap参数）
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        learning_rate=learning_rate,
        early_exaggeration=early_exagg,
        metric=metric,
        init=init,
        random_state=random_state,
        verbose=1,
        method='barnes_hut'  # 注意：此处是正确参数名
    )
    
    # 执行降维
    tsne_results = tsne.fit_transform(embeddings)
    
    # 自定义颜色（将cmap传递给scatter）
    custom_colors = ["#001DF7", "#FF9B2B"]
    custom_cmap = ListedColormap(custom_colors)
    
    # 可视化优化
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        tsne_results[:, 0],
        tsne_results[:, 1],
        c=labels.cpu().numpy() if hasattr(labels, 'cpu') else labels,
        cmap=custom_cmap,
        s=point_size,
        alpha=alpha,
        edgecolors='w',
        linewidths=0.3
    )
    
    plt.title(title, fontsize=14, pad=20)
    plt.xticks([])
    plt.yticks([])

    if show_legend:
        handles, _ = scatter.legend_elements()
        plt.legend(
            handles,
            np.unique(labels),
            title="",
            bbox_to_anchor=(1, 1),
            loc='upper left'
        )
        # plt.colorbar(scatter, ax=plt.gca(), pad=0.02)
    
    # 保存与显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def load_test_embeddings(save_path):
    """
    加载保存的测试集特征和标签
    :param save_path: 文件路径
    :return: embeddings, labels
    # """
    embeddings = np.load(save_path + "test_embeddings2.npy")
    labels = np.load(save_path + "test_labels2.npy")


    # embeddings = np.load(save_path + "test_embeddings_init.npy")
    # labels = np.load(save_path + "test_labels_init.npy")
    return torch.tensor(embeddings), torch.tensor(labels)

# 加载测试集特征并绘制 t-SNE 图
def plot_tsne_from_saved_test_embeddings(save_path):
    """
    从保存的测试集特征中绘制 t-SNE 图
    """
    embeddings, labels = load_test_embeddings(save_path)
    plot_tsne(embeddings, labels, title="", save_path="./figures/tsne_test_cals.pdf")
    # plot_tsne(embeddings, labels, title="Test Set t-SNE", save_path="./figures/tsne_test2.png")



def plot_confidence_smoothing():
    # 模拟数据
    num_classes = 2
    base_smoothing = 0.1
    confidences = np.array([0.95, 0.6, 0.3])  # 高/中/低置信度示例
    
    # 创建画布
    fig, axes = plt.subplots(3, 2, figsize=(12, 8))
    plt.subplots_adjust(hspace=0.4, wspace=0.3)
    
    # 绘制三个示例
    for i, conf in enumerate(confidences):
        # 原始标签（假设类别0）
        orig_label = np.zeros(num_classes)
        orig_label[0] = 1.0
        
        # 计算平滑参数
        smoothing = base_smoothing * (1 - conf)
        smoothed_label = (1 - smoothing) * orig_label + smoothing / num_classes
        
        # 绘制原始标签
        axes[i,0].bar(range(num_classes), orig_label, color='skyblue', edgecolor='black')
        axes[i,0].set_title(f'Original Label\n(Confidence: {conf:.2f})')
        axes[i,0].set_ylim(0, 1.1)
        axes[i,0].set_xticks(range(num_classes))
        axes[i,0].set_xlabel('Class')
        
        # 绘制平滑后标签
        axes[i,1].bar(range(num_classes), smoothed_label, color='lightcoral', edgecolor='black')
        axes[i,1].set_title(f'Smoothed Label\n(Smoothing: {smoothing:.3f})')
        axes[i,1].set_ylim(0, 1.1) 
        axes[i,1].set_xticks(range(num_classes))
        axes[i,1].set_xlabel('Class')
        
        # 在 Axes 上添加箭头注释（修正点）
        axes[i,0].annotate('', 
                          xy=(1.1, 0.5),  # 箭头终点（相对坐标）
                          xytext=(1.5, 0.5),  # 箭头起点
                          arrowprops=dict(arrowstyle="->", lw=1.5, color='gray'),
                          xycoords='axes fraction')  # 使用 Axes 坐标系

    # 添加全局标题
    fig.suptitle("Confidence-aware Label Smoothing Process\nInput Confidence → Dynamic Smoothing → Output Label", 
                y=0.95, fontsize=14, weight='bold')
    
    plt.show()
    plt.savefig("./figures/confi.png", dpi=300, bbox_inches='tight')





# 使用训练过程中保存的测试集特征来绘制 t-SNE 图
if __name__ == "__main__":
    # 训练过程已经结束，调用该函数来绘制图像
    plot_tsne_from_saved_test_embeddings("./features")  # 根据你的保存路径修改
    # plot_confidence_smoothing()