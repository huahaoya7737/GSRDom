from models import TopologyAgnosticDenseLayer
import torch_geometric.transforms as T
import torch.nn.functional as F
import torch.optim as optim
from loader import DNS
import torch.nn as nn
import torch
import os
from sklearn.metrics import f1_score, classification_report, roc_auc_score, accuracy_score
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

def evaluate_model(model, data, mask_type='val'):
    """
    在指定的掩码（训练集、验证集或测试集）上评估模型的表现，返回 F1-score、精确率、召回率、ROC-AUC 和分类报告。
    :param model: 训练好的模型
    :param data: 数据集，包含节点特征和标签
    :param mask_type: 评估使用的掩码类型（'val' 或 'test'）
    :return: F1-score、精确率、召回率、ROC-AUC 和分类报告
    """
    model.eval()  # 切换模型为评估模式
    with torch.no_grad():
        # 获取模型输出的概率分布
        out = model(data)  # (num_nodes, num_classes)
        prob = torch.softmax(out, dim=-1)  # 转化为概率分布
        pred = prob.argmax(dim=-1)  # 取每个节点的最大概率的标签作为预测标签

        # 根据 mask_type 选择训练集、验证集或测试集的掩码
        if mask_type == 'val':
            mask = data['domain_node']['val_mask']
        elif mask_type == 'test':
            mask = data['domain_node']['test_mask']
        else:
            raise ValueError("Invalid mask_type. Expected 'val', or 'test'.")

        # 提取掩码范围内的真实标签和预测概率
        true_labels = data['domain_node'].y[mask].cpu()
        pred_probs = prob[mask].cpu()  # 概率分布
        pred_labels = pred[mask].cpu()  # 预测的标签

        # 计算分类指标
        macro_f1 = f1_score(true_labels, pred_labels, average='macro')
        micro_f1 = f1_score(true_labels, pred_labels, average='micro')
        cr = classification_report(true_labels, pred_labels, digits=4, output_dict=True)

        # 计算 ROC-AUC（提取正类的概率）
        roc_auc = roc_auc_score(true_labels, pred_probs[:, 1])  # pred_probs[:, 1] 是正类的概率
        # 计算准确率
        accuracy = accuracy_score(true_labels, pred_labels)
    
    return macro_f1, roc_auc, cr, accuracy, micro_f1

def calculate_similarity(features, center, top_k):
    """
    计算样本与中心点的相似性，并返回相似性最高的前 k 个样本索引。

    :param features: 样本特征 (n_samples, n_features)
    :param center: 中心点特征 (n_features,)
    :param top_k: 要选择的样本数量
    :return: 相似性最高的样本索引
    """
    # 计算余弦相似性
    similarities = F.cosine_similarity(features, center.unsqueeze(0), dim=-1)
    top_k_indices = torch.topk(similarities, top_k, largest=True).indices
    return top_k_indices


def get_major_minor_indices(data, node_type: str, device: torch.device):
    """
    找出域名节点的多数类和少数类索引。
    
    参数：
    - data: HeteroData，输入的异构图数据。
    - node_type: str，节点类型，这里应该是'domain_node'。
    - device: torch.device，设备（CPU或GPU）。
    
    返回：
    - majority_indices: torch.Tensor，多数类的索引。
    - minority_indices: torch.Tensor，少数类的索引。
    """
    # 获取域名节点的标签
    labels = data[node_type].y
    
    # 忽略标签为2的节点（无标签节点）
    valid_labels = labels[labels != 2]  # 过滤掉标签为 2 的节点

    # 计算每个有效类别的节点索引
    class_0_indices = (valid_labels == 0).nonzero(as_tuple=True)[0].to(device)
    class_1_indices = (valid_labels == 1).nonzero(as_tuple=True)[0].to(device)

    # 获取每个类别的数量
    num_class_0 = class_0_indices.size(0)
    num_class_1 = class_1_indices.size(0)

    # 找出多数类和少数类
    if num_class_0 > num_class_1:
        majority_indices = class_0_indices
        minority_indices = class_1_indices
    else:
        majority_indices = class_1_indices
        minority_indices = class_0_indices

    return majority_indices, minority_indices


def train_embedding_layer(
    data, input_dim, embed_dim, num_epochs=100, learning_rate=0.005, model_save_path=None
):
    """
    使用拓扑无关的全连接层训练特征嵌入网络，并根据验证集性能保存最佳模型。
    
    :param data: 图数据，包括节点特征、标签和掩码，例如 train_mask 和 val_mask。
    :param input_dim: 输入特征维度。
    :param embed_dim: 嵌入维度。
    :param num_epochs: 训练的轮数。
    :param learning_rate: 优化器的学习率。
    :param model_save_path: 模型保存的路径。如果为 None，则不保存。
    :return: 最优的嵌入层模型和验证集最佳性能。
    """
    # 初始化模型、优化器和损失函数
    embedding_layer = TopologyAgnosticDenseLayer(input_dim, embed_dim)
    optimizer = optim.Adam(embedding_layer.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()  # 分类任务

    best_val_loss = float('inf')  # 记录验证集上的最优损失
    best_model_state = None       # 记录最优模型状态

    # 提取训练和验证掩码
    train_mask = data['domain_node']['train_mask']
    val_mask = data['domain_node']['val_mask']

    # 提取标签
    labels = data['domain_node'].y

    # 根据掩码筛选特征和标签
    train_features = data['domain_node'].x[train_mask]  # (N_train, input_dim)
    train_labels = labels[train_mask]                  # (N_train,)
    val_features = data['domain_node'].x[val_mask]      # (N_val, input_dim)
    val_labels = labels[val_mask]                      # (N_val,)

    # 训练模型
    embedding_layer.train()
    for epoch in range(num_epochs):
        # 训练阶段
        optimizer.zero_grad()
        train_embeddings = embedding_layer(train_features)  # (N_train, embed_dim)
        train_loss = criterion(train_embeddings, train_labels)
        train_loss.backward()
        optimizer.step()

        # 验证阶段
        embedding_layer.eval()
        with torch.no_grad():
            val_embeddings = embedding_layer(val_features)  # (N_val, embed_dim)
            val_loss = criterion(val_embeddings, val_labels)

        # 打印训练和验证损失
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss.item():.4f}, Val Loss: {val_loss.item():.4f}")

        # 保存验证集性能最优的模型
        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_model_state = embedding_layer.state_dict()

    # 保存最优模型
    if model_save_path and best_model_state:
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        torch.save(best_model_state, model_save_path)
        print(f"Best model saved to {model_save_path} with Val Loss: {best_val_loss:.4f}")

    return embedding_layer, best_val_loss

def predict_unlabeled_embeddings(data, model_path, input_dim, embed_dim):
    """
    使用训练好的模型预测无标签数据的嵌入。
    
    :param data: 图数据，包括节点特征和掩码，例如 train_mask 和 val_mask。
    :param model_path: 已保存模型的路径。
    :param input_dim: 输入特征维度。
    :param embed_dim: 嵌入维度。
    :return: 无标签节点的嵌入表示。
    """
    # 加载保存的最优模型
    embedding_layer = TopologyAgnosticDenseLayer(input_dim, embed_dim)
    embedding_layer.load_state_dict(torch.load(model_path))
    embedding_layer.eval()

    # 筛选无标签数据
    unlabeled_mask = ~data['domain_node']['train_mask'] & ~data['domain_node']['val_mask']
    unlabeled_features = data['domain_node'].x[unlabeled_mask]  # (N_unlabeled, input_dim)

    # 计算无标签数据的嵌入
    with torch.no_grad():
        predicted_embeddings = embedding_layer(unlabeled_features)  # (N_unlabeled, embed_dim)

    return predicted_embeddings



def analyze_class_nodes(data, device, label_name = 1):
    """
    统计少数类节点的相关信息，包括节点的度数、邻居信息等。

    :param data: 输入的异构图数据（HeteroData对象）
    :param minority_label: 少数类节点的标签（默认为1）
    :return: None，输出少数类节点的相关统计信息
    """
    if "domain_node" in data._node_store_dict:
        labels = data["domain_node"]["y"]  # 获取节点标签
        degree = torch.zeros(data["domain_node"].num_nodes, dtype=torch.long).to(device) # 初始化度数数组

        # 计算每个节点的度数
        for edge_type in data.edge_types:  # 遍历所有的边类型
            # 获取当前边类型对应的 EdgeStorage 对象
            edge_storage = data[edge_type]
            edge_index = edge_storage.edge_index.to(device)  # 确保 edge_index 在相同的设备上

            # 更新节点度数
            degree[edge_index[0]] += 1  # 源节点度数加1
            degree[edge_index[1]] += 1  # 目标节点度数加1

        minority_class_idx = labels == label_name  # 获取少数类节点的索引
        minority_degree = degree[minority_class_idx]  # 获取少数类节点的度数

        # 获取少数类节点的邻居
        minority_neighbors = {}
        for idx in minority_class_idx.nonzero().flatten():
            neighbors = []
            for edge_type in data.edge_types:
                edge_storage = data[edge_type]
                neighbors += edge_storage.edge_index[1][edge_storage.edge_index[0] == idx].tolist()
            minority_neighbors[idx] = neighbors

        # 输出统计信息
        print(f"Total {label_name} class nodes: {minority_class_idx.sum().item()}")
        print(f"Average degree of {label_name} class nodes: {minority_degree.float().mean().item()}")
        print(f"Degree distribution of {label_name} class nodes: {minority_degree.bincount().tolist()}")

        # # 输出少数类节点的邻居信息
        # for node, neighbors in minority_neighbors.items():
        #     print(f"Node {node} has {len(neighbors)} neighbors")
        #     neighbor_labels = labels[neighbors]
        #     print(f"Neighbor labels for node {node}: {neighbor_labels.tolist()}")



def save_test_embeddings(model, data, save_path):
    """
    保存测试集的特征和标签
    :param model: 训练好的模型
    :param data: 数据集
    :param save_path: 保存路径
    """
    model.eval()
    with torch.no_grad():
        # 获取测试集的掩码
        test_mask = data['domain_node']['test_mask']
        test_labels = data['domain_node'].y[test_mask]

        # 获取模型的嵌入
        _,  embeddings,_ = model(data, return_embeddings=True)
        test_embeddings = embeddings[test_mask]
    print(save_path + "_test_embeddings.npy")
    # 保存嵌入和标签
    np.save(save_path + "test_embeddings_center.npy", test_embeddings.cpu().numpy())
    np.save(save_path + "test_labels_center.npy", test_labels.cpu().numpy())
    print(f"Test embeddings saved to {save_path}")


def fix_seed(seed):
    # 固定Python的随机种子
    random.seed(seed)
    
    # 固定NumPy的随机种子
    np.random.seed(seed)
    
    # 固定PyTorch的随机种子
    torch.manual_seed(seed)
    
    # 对于GPU上的操作
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 对所有GPU生效
    
    # 确保生成的随机数不会与计算过程不确定性相关
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # 在一些特定硬件上加速可能会导致不一致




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

if __name__ == "__main__":

    model_path = "./model_path/best_pretrain.pth"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = T.Compose([T.NormalizeFeatures(), T.ToUndirected()])
    dataset = DNS(root="./data/DNS", num_test=0.2, num_val=0.1, transform=transform, test_balance_gt=False)
    data = dataset[0].to(device)
    # 调用示例：
    analyze_class_nodes(data, device)
# # 调用训练函数
# embedding_layer, best_val_loss = train_embedding_layer(
#     data=data,
#     input_dim=data['domain_node'].x.shape[1],
#     embed_dim=64,
#     num_epochs=50,
#     learning_rate=0.01,
#     model_save_path=model_path
# )

# print(f"Best validation loss: {best_val_loss:.4f}")
