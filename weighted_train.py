import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
import torch.optim as optim
from torch_geometric.data import DataLoader
from torch_geometric.nn import HeteroConv, GATConv
from loader import DNS
from models import HeteroSAGE, HeteroGAT, TopologyAgnosticDenseLayer
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, roc_auc_score, accuracy_score
from loss import FocalLoss 
import numpy as np
from plot import plot_tsne
from utils import calculate_similarity, evaluate_model



def effective_number(class_counts):
    total = sum(class_counts)
    en = 1 / sum((count / total) ** 2 for count in class_counts)
    return en

def calculate_weights(class_counts, method='en_weighting'):
    if method == 'en_weighting':
        en = effective_number(class_counts)
        return 1 / (class_counts / en)
    elif method == 're_weighting':
        total_count = class_counts.sum().item()
        return total_count / (len(class_counts) * class_counts.float())
    else:
        raise ValueError("Unsupported weighting method. Choose 'en_weighting' or 're_weighting'.")

def weighted_train(model, data, save_path, num_epochs=200, weighting_method='re_weighting'):
    """
    加权训练过程：
    
    :param model: 图神经网络模型，包含log softmax层
    :param data: 数据集，包含节点特征和标签
    :param save_path: 保存模型的路径
    :param num_epochs: 训练的最大轮数
    :param weighting_method: 指定加权方法，'en_weighting' 或 're_weighting'
    """
    # 计算每个类别的样本数，确定类别权重
    class_counts = torch.bincount(data['domain_node'].y[data['domain_node'].y != 2])  # 忽略标签为2的节点（未知标签）
    class_weights = calculate_weights(class_counts, method=weighting_method)
    class_weights = class_weights / class_weights.sum()  # 归一化权重

    # 设置优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=5e-4)

    # 训练模型
    best_macro_f1 = 0
    best_state_dict = None  # 保存最佳模型的状态字典
    model.train()

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        out = model(data)  # 假设out已经是log softmax的输出
        train_mask = data['domain_node']['train_mask']
        # 应用权重到log softmax输出
        loss = F.nll_loss(out[train_mask], data['domain_node'].y[train_mask], weight=class_weights.to(out.device))
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {loss:.4f}")
            val_macro_f1, _, _, _, _ = evaluate_model(model, data, mask_type='val')
            print(f"Epoch {epoch + 1}/{num_epochs} - Val Macro_f1: {val_macro_f1 * 100:.2f}%")
            
            # 检查是否有提升
            if val_macro_f1 > best_macro_f1:
                best_macro_f1 = val_macro_f1
                best_state_dict = model.state_dict()

    # 如果找到了最佳模型，保存它
    if best_state_dict:
        torch.save(best_state_dict, save_path)
        print(f"Best model saved to {save_path}")

    # 加载最佳模型并在测试集上进行评估
    model.load_state_dict(torch.load(save_path))
    test_macro_f1, test_roc_auc, test_cr, test_acc, test_micro_f1 = evaluate_model(model, data, mask_type='test')
    print(f"Test Results - Macro-F1: {test_macro_f1 * 100:.2f}%, Micro-F1: {test_micro_f1 * 100:.2f}%, Acc: {test_acc * 100:.2f}%, ROC-AUC: {test_roc_auc * 100:.2f}%")
    print(f"Test Results - Precision-0: {test_cr['0']['precision'] * 100:.2f}%, Recall-0: {test_cr['0']['recall'] * 100:.2f}%, F1-0: {test_cr['0']['f1-score'] * 100:.2f}%")
    print(f"Test Results - Precision-1: {test_cr['1']['precision'] * 100:.2f}%, Recall-1: {test_cr['1']['recall'] * 100:.2f}%, F1-1: {test_cr['1']['f1-score'] * 100:.2f}%")
    print("\nTest Classification Report:\n", test_cr)
    print("加权训练过程完成。")
    
    return data

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 数据集加载与处理
    transform = T.Compose([T.NormalizeFeatures(), T.ToUndirected()])
    dataset = DNS(root="./data/ImbDNS", num_test=0.2, num_val=0.1, transform=transform, test_balance_gt=False,seed=42)
    data = dataset[0].to(device)
    model = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device)
    reweighting_save_path = "./model_path/best_pretrain_reweighting_ImbDNS.pth"
    ENweighting_save_path = "./model_path/best_pretrain_ENweighting_ImbDNS.pth"
    weighted_train(model, data, ENweighting_save_path, num_epochs=500, weighting_method='re_weighting')
