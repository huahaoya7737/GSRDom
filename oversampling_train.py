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
from utils import calculate_similarity, evaluate_model, get_major_minor_indices
from torch.utils.data import WeightedRandomSampler


def oversampling(data, device: torch.device):
    target_node_type = 'domain_node'
    
    # 获取多数类和少数类索引
    majority_indices, minority_indices = get_major_minor_indices(data, target_node_type, device)
    print(majority_indices, minority_indices)
    
    # 计算需要重复采样的次数
    num_minority = minority_indices.size(0)
    num_majority = majority_indices.size(0)
    num_repeats = num_majority // num_minority - 1
    remainder = num_majority % num_minority
    
    # 过采样：重复采样少数类节点
    oversampled_indices = torch.cat([
        minority_indices.repeat(num_repeats).to(device),  # 重复采样少数类节点
        minority_indices[:remainder].to(device)  # 填补剩余部分
    ])
    
    # 将过采样节点添加到原始数据中
    oversampled_node_features = data[target_node_type].x[oversampled_indices].to(device)
    oversampled_labels = data[target_node_type].y[oversampled_indices].to(device)
    
    # 更新数据：将过采样的节点特征和标签加入原数据
    data[target_node_type].x = torch.cat([data[target_node_type].x.to(device), oversampled_node_features], dim=0)
    data[target_node_type].y = torch.cat([data[target_node_type].y.to(device), oversampled_labels], dim=0)
    
    # 更新掩码：新加入的节点只参与训练
    num_new_samples = oversampled_indices.size(0)
    data[target_node_type]['train_mask'] = torch.cat([
        data[target_node_type]['train_mask'].to(device), 
        torch.ones(num_new_samples, dtype=torch.bool, device=device)  # 新增样本标记为 True
    ])
    data[target_node_type]['val_mask'] = torch.cat([
        data[target_node_type]['val_mask'].to(device), 
        torch.zeros(num_new_samples, dtype=torch.bool, device=device)  # 新增样本标记为 False
    ])
    data[target_node_type]['test_mask'] = torch.cat([
        data[target_node_type]['test_mask'].to(device), 
        torch.zeros(num_new_samples, dtype=torch.bool, device=device)  # 新增样本标记为 False
    ])
    
    # 输出过采样后的数据
    print(f"After oversampling:")
    print(f"Total nodes after oversampling: {data[target_node_type].x.size(0)}")
    print(f"Class 0 nodes after oversampling: {(data[target_node_type].y == 0).sum().item()}")
    print(f"Class 1 nodes after oversampling: {(data[target_node_type].y == 1).sum().item()}")
    print(f"Training mask size: {data[target_node_type]['train_mask'].sum().item()}")
    print(f"Validation mask size: {data[target_node_type]['val_mask'].sum().item()}")
    print(f"Test mask size: {data[target_node_type]['test_mask'].sum().item()}")
    
    return data



 
def oversampling_train(model, data, save_path, device, num_epochs=500):

    data = oversampling(data, device)
    # 设置优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=5e-4)
    # 训练模型
    best_macro_f1 = 0
    best_state_dict = None  # 保存最佳模型的状态字典
    model.train()

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        out = model(data)
        train_mask = data['domain_node']['train_mask']

        print("Model output shape:", out.shape)
        print("Labels:", data['domain_node'].y.shape)
        print("Unique labels:", torch.unique(data['domain_node'].y))
        loss = F.nll_loss(out[train_mask], data['domain_node'].y[train_mask])
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {loss:.4f}")
            val_macro_f1, _, _, val_acc, val_micro_f1 = evaluate_model(model, data, mask_type='val')
            # print(f"Epoch {epoch + 1}/{num_epochs} - Val Macro_f1: {val_macro_f1 * 100:.2f}%")
            print(f"Epoch {epoch + 1}/{num_epochs} - Val Macro_f1: {val_macro_f1 * 100:.2f}% - Val Micro_f1: {val_micro_f1 * 100:.2f}% - Val Acc: {val_acc * 100:.2f}%")
            # 检查是否有提升
            if val_macro_f1 > best_macro_f1:
                best_macro_f1 = val_macro_f1
                best_state_dict = model.state_dict()

    # 如果找到了最佳模型，保存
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
    print("过采样训练过程完成。")




if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 数据集加载与处理
    transform = T.Compose([T.NormalizeFeatures(), T.ToUndirected()])
    # dataset = DNS(root="./data/ImbDNS", num_test=0.2, num_val=0.1, transform=transform, test_balance_gt=False)
    dataset = DNS(root="./data/DNS", num_test = 0.2, num_val = 0.1, transform=transform, test_balance_gt = False, seed=42) 
    data = dataset[0].to(device)
    print(data)  # 检查data是否为None或其他问题


    model = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device)
    save_path = "./model_path/best_pretrain_oversampling_ImbDNS.pth"
    CB_save_path = "./model_path/best_pretrain_oversampling.pth"
    # oversampling_train(model, data, CB_save_path, device, num_epochs=500, mode = "cb_sampling")
    oversampling_train(model, data, save_path, device, num_epochs=500)
    