import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
import torch.optim as optim
from torch_geometric.nn import HeteroConv, GATConv
from loader import DNS
from models import HeteroSAGE, HeteroGAT, TopologyAgnosticDenseLayer
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, roc_auc_score, accuracy_score
from loss import FocalLoss
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from utils import calculate_similarity, evaluate_model, get_major_minor_indices

def confidence_aware_label_smoothing(log_probs, targets, confidences, base_smoothing):
    """
    基于置信度的标签平滑损失计算
    """
    num_classes = log_probs.size(1)
    one_hot = F.one_hot(targets, num_classes).float()

    # 动态平滑：置信度越高，平滑系数越小
    smoothing = base_smoothing * (1 - confidences)
    smoothed_labels = (1 - smoothing.view(-1, 1)) * one_hot + smoothing.view(-1, 1) / num_classes

    loss = -torch.sum(smoothed_labels * log_probs, dim=1).mean()
    return loss

def confidence_based_train(model, data, lr, save_path, num_epochs, device, loss_log_path=None):
    """
    训练带有置信度标签平滑的模型，并记录损失曲线
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    best_macro_f1 = 0
    best_state_dict = None  
    loss_history = []  # 存储训练损失

    train_mask = data['domain_node']['train_mask']
    targets = data['domain_node'].y[train_mask]

    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        out = model(data)
        log_probs = out[train_mask]  

        # 计算置信度
        confidences = torch.exp(log_probs).max(dim=1).values

        # 计算损失
        loss = F.nll_loss(out[train_mask], data['domain_node'].y[train_mask])
        # loss = confidence_aware_label_smoothing(log_probs, targets, confidences, 0.1)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print()
            val_macro_f1, roc_auc, val_cr, val_acc, val_micro_f1 = evaluate_model(model, data, mask_type='val')
            macro_f1, _, val_cr, acc, micro_f1 = evaluate_model(model, data, mask_type='test')
            print(f"Epoch {epoch + 1}/{num_epochs} - Test Macro_f1: {macro_f1 * 100:.2f}% - Test Micro_f1: {micro_f1 * 100:.2f}% - Test Acc: {acc * 100:.2f}%")
            print(f"Epoch {epoch + 1}/{num_epochs} - Val Macro_f1: {val_macro_f1 * 100:.2f}% - Val Micro_f1: {val_micro_f1 * 100:.2f}% - Val Acc: {val_acc * 100:.2f}%")
            if val_macro_f1 > best_macro_f1:
                best_macro_f1 = val_macro_f1
                best_state_dict = model.state_dict()  # 保存最佳权重

        # 记录损失
        loss_history.append(loss.item())

        if (epoch + 1) % 10 == 0:
            val_macro_f1, _, _, val_acc, val_micro_f1 = evaluate_model(model, data, mask_type='val')
            print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {loss.item():.4f} - Val Macro-F1: {val_macro_f1 * 100:.2f}% - Val Acc: {val_acc * 100:.2f}%")

            if val_macro_f1 > best_macro_f1:
                best_macro_f1 = val_macro_f1
                best_state_dict = model.state_dict()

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


    # 记录损失到文件
    if loss_log_path:
        with open(loss_log_path, "w") as f:
            json.dump(loss_history, f)

    return data, loss_history

def select(model, data, save_path, pseudo_threshold, increase_count=-1):
    print("加载最佳模型用于伪标签选择...")
    model.load_state_dict(torch.load(save_path))
    model.eval()
    
    with torch.no_grad():
        out = model(data)
        predicted_labels = torch.argmax(out, dim=-1)
        probabilities = torch.softmax(out, dim=-1)

    unknown_indices = torch.nonzero(data['domain_node'].unknown_indices, as_tuple=True)[0]

    # 计算类别数量
    class_counts = torch.bincount(data['domain_node'].y[data['domain_node'].y != 2])
    minority_class = torch.argmin(class_counts).item()
    majority_class_count = class_counts.sum().item() - class_counts[minority_class].item()
    class_diff = majority_class_count - class_counts[minority_class].item()

    pseudo_mask = (predicted_labels[unknown_indices] == minority_class) & \
                  (probabilities[unknown_indices].max(dim=-1).values > pseudo_threshold)
    pseudo_indices = unknown_indices[pseudo_mask]

    if increase_count != -1:
        increase_count = min(increase_count, class_diff)
        pseudo_indices = pseudo_indices[:increase_count]

    data['domain_node'].y[pseudo_indices] = minority_class
    data['domain_node'].train_mask[pseudo_indices] = True

    print(f"伪标签数量：{pseudo_indices.size(0)}")
    return data


if __name__ == "__main__":
    device = torch.device('cuda')
    save_path = "./model_weights/GAT_pretrain_ImbDNS_CALS.pth"
    fine_save_path = "./model_weights/finetune_ce_cals.pth"
    pretrain_loss_path = "./logs/GAT_pretrain_loss.json"
    finetune_loss_path = "./logs/finetune_loss.json"
    loss_fig_path = "./logs/loss_curve.png"

    transform = T.Compose([T.NormalizeFeatures(), T.ToUndirected()])
    dataset = DNS(root="./data/ImbDNS", num_test=0.2, num_val=0.1, transform=transform, test_balance_gt=False, seed=42) 
    data = dataset[0].to(device)

    # model = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device)
    model = HeteroGAT(data.metadata(), hidden_channels=256, out_channels=2, num_layers=2).to(device)
    # 预训练阶段
    # data, pretrain_loss = confidence_based_train(model, data, 0.002, save_path, 500, device, pretrain_loss_path)

    # 伪标签选择
    data_new = select(model, data, save_path, 0.95, increase_count=1000)
    # 检查训练集中每个类别的标签分布
    train_labels = data_new['domain_node'].y[data_new['domain_node']['train_mask']]
    class_counts = torch.bincount(train_labels)
    print(f"补充后训练集中各类标签分布：{class_counts}")

    # 微调阶段
    model.load_state_dict(torch.load(save_path))
    data, finetune_loss = confidence_based_train(model, data_new, 0.0001, fine_save_path, 200, device, finetune_loss_path)
