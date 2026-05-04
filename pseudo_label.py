import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
import torch.optim as optim
from torch_geometric.data import DataLoader
from torch_geometric.nn import HeteroConv, GATConv
from loader import DNS
from models import HeteroSAGE, HeteroGAT, TopologyAgnosticDenseLayer
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, roc_auc_score, accuracy_score
from loss import FocalLoss, label_smoothing_loss
import numpy as np
from plot import plot_tsne
from utils import calculate_similarity, evaluate_model, save_test_embeddings
import torch.nn as nn
from confidence_based_train import confidence_aware_label_smoothing
import copy

def train_embedding_model(encoder_model, data, save_path, num_epochs=50, learning_rate=0.01, weight_decay=5e-4, grad_clip=0.5):
    """
    使用有标签的数据训练嵌入模型。
    
    :param encoder_model: 嵌入模型 (例如 TopologyAgnosticDenseLayer)
    :param data: 数据集，包含节点特征和标签
    :param num_epochs: 训练轮数
    :param learning_rate: 学习率
    :param weight_decay: 权重衰减因子
    :return: 训练好的嵌入模型
    """
    # 训练模型
    encoder_model.train()
    
    # 优化器和损失函数
    optimizer = optim.Adam(encoder_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()  # 分类任务的损失函数

    # 获取训练和验证掩码
    train_mask = data['domain_node']['train_mask']
    val_mask = data['domain_node']['val_mask']

    # 训练标签
    y_train = data['domain_node'].y[train_mask]
    y_val = data['domain_node'].y[val_mask]

    best_val_f1 = 0.0
    best_state_dict = None  # 保存最佳模型权重

    for epoch in range(num_epochs):
        # 前向传播
        optimizer.zero_grad()
        embeddings = encoder_model(data['domain_node'].x)
        train_embeddings = embeddings[train_mask]
        loss = criterion(train_embeddings, y_train)

        # 反向传播和优化
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(encoder_model.parameters(), max_norm=grad_clip)
        optimizer.step()

        # 评估在验证集上的表现
        with torch.no_grad():
            val_embeddings = embeddings[val_mask]
            val_predictions = torch.argmax(val_embeddings, dim=-1)
            val_f1 = f1_score(y_val.cpu(), val_predictions.cpu(), average="macro")
        
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item():.4f}, Val F1: {val_f1:.4f}")

        # 保存验证集表现最佳的模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state_dict = encoder_model.state_dict()

    # 加载最佳模型权重
    if best_state_dict is not None:
        encoder_model.load_state_dict(best_state_dict)
        print(f"Best embedding model saved with Val F1: {best_val_f1:.4f}")
        torch.save(encoder_model.state_dict(), save_path)
        print(f"Model saved to {save_path}")

    return encoder_model


# 2. 伪标签训练过程，并补充少数类
def pseudo_labeling_train(model, encoder_model, data, save_path, mode=1, pseudo_threshold=0.9, num_epochs=100, increase_count=-1,topk_nums=1000):
    """
    伪标签训练过程：
    模式1：仅原始训练。
    模式2：训练并补充伪标签为训练集。
    模式3：在模式2基础上，通过特征中心相似性补充伪标签。

    :param model: 图神经网络模型
    :param data: 数据集，包含节点特征和标签
    :param save_path: 保存模型的路径,根据模型训练的模式自动命名
    :param mode: 训练模式（1, 2 或 3）
    :param pseudo_threshold: 伪标签的置信度阈值
    :param num_epochs: 训练的轮数
    :param topk_nums: 补充伪标签时选择的节点数量（仅模式3使用）
    :param increase_count: 模式2时需要补充的少数类伪标签数量，-1表示全部补充
    """
        
    # 2. 如果模式是1，仅返回结果
    if mode == 1:
        # 初始化
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=5e-4)
        best_macro_f1 = 0
        best_state_dict = None  # 用于保存最佳模型的权重
        # 定义 Focal Loss
        focal_loss_fn = FocalLoss(gamma=2, alpha=0.5)

        # 1.训练初始模型
        model.train()
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            out = model(data)  # 获取模型的预测结果
            train_mask = data['domain_node']['train_mask']  # 训练集的掩码
            loss = F.nll_loss(out[train_mask], data['domain_node'].y[train_mask])
            
            # loss = label_smoothing_loss(out[train_mask], data['domain_node'].y[train_mask], smoothing=0.1)
            # loss = focal_loss_fn(out[train_mask], data['domain_node'].y[train_mask])
            loss.backward()
            optimizer.step()
            if (epoch + 1) % 10 == 0:
                val_macro_f1, roc_auc, val_cr, val_acc, val_micro_f1 = evaluate_model(model, data, mask_type='val')
                macro_f1, _, val_cr, acc, micro_f1 = evaluate_model(model, data, mask_type='test')
                print(f"Epoch {epoch + 1}/{num_epochs} - Test Macro_f1: {macro_f1 * 100:.2f}% - Test Micro_f1: {micro_f1 * 100:.2f}% - Test Acc: {acc * 100:.2f}%")
                print(f"Epoch {epoch + 1}/{num_epochs} - Val Macro_f1: {val_macro_f1 * 100:.2f}% - Val Micro_f1: {val_micro_f1 * 100:.2f}% - Val Acc: {val_acc * 100:.2f}%")
                # 如果验证集的 Macro-F1 优于当前最佳值，则更新最佳模型
                if val_macro_f1 > best_macro_f1:
                    best_macro_f1 = val_macro_f1
                    best_state_dict = model.state_dict()  # 保存最佳权重
                    # print(f"New Best Model Found at Epoch {epoch + 1}, Val Macro-F1: {val_macro_f1 * 100:.2f}%")

        if best_state_dict:
            torch.save(best_state_dict, save_path)
            print(f"Best model saved to {save_path}")

        model.load_state_dict(torch.load(save_path))
        test_macro_f1, test_roc_auc, test_cr, test_acc, test_micro_f1 = evaluate_model(model, data, mask_type='test')
        
        print(f"Test Results - Macro-F1: {test_macro_f1 * 100:.2f}%, Micro-F1: {test_micro_f1 * 100:.2f}%, Acc: {test_acc * 100:.2f}%, ROC-AUC: {test_roc_auc * 100:.2f}%")
        print(f"Test Results - Precision-0: {test_cr['0']['precision'] * 100:.2f}%, Recall-0: {test_cr['0']['recall'] * 100:.2f}%, F1-0: {test_cr['0']['f1-score'] * 100:.2f}%")
        print(f"Test Results - Precision-1: {test_cr['1']['precision'] * 100:.2f}%, Recall-1: {test_cr['1']['recall'] * 100:.2f}%, F1-1: {test_cr['1']['f1-score'] * 100:.2f}%")

        print("模式 1：已完成训练模型...")
    
        # 保存测试集嵌入
        # save_test_embeddings(model, data, save_path='./features')

        return data     
        

    # 模式 2 和模式 3 的共同部分
    if mode in [2, 3, 4, 5]:
        print(f"加载验证集最佳模型，用于伪标签生成...")
        model.load_state_dict(torch.load(save_path))
        model.eval()
        
        with torch.no_grad():
            out = model(data)
            predicted_labels = torch.argmax(out, dim=-1)
            probabilities = torch.exp(out)
            unknown_indices = torch.nonzero(data['domain_node'].unknown_indices).squeeze(1)
        
    # 计算每个类的数量，确定少数类，当前少数类和多数类的差值
    class_counts = torch.bincount(data['domain_node'].y[data['domain_node'].y != 2])  # 不包含标签为2的节点
    minority_class = torch.argmin(class_counts).item()  # 少数类是标签数量最少的那个
    minority_class_count = (data['domain_node'].y == minority_class).sum().item()
    majority_class_count = (data['domain_node'].y != minority_class).sum().item()
    class_diff = majority_class_count - minority_class_count  # 计算少数类和多数类的差值

    if mode == 2:
        print("模式 2：训练模型，生成伪标签并直接补充到训练集中...")
        pseudo_mask = (predicted_labels[unknown_indices] == minority_class) & \
            (probabilities[unknown_indices].max(dim=-1).values > pseudo_threshold)
        pseudo_indices = unknown_indices[pseudo_mask]
        
        if increase_count != -1:
            increase_count = min(increase_count, class_diff)
            pseudo_indices = pseudo_indices[:increase_count]
        
        data['domain_node'].y[pseudo_indices] = minority_class
        data['domain_node']['train_mask'][pseudo_indices] = True
        print(f"模式2:补充伪标签数量：{pseudo_indices.size(0)}")
        return data
    
    elif mode == 3:
        print("模式 3：进一步通过特征中心筛选伪标签...")
        pseudo_mask = (predicted_labels[unknown_indices] == minority_class) & \
                      (probabilities[unknown_indices].max(dim=-1).values > pseudo_threshold)
        pseudo_indices = unknown_indices[pseudo_mask]

        # 计算少数类特征中心
        minority_mask = (data['domain_node'].y == minority_class) & data['domain_node']['train_mask']
        minority_features = data['domain_node'].x[minority_mask]
        minority_center = minority_features.mean(dim=0)

        # 筛选最相似的 top_k 节点
        pseudo_features = data['domain_node'].x[pseudo_indices]
        top_k_indices = calculate_similarity(pseudo_features, minority_center, topk_nums)
        selected_pseudo_indices = pseudo_indices[top_k_indices]

        data['domain_node'].y[selected_pseudo_indices] = minority_class
        data['domain_node']['train_mask'][selected_pseudo_indices] = True

        print(f"模式3:补充伪标签数量：{selected_pseudo_indices.size(0)}")
        return data

    elif mode == 4:
        print("模式 4：使用嵌入模型进行伪标签补充...")
        print(f"加载验证集最佳嵌入模型，用于伪标签生成...")
        encoder_model.load_state_dict(torch.load("./model_path/emb_model.pth"))
        encoder_model.eval()

        with torch.no_grad():
            # 获取未知样本的嵌入特征
            encoded_features = encoder_model(data['domain_node'].x[unknown_indices])

        # 计算少数类样本的嵌入特征中心
        minority_mask = (data['domain_node'].y == minority_class) & data['domain_node']['train_mask']
        minority_features = data['domain_node'].x[minority_mask]
        with torch.no_grad():
            minority_center = encoder_model(minority_features).mean(dim=0)

        # 首先筛选出置信度满足阈值的少数类伪标签
        pseudo_mask = (predicted_labels[unknown_indices] == minority_class) & \
                    (probabilities[unknown_indices].max(dim=-1).values > pseudo_threshold)
        pseudo_indices = unknown_indices[pseudo_mask]

        if pseudo_indices.size(0) > 0:
            # 从伪标签中筛选最相似的 top_k 样本
            pseudo_features = data['domain_node'].x[pseudo_indices]
            with torch.no_grad():
                pseudo_encoded_features = encoder_model(pseudo_features)

            # 计算相似度并筛选 top_k 节点
            top_k_indices = calculate_similarity(pseudo_encoded_features, minority_center, topk_nums)
            selected_pseudo_indices = pseudo_indices[top_k_indices]

            # 补充伪标签到训练集中
            data['domain_node'].y[selected_pseudo_indices] = minority_class
            data['domain_node']['train_mask'][selected_pseudo_indices] = True
            print(f"模式4:补充伪标签数量：{selected_pseudo_indices.size(0)}")
        else:
            print("模式4: 无满足条件的伪标签可供补充。")

        return data
    
    elif mode == 5:
        print("模式 5：通过图卷积后的嵌入进行相似性选择...")

        with torch.no_grad():
            _, _, embeddings = model(data, return_embeddings=True)

        # 筛选伪标签
        pseudo_mask = (predicted_labels[unknown_indices] == minority_class) & \
                    (probabilities[unknown_indices].max(dim=-1).values > pseudo_threshold)
        pseudo_indices = unknown_indices[pseudo_mask]

        if pseudo_indices.numel() == 0:
            print("未找到符合条件的伪标签节点，退出模式 5。")
            return data

        # 计算少数类嵌入中心
        minority_mask = (data['domain_node'].y == minority_class) & data['domain_node']['train_mask']
        minority_embeddings = embeddings[minority_mask]
        minority_center = minority_embeddings.mean(dim=0)

        # 根据嵌入计算相似性，选择最相似的 top_k 节点
        pseudo_embeddings = embeddings[pseudo_indices]
        similarities = F.cosine_similarity(pseudo_embeddings, minority_center.unsqueeze(0))
        topk_nums = min(topk_nums, pseudo_embeddings.size(0))  # 防止 topk 超过实际数量
        top_k_indices = torch.argsort(similarities, descending=True)[:topk_nums]
        selected_pseudo_indices = pseudo_indices[top_k_indices]

        # 更新数据集
        data['domain_node'].y[selected_pseudo_indices] = minority_class
        data['domain_node']['train_mask'][selected_pseudo_indices] = True

        print(f"模式5: 补充伪标签数量：{selected_pseudo_indices.size(0)}")
        return data
    
    else:
        raise ValueError(f"未知模式: {mode}")

def retrain_with_pseudo_labels(model,data, num_epochs=10, save_path='best_model1.pth'):
    """
    使用伪标签节点重新训练模型
    
    :param model: 训练好的模型
    :param data: 数据集，包含节点特征和标签
    :param num_epochs: 训练的轮数
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=5e-4)
    best_macro_f1 = 0
    best_state_dict = None  # 用于保存最佳模型的权重

    train_mask = data['domain_node']['train_mask']  # 训练集的掩码
    targets = data['domain_node'].y[train_mask]  # 训练集的真实标签

    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        out = model(data)  # 获取模型的预测结果
        log_probs = out[train_mask]  # 直接使用 train_mask 过滤训练节点的 log_softmax 输出
        
        # 计算置信度：softmax 的最大值
        confidences = torch.exp(log_probs).max(dim=1).values

        # 计算损失
        loss = confidence_aware_label_smoothing(log_probs, targets, confidences, base_smoothing=0.1)
        # loss = F.nll_loss(out[train_mask], data['domain_node'].y[train_mask])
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
    print("微调过程完成。")




def test_pseudo_labeling(pretrain_epochs = 500, retrain_epochs = 500):
    # 加载数据集
    device = torch.device('cuda')
    save_path = "./lr_exp_model_path/ImbDNS_Focal.pth"
    transform=T.Compose([T.NormalizeFeatures(), T.ToUndirected()])
    dataset = DNS(root="./data/ImbDNS", num_test = 0.2, num_val = 0.1, transform=transform, test_balance_gt = False, seed=42) 
    data = dataset[0].to(device)
    conf_save_path = "./lr_exp_model_path/DNS_0.01_0.001.pth"

    # 输出基本数据集信息
    dataset.print_dataset_info()

    # 创建模型
    # model = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device)
    model = HeteroGAT(data.metadata(), hidden_channels=256, out_channels=2, num_layers=2).to(device)
    
    # model_copy = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device)
    model_copy = HeteroGAT(data.metadata(), hidden_channels=256, out_channels=2, num_layers=2).to(device)
    encoder_model = TopologyAgnosticDenseLayer(10, 256, 32).to(device)
    # model = HeteroGAT(data.metadata(), hidden_channels=128, out_channels=2, num_layers=2).to(device)

    
    train_labels = data['domain_node'].y[data['domain_node']['train_mask']]
    class_counts = torch.bincount(train_labels)
    print(f"初始训练集中各类标签分布：{class_counts}")

    # 第一阶段：伪标签训练并补充少数类
    # data_new = pseudo_labeling_train(model, encoder_model, data, conf_save_path, mode=1, pseudo_threshold=0.9, num_epochs= pretrain_epochs, increase_count=2000, topk_nums=3000)
    data_new = pseudo_labeling_train(model, encoder_model, data, save_path, mode=1, pseudo_threshold=0.95, num_epochs= pretrain_epochs, increase_count=2000, topk_nums=2000)
    # data_new = pseudo_labeling_train(model, encoder_model, data, save_path, mode=3, pseudo_threshold=0.9, num_epochs= pretrain_epochs, increase_count=-1, topk_nums=8000)

    # 检查训练集中每个类别的标签分布
    train_labels = data_new['domain_node'].y[data_new['domain_node']['train_mask']]
    class_counts = torch.bincount(train_labels)
    print(f"补充后训练集中各类标签分布：{class_counts}")


    # 第二阶段：使用伪标签节点重新训练模型
    # retrain_with_pseudo_labels(model_copy, data_new, num_epochs = retrain_epochs)# 重新训练
    # retrain_with_pseudo_labels(model, data_new, num_epochs = retrain_epochs) # 微调
#


if __name__ == "__main__":
    test_pseudo_labeling()
    
    # 训练多次并计算均值与方差
    # results = train_multiple_times(pseudo_threshold=0.9, num_epochs=200, increase_count=1000, num_runs=10)

    # iterative_training(pseudo_threshold=0.9, num_epochs=500, increase_count=-1, num_iterations=10)

    # emb_save_path = "./model_path/emb_model.pth"
    # # # 设置设备
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # # # 数据集加载与处理
    # transform = T.Compose([T.NormalizeFeatures(), T.ToUndirected()])
    # dataset = DNS(root="./data/DNS", num_test=0.2, num_val=0.1, transform=transform, test_balance_gt=False)
    # data = dataset[0].to(device)
    # model = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device)
    # model_save_path = "./model_path/best_pretrain.pth"
    # model.load_state_dict(torch.load(model_save_path))



