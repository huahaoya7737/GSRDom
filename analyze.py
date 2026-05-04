import torch
import torch.nn.functional as F
from loader import DNS
import torch_geometric.transforms as T
from models import HeteroSAGE
from utils import get_major_minor_indices
import torch_geometric.utils as pyg_utils
import numpy as np

def compute_entropy(probabilities):
    """
    计算类别概率分布的熵。
    """
    # 计算每个类别的概率分布
    probabilities = F.softmax(probabilities, dim=-1)
    
    # 防止出现 0 或非常小的概率，避免计算 log 时出现 NaN
    probabilities = torch.clamp(probabilities, min=1e-8, max=1.0)  # 限制概率的范围
    return -torch.sum(probabilities * torch.log(probabilities), dim=1)

def average_entropy_by_class(predictions, labels):
    # 计算每个节点的熵
    entropies = compute_entropy(predictions)

    # 初始化存储每个类别的熵的字典
    class_entropies = {}
    class_counts = {}

    # 遍历所有标签，按类别统计熵和样本数量
    for i in range(len(labels)):
        label = labels[i].item()  # 获取当前样本的标签
        entropy = entropies[i].item()  # 获取当前样本的熵
        
        # 按类别累加熵和样本数量
        if label not in class_entropies:
            class_entropies[label] = 0
            class_counts[label] = 0
        
        class_entropies[label] += entropy
        class_counts[label] += 1

    # 计算每个类别的平均信息熵
    average_entropies = {}
    for label in class_entropies:
        # 防止除以 0 的错误
        if class_counts[label] > 0:
            average_entropies[label] = class_entropies[label] / class_counts[label]
        else:
            average_entropies[label] = float('nan')  # 如果该类没有样本，则赋值为 nan

    return average_entropies

def calculate_label_consistency_distribution(labels, edge_index_dict, node_type='domain_node', bins=5):
    """
    计算少数类和多数类节点与邻居的标签一致性分布。
    返回每个一致性范围内的节点数量统计。
    """
    minority_class = 0  # 假设0是少数类
    majority_class = 1  # 假设1是多数类
    
    # 获取少数类和多数类节点的索引
    minority_nodes = (labels == minority_class).nonzero(as_tuple=True)[0]
    majority_nodes = (labels == majority_class).nonzero(as_tuple=True)[0]
    
    # 初始化一致性分布统计
    consistency_distribution = {
        'minority': np.zeros(bins),
        'majority': np.zeros(bins)
    }
    
    # 定义一致性值的范围
    consistency_bins = np.linspace(0, 1, bins+1)
    
    # 遍历所有的边类型
    for edge_key, edge_index in edge_index_dict.items():
        source_type, edge_type, target_type = edge_key
        
        if source_type == node_type:
            # 从 source_type 节点类型出发
            for node in minority_nodes:
                neighbors = edge_index[1][edge_index[0] == node].tolist()
                total_neighbors = len(neighbors)
                if total_neighbors > 0:
                    consistent_neighbors = sum(1 for neighbor in neighbors if labels[neighbor] == minority_class)
                    consistency = consistent_neighbors / total_neighbors
                    bin_index = np.digitize(consistency, consistency_bins) - 1
                    if bin_index < bins:  # 确保索引在有效范围内
                        consistency_distribution['minority'][bin_index] += 1
            
            for node in majority_nodes:
                neighbors = edge_index[1][edge_index[0] == node].tolist()
                total_neighbors = len(neighbors)
                if total_neighbors > 0:
                    consistent_neighbors = sum(1 for neighbor in neighbors if labels[neighbor] == majority_class)
                    consistency = consistent_neighbors / total_neighbors
                    bin_index = np.digitize(consistency, consistency_bins) - 1
                    if bin_index < bins:  # 确保索引在有效范围内
                        consistency_distribution['majority'][bin_index] += 1
    
    # 将统计结果转换为百分比
    for key in consistency_distribution:
        consistency_distribution[key] /= np.sum(consistency_distribution[key])
    
    return consistency_distribution

# 在主函数中调用新的函数

if __name__ == "__main__":
    # 加载数据集
    device = torch.device('cuda')
    save_path = "./model_path/best_pretrain.pth"
    conf_save_path = "./model_path/best_confidence_based_label.pth"
    transform=T.Compose([T.NormalizeFeatures(), T.ToUndirected()])
    dataset = DNS(root="./data/DNS", num_test=0.2, num_val=0.1, transform=transform, test_balance_gt=False) 
    data = dataset[0].to(device)

    # 输出基本数据集信息
    dataset.print_dataset_info()

    # 创建模型
    model = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device)
    model.load_state_dict(torch.load(conf_save_path))
    out = model(data)
    train_mask = data['domain_node']['train_mask']  # 训练集的掩码
    predictions = out[train_mask]
    labels = data['domain_node'].y[train_mask]

    # # 打印预测结果检查
    # print(f"Predictions: {predictions}")
    # print(f"Labels: {labels}")

    # 计算并输出平均信息熵
    avg_entropy = average_entropy_by_class(predictions, labels)
    print("Average Entropy by Class:", avg_entropy)

    # edge_index_dict = data.edge_index_dict  # 获取所有边类型的字典

    # print("Edge Types:", edge_index_dict.keys())


    # ('domain_node', 'apex', 'domain_node'), ('domain_node', 'resolves', 'ip_node'), ('domain_node', 'similar', 'domain_node'), ('ip_node', 'rev_resolves', 'domain_node')
    # 计算并输出一致性分布
    consistency_distribution = calculate_label_consistency_distribution(data, data['domain_node'].y, data.edge_index_dict)
    print("Consistency Distribution by Class:", consistency_distribution)



    