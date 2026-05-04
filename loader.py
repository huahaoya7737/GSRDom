import os
import json
import torch
import numpy as np
import pandas as pd
from typing import Optional, Callable
import torch_geometric
from torch_geometric.data import InMemoryDataset, HeteroData, Data
from torch_geometric.utils import to_dense_adj, to_networkx, dropout_edge
import random


class DNS(InMemoryDataset):
    def __init__(
        self,
        root: str,
        num_test=0.2,
        num_val=0.1,
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        test_balance_gt = False,
        seed=42
    ):
        self.seed = seed
        super().__init__(root,transform, pre_transform)
        processed = self._load_dataset(
            root,
            num_test=num_test,
            num_val=num_val,
            test_balance_gt = test_balance_gt
        )
        # print(processed)
        self.data, self.slices = self.collate([processed])


    def _load_dataset(
        self,root: str,num_test: float = 0.2, num_val: float = 0.1, test_balance_gt = False) -> HeteroData:
        
        graph_data = load_graph(root)
        graph_nodes, edges, extras = graph_data
        node_indices = list(graph_nodes.keys()) # ['ip', 'domain']
        random.shuffle(node_indices)
        node_ilocs = {idx: node_indices[i] for i, idx in enumerate(node_indices)}
        data = HeteroData()
        for node_type, node_features in graph_nodes.items():
            node_type = node_type + "_node"  # ip_node/domain_node
            for x, idx in enumerate(node_features.index):
                node_ilocs[idx] = (x, node_type)
            data[node_type].num_nodes = node_features.shape[0]  # 每个类型有多少个节点
            data[node_type].x = torch.from_numpy(node_features.values).float()  # 节点特征
            if node_type == "domain_node":
                extras["node_iloc"] = extras["node_id"].apply(
                    lambda x: node_ilocs[x][0] if x in node_ilocs else None
                )
                extras = extras.dropna()

                labels = extras.sort_values("node_iloc")["type"].apply(
                    lambda x: 1 if x == "malicious" else (0 if x == "benign" else 2)
                ) # labels是标签的分布，类似于[0, 1, 2, 0, 1, 2]
                # labels = labels.dropna()

                data[node_type].y = torch.from_numpy(labels.values)
                labeled = labels.values < 2 # labeled是是否为2（无标签）的布尔值数组
                labeled_indices = labeled.nonzero()[0] # 所有非2标签的索引
                n_nodes = len(labeled_indices)

                # 存储无标签（标签为2）的节点索引，确保是 PyTorch 张量
                # unknown_indices = torch.tensor(labels == 2, dtype=torch.bool)
                unknown_indices = torch.tensor((labels.values == 2), dtype=torch.bool)
                data[node_type].unknown_indices = unknown_indices  # 这里标记无标签节点

                if test_balance_gt:
                    # 如果需要平衡测试集和验证集

                    labels = labels.reset_index(drop=True)  # 确保它是一个按位置排列的 Series
                    # 然后用 .iloc 来访问 labels 对应的值
                    class_0_idx = labeled_indices[labels.iloc[labeled_indices] == 0]
                    class_1_idx = labeled_indices[labels.iloc[labeled_indices] == 1]

                    min_class_size = min(len(class_0_idx), len(class_1_idx))
                    num_test_samples = int(min_class_size * num_test)
                    num_val_samples = int(min_class_size * num_val)

                    test_idx_0 = class_0_idx[:num_test_samples]
                    test_idx_1 = class_1_idx[:num_test_samples]
                    val_idx_0 = class_0_idx[-num_val_samples:] if num_val_samples < len(class_0_idx) else class_0_idx
                    val_idx_1 = class_1_idx[-num_val_samples:] if num_val_samples < len(class_1_idx) else class_1_idx

                    test_idx = torch.cat((torch.from_numpy(test_idx_0), torch.from_numpy(test_idx_1)))
                    val_idx = torch.cat((torch.from_numpy(val_idx_0), torch.from_numpy(val_idx_1)))

                    # train_idx = torch.tensor([i for i in range(n_nodes) if i not in test_idx.tolist() and i not in val_idx.tolist()])
                    train_idx = labeled_indices[
                        torch.tensor([i for i in range(n_nodes) if i not in test_idx.tolist() and i not in val_idx.tolist()])
                    ]

                    print(f"class_0_idx: {len(class_0_idx)}, class_1_idx: {len(class_1_idx)}")
                    print(f"Test split size: {num_test_samples}, Val split size: {num_val_samples}")

                else:
                    # 如果不需要平衡测试集和验证集
                    perm = torch.randperm(n_nodes)
                    test_idx = labeled_indices[perm[:int(n_nodes * num_test)]]
                    val_idx = labeled_indices[perm[int(n_nodes * num_test):int(n_nodes * (num_test + num_val))]]
                    train_idx = labeled_indices[perm[int(n_nodes * (num_test + num_val)):]]
          

                for v, idx in [("train", train_idx), ("test", test_idx), ("val", val_idx)]:
                    mask = torch.zeros(data[node_type].num_nodes, dtype=torch.bool)
                    mask[idx] = True
                    data[node_type][f"{v}_mask"] = mask

        # 处理边
        for edge_type, edge_data in edges.groupby("type"):
            # 根据边的源节点和目标节点，确定它们所属的节点类型。这里使用 node_ilocs 字典来获取节点索引所对应的节点类型
            from_type = (edge_data["source"].apply(lambda x: node_ilocs[x][1]).drop_duplicates().values[0])
            to_type = (edge_data["target"].apply(lambda x: node_ilocs[x][1]).drop_duplicates().values[0])

            # 将边的源节点和目标节点的索引值转换为在 data 数据对象中的节点类型中的索引
            edge_data["source"] = edge_data["source"].apply(lambda x: node_ilocs[x][0])
            edge_data["target"] = edge_data["target"].apply(lambda x: node_ilocs[x][0])
            # 将经过调整的边信息转换为 PyTorch 张量形式，其中包含了边的源节点和目标节点
            edge_data = torch.from_numpy(
                edge_data.loc[:, ["source", "target"]].values.T
            )

            data[from_type, edge_type, to_type].edge_index = edge_data

        return data

    def print_dataset_info(self):
        """
        输出数据集的基本信息，如节点类型、边类型、每个节点的数量、边的数量等。
        适配异构图和同构图两种情况。
        """
        print("Dataset Information:")

        # 判断是否是异构图
        is_hetero = len(self.data.node_types) > 1

        if is_hetero:
            # 异构图的输出
            print("\nNode Types and Counts:")
            for node_type in self.data.node_types:
                num_nodes = self.data[node_type].num_nodes
                print(f"{node_type}: {num_nodes} nodes")

            print("\nEdge Types and Counts:")
            for edge_type in self.data.edge_types:
                edge_count = self.data[edge_type].edge_index.shape[1]
                print(f"{edge_type}: {edge_count} edges")
        else:
            # 同构图的输出
            num_nodes = self.data.num_nodes
            print(f"All nodes: {num_nodes} nodes")

            edge_count = self.data.edge_index.shape[1]
            print(f"All edges: {edge_count} edges")

        # 输出每种类别的节点数量
        if "domain_node" in self.data._node_store_dict:
            labels = self.data["domain_node"]["y"]
            label_counts = torch.bincount(labels)
            for i, count in enumerate(label_counts):
                print(f"Class {i}: {count} nodes")

        # 输出训练集、验证集和测试集的大小
        if "domain_node" in self.data._node_store_dict:
            domain_node = self.data["domain_node"]
            train_mask = domain_node["train_mask"]
            val_mask = domain_node["val_mask"]
            test_mask = domain_node["test_mask"]
            print(f"\nTrain Set Size: {train_mask.sum().item()} nodes")
            print(f"Validation Set Size: {val_mask.sum().item()} nodes")
            print(f"Test Set Size: {test_mask.sum().item()} nodes")


    # 将异构图转换成同构图
    def to_homogeneous(self, transform=None) -> Data:
        homo_data = self.data.clone()
        features_shape = sum(
            [node_features.shape[1] for _, node_features in homo_data.x_dict.items()]
        )
        mask_types = ["train_mask", "val_mask", "test_mask"]
        masks = {k: [] for k in mask_types}
        y = []

        node_map = {
            node_type: node_type for i, node_type in enumerate(homo_data.node_types)
        }
        edge_map = {
            edge_type: (node_map[edge_type[0]], node_map[edge_type[2]])
            for i, edge_type in enumerate(homo_data.edge_types)
        }

        l_padding = 0
        for node_type, node_features in homo_data.x_dict.items():
            node_features = node_features.numpy()
            r_padding = features_shape - node_features.shape[1] - l_padding
            features = []
            for node_feature in node_features:
                resized = np.pad(
                    node_feature,
                    (l_padding, r_padding),
                    "constant",
                    constant_values=(0, 0),
                )
                features.append(resized)

            if "y" in homo_data[node_type]:
                y.append(homo_data[node_type].y)
                for mask_type in mask_types:
                    masks[mask_type].append(homo_data[node_type][mask_type])
            else:
                y.append(torch.full((node_features.shape[0],), 2))
                for mask_type in mask_types:
                    masks[mask_type].append(
                        torch.zeros(node_features.shape[0], dtype=torch.bool)
                    )

            l_padding += node_features.shape[1]
            homo_data[node_type].x = torch.from_numpy(np.array(features)).float()

        homo_data = homo_data.to_homogeneous(add_edge_type=True, add_node_type=True)
        for mask_type, mask in masks.items():
            homo_data[mask_type] = torch.cat(mask)
        homo_data.y = torch.cat(y)
        homo_data.edge_map = edge_map
        num_nodes = homo_data.num_nodes

        if transform is not None:
            transform(homo_data)

        homo_data.num_nodes = num_nodes

        return homo_data

    @staticmethod
    def get_edge_map(data):
        if "edge_map" in data:
            return [
                (
                    str(edge_type),
                    (data.node_type == edge_node_types[0])
                    .nonzero()
                    .view(1, -1)
                    .cpu()
                    .numpy()[0],
                    (data.node_type == edge_node_types[1])
                    .nonzero()
                    .view(1, -1)
                    .cpu()
                    .numpy()[0],
                )
                for edge_type, edge_node_types in data.edge_map.items()
            ]
        else:
            return None


def load_graph(path):
    """
    加载图：输入数据集的路径，输出图的节点信息(字典类型),边信息(DataFrame格式),extras域名原始内容和标签信息(DataFrame格式)

    :param path: Directory of the stored graph
    :param not_multigraph: If True, multigraph edges are merged (parallel edges between same adjacent nodes)
    :returns: tuple of (nodes, edges, extras)
    """
    # 读取数据集中的文件路径
    directory = [os.path.join(path, f) for f in os.listdir(path)]
    files = [f for f in directory if os.path.isfile(f)]

    # ----------边文件处理----------
    # 读取边文件，得到edges(DataFrame格式)
    edges = [f for f in files if "edges" in f]
    if len(edges) > 0:
        edges = pd.read_csv(edges[0])  # 读取第一个边文件，在本项目里是edges.csv
    else:
        raise Exception("No 'edges.csv' file found in the path")
    # 重复的边整合
    edges_sorted = pd.DataFrame(
        np.sort(edges.loc[:, ["source", "target"]].values, axis=1),
        columns=["source", "target"],
    )
    edges_sorted["type"] = edges.type
    edges_sorted = edges_sorted.sort_values(["source", "target", "type"])
    # 输出重复边的数量
    # print(f"Remove parallel edges: {edges_sorted[edges_sorted.duplicated(['source', 'target'])].value_counts('type')}")
    edges = edges_sorted.drop_duplicates(["source", "target"]) # 删除重复边后的所有边
    
    # ----------节点文件处理----------
    graph_nodes = {}
    nodes = [f for f in files if "nodes" in f]
    if len(nodes) > 0:
        for n_type_file in nodes:
            n_type = n_type_file.split(".")[-2]
            nodes_df = pd.read_csv(n_type_file, index_col=0)
            graph_nodes[n_type] = nodes_df
    else:
        raise Exception("No 'nodes.<node_type>.csv' files found in the path")

    # ----------域名内容文件处理----------
    extras = [f for f in files if "extras" in f]
    if len(extras) > 0:
        extras = pd.read_csv(extras[0], index_col=0) # 读取第一个extras文件，第一列是索引列
    else:
        extras = None

    # 返回字典graph_nodes，edges和extras信息
    return graph_nodes, edges, extras




# 测试功能入口函数
def test_load_dataset():
    # 加载数据集
    dataset = DNS(root="./data/DNS")
    print(dataset[0])
    data = dataset[0]
    
    # 打印数据集中的所有边类型
    print("Edge Types in Data:")
    for edge_type in data.edge_types:
        print(edge_type)

    # 打印每个边类型的边索引（查看是否包含 edge_index）
    for edge_type in data.edge_types:
        print(f"Edge type: {edge_type}")
        edge_data = data[edge_type]
        if hasattr(edge_data, 'edge_index'):
            print(f"edge_index shape: {edge_data.edge_index.shape}")
        else:
            print("No edge_index found")

    # # 输出基本数据集信息
    # dataset.print_dataset_info()

    # # 获取domain_node的数据
    # domain_node_data = dataset.data["domain_node"]
    
    # # 获取无标签节点的索引
    # unknown_indices = domain_node_data.unknown_indices
    
    # # 打印无标签节点的数量
    # print(f"无标签节点数量: {unknown_indices.sum().item()}")

    # # 打印一些无标签节点的索引
    # print("无标签节点索引 (前10个):", unknown_indices.nonzero()[:10])

if __name__ == "__main__":
    test_load_dataset()