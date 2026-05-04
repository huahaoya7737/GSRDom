import torch
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, HeteroConv, Linear
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import HANConv
from torch.nn import Linear, LeakyReLU
import torch_geometric.transforms as T


# 图卷积神经网络定义
class GCN(torch.nn.Module):

    def __init__(self, features, hidden, classes):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(features, hidden)  
        self.conv2 = GCNConv(hidden, classes)  

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x) 
        x = F.dropout(x, training=self.training)  # dropout层，防止过拟合
        x = self.conv2(x, edge_index)  # 第二层卷积层
        # 将经过两层卷积得到的特征输入log_softmax函数得到概率分布
        return x , F.log_softmax(x)



# 图注意力网络定义 
class GAT(torch.nn.Module):
    def __init__(self, features, hidden, classes, heads=2):
        super(GAT, self).__init__()
        self.gat1 = GATConv(features, hidden, heads) 
        self.gat2 = GATConv(hidden*heads, classes)  

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.gat1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.gat2(x, edge_index)

        return x , F.log_softmax(x)



class HeteroSAGE(torch.nn.Module):
    def __init__(self, metadata, hidden_channels, num_layers):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.act = torch.nn.PReLU()
        self.lin = torch.nn.Linear(hidden_channels, 2)  # 2是类别数
        self.dropout = torch.nn.Dropout(p=0.15)
        self.bn = torch.nn.BatchNorm1d(hidden_channels, momentum=0.01)
        for _ in range(num_layers):
            conv = HeteroConv({
                edge_type: SAGEConv((-1,-1), hidden_channels)
                for edge_type in metadata[1]
            })
            self.convs.append(conv)

    def forward(self, data, return_embeddings=False):
        layer = 1
        x_dict, edge_index_dict = data.x_dict, data.edge_index_dict
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.leaky_relu(x) for key, x in x_dict.items()}
            if(layer < 2):
                for item in list(x_dict.keys()):
                    x_dict[item] = self.dropout(x_dict[item])
                    x_dict[item] = self.bn(x_dict[item])
                layer = layer + 1
        
        if return_embeddings:
            # return x_dict['domain_node']  # 返回节点嵌入
            return F.log_softmax(self.lin(x_dict['domain_node']), dim=-1), x_dict['domain_node']
        return F.log_softmax(self.lin(x_dict['domain_node']), dim=-1)


# 异构HeteroGAT定义
class HeteroGAT(torch.nn.Module):
    def __init__(self, metadata, hidden_channels, out_channels, num_layers):
        super().__init__()

        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv({
                edge_type: GATConv((-1,-1), hidden_channels, heads=2, add_self_loops=False)
                for edge_type in metadata[1]
            })
            self.convs.append(conv)

        self.lin = torch.nn.Linear(hidden_channels * 2, out_channels)

    def forward(self, data):
        x_dict, edge_index_dict = data.x_dict, data.edge_index_dict
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.leaky_relu(x) for key, x in x_dict.items()}
        #
        return F.log_softmax(self.lin(x_dict['domain_node']), dim=-1)
    
# 异构HeteroGCN定义
class HeteroGCN(torch.nn.Module):
    def __init__(self, metadata, hidden_channels, out_channels, num_layers):
        super().__init__()

        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv({
                edge_type: GCNConv((-1,-1), hidden_channels, add_self_loops=False)
                for edge_type in metadata[1]
            })
            self.convs.append(conv)

        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, data):
        x_dict, edge_index_dict = data.x_dict, data.edge_index_dict
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.leaky_relu(x) for key, x in x_dict.items()}
        return F.softmax(self.lin(x_dict['domain_node']),-1)

