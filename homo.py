import torch
import torch.nn.functional as F
import torch_geometric.transforms as T

from tqdm import tqdm
# from utils.util import plot_confusion_matrix, append_res_to_csv
from loader_pyg import DNS
from sklearn.metrics import f1_score,classification_report
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, HeteroConv


device = torch.device('cuda')
kg_path = lambda graph_name: f'data/{graph_name}'
transform=T.Compose([T.NormalizeFeatures(), T.ToUndirected()])
dataset = DNS(root=kg_path('DNS'),  num_test = 0.2, num_val = 0.1, transform=transform, test_balance_gt = False)
dataset.print_dataset_info()
# 是否将数据转换为同构图
# data = dataset.to_homogeneous().to(device)
data = dataset[0].to(device)

# 删除异构图中一些元路径
# del data[('ip_node', 'resolves', 'domain_node')]
# del data[('domain_node', 'rev_resolves', 'ip_node')]
# del data[('domain_node', 'similar', 'domain_node')]
# del data[('domain_node', 'apex', 'domain_node')]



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

    def forward(self, data):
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
        return F.log_softmax(self.lin(x_dict['domain_node']))
    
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


def test():
    model.eval()
    test_mask = data['domain_node'].test_mask
    out = model(data)
    pred = out.argmax(dim=-1) 
    test_micro = f1_score(data['domain_node'].y[test_mask].cpu(), pred[test_mask].cpu(),average='micro')
    cr = classification_report(data['domain_node'].y[test_mask].cpu(), pred[test_mask].cpu(),digits = 4)
    print('f1:',test_micro)
    # print(cr)
    return test_micro,cr




model = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device)
# model = HeteroGAT(data.metadata(), hidden_channels=256, out_channels=2, num_layers=2).to(device)
# model =model = HeteroSAGE(data.metadata(), hidden_channels=256, num_layers=2).to(device) HeteroGCN(data.metadata(), hidden_channels=256, out_channels=2, num_layers=2).to(device)
# model = GAT(data.x.size(1), hidden=128, classes=2).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=5e-4)




model.train()
best_res = 0
best_cr = None
with tqdm(total=100, desc='(T)') as pbar:
    for epoch in range(1,501):
        optimizer.zero_grad()
        out = model(data)
        train_mask = data['domain_node'].train_mask
        loss = F.nll_loss(out[train_mask], data['domain_node'].y[train_mask])
        loss.backward()
        optimizer.step()
        if(epoch % 10 == 0):
            res,cr = test()
            if(res > best_res):
                best_res = res
                best_cr = cr
                
                
print('------------')
print(best_res)
print(best_cr)

      




