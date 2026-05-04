import torch
import torch.nn.functional as F

class FocalLoss(torch.nn.Module):
    def __init__(self, gamma=2, alpha=0.25, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, input, target):
        # 计算交叉熵损失
        ce_loss = F.nll_loss(input, target, reduction='none')

        # 计算预测概率
        pt = torch.exp(-ce_loss)  # pt = exp(-loss)

        # 计算加权因子
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def label_smoothing_loss(log_probs, targets, smoothing=0.1):
    """
    计算标签平滑的交叉熵损失。
    
    :param log_probs: 已计算 log_softmax 的预测值，形状为 [batch_size, num_classes]
    :param targets: 真实标签，形状为 [batch_size]
    :param smoothing: 平滑系数，范围在 [0, 1] 之间
    :return: 平滑后的交叉熵损失
    """
    # 获取类别数量
    num_classes = log_probs.size(1)

    # 将目标标签转换为 one-hot 编码
    one_hot = F.one_hot(targets, num_classes).float()

    # 平滑处理
    smoothed_labels = (1 - smoothing) * one_hot + smoothing / num_classes

    # 计算 smoothed cross-entropy loss
    loss = -torch.sum(smoothed_labels * log_probs, dim=1).mean()

    return loss

