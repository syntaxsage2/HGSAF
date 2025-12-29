import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(SEBlock, self).__init__()
        # 确保中间层维度最小为1
        mid_channels = max(in_channels // reduction, 1)

        self.fc = nn.Sequential(
            # 压缩：将特征降维，捕获通道间的依赖关系
            nn.Linear(in_channels, mid_channels, bias=False),
            nn.ReLU(),
            # 激励：恢复维度，输出每个通道的权重
            nn.Linear(mid_channels, in_channels, bias=False),
            nn.Sigmoid()  # 权重限制在 0~1 之间
        )

    def forward(self, x):
        # x: [N, C]
        # Global Average Pooling: 获取全局上下文信息
        w = x.mean(dim=0, keepdim=True)  # [1, C]
        # 计算重要性权重
        w = self.fc(w)
        # 重标定特征：原始特征 * 权重
        return x * w

class AF_GCN(nn.Module):
    def __init__(self, out_ft, bias=True):
        super(AF_GCN, self).__init__()

        # 1. 基础图卷积
        self.gated_gc = GCNConv(in_channels=out_ft, out_channels=out_ft)

        # 2. 通道注意力 (Feature Attention)
        self.se_block = SEBlock(in_channels=out_ft, reduction=4)

        # 3. 自适应融合门控 (Adaptive Fusion Gate)
        self.fusion_gate = nn.Parameter(torch.FloatTensor([0.0]))

        self.act = nn.PReLU()

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.001)
        else:
            self.register_parameter('bias', None)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=1.414)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, seq, edge_index, edge_weight):
        h_neighbor = self.gated_gc(seq, edge_index, edge_weight)

        # 使用 SE-Block 对聚合来的邻居信息进行筛选
        h_neighbor = self.se_block(h_neighbor)

        # 计算融合系数 alpha (范围 0~1)
        alpha = torch.sigmoid(self.fusion_gate)

        # 动态融合：alpha * 邻居信息 + (1-alpha) * 自身原始信息
        out = alpha * h_neighbor + (1 - alpha) * seq

        if self.bias is not None:
            out += self.bias

        # --- 步骤 4: 激活与Dropout ---
        out = F.dropout(out, 0.95, training=self.training)
        return self.act(out)


class Mp_encoder(nn.Module):
    def __init__(self, P, hidden_dim, attn_drop, mp_ngcn, drug_num, protein_num):
        super(Mp_encoder, self).__init__()
        self.P = P

        self.node_level = nn.ModuleList([AF_GCN(out_ft=hidden_dim) for _ in range(3)])

        self.gat_heads = 4
        self.dropout = 0.
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.feat_drop = nn.Dropout(0.2)
        self.mp_ngcn = mp_ngcn

        self.drug_num = drug_num
        self.protein_num = protein_num

    def forward(self, h, mps, mp_edge):
        embeds = []
        embeds.append(h)

        edge_index_1373 = mp_edge[0]
        edge_weight_1373 = mp_edge[1]
        edge_index_173 = mp_edge[2]
        edge_weight_173 = mp_edge[3]

        # 调用新的 AF_GCN
        embeds.append(self.node_level[0](embeds[0][:self.drug_num, :], edge_index_1373, edge_weight_1373))
        embeds.append(self.node_level[1](embeds[0][self.drug_num:, :], edge_index_173, edge_weight_173))

        z_mp = torch.cat((embeds[-2], embeds[-1]))

        return z_mp