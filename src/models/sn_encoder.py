import torch
import torch.nn as nn
from src.models.transformer_graph_conv import TransformeGraphConv
class Sn_encoder(nn.Module):
    def __init__(self, hidden_dim, nei_num, attn_drop, sc_ngcn):
        super(Sn_encoder, self).__init__()
        self.nei_num = nei_num
        self.node_level = nn.ModuleList([TransformeGraphConv(in_channels=128,    # 输入特征维度
                     out_channels=128,    # 输出特征维度
                        num_layers=3) for _ in range(2)])
        self.sc_ngcn = sc_ngcn

    def forward(self, nei_h, nei_index, sc_edge):
        embeds = []
        embeds.append(nei_h)
        for i in range(self.sc_ngcn):
            out = self.node_level[i](embeds[-1], sc_edge[0], sc_edge[1])
            embeds.append(out)

        return embeds[-1]