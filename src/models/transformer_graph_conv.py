import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import remove_self_loops, add_self_loops, softmax as te_softmax
from torch_geometric.typing import Adj, OptTensor
import math
from torch_scatter import scatter

class LayerAdaptiveAggregation(nn.Module):
    def __init__(self, num_layers, channels):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.ones(num_layers))
        self.layer_norm = nn.LayerNorm(channels)

    def forward(self, layer_outputs):
        # 归一化层权重
        weights = F.softmax(self.layer_weights, dim=0)

        # 加权聚合各层输出
        output = 0
        for i, h_i in enumerate(layer_outputs):
            output += weights[i] * h_i

        return self.layer_norm(output)

class TransformeGraphConv(MessagePassing):
    def __init__(self, in_channels: int, out_channels: int, num_layers: int = 1,
                 num_heads: int = 4, dropout: float = 0.6,
                 use_pos_enc: bool = True, aggr: str = 'add', **kwargs):
        super().__init__(aggr=aggr, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        self.use_pos_enc = use_pos_enc
        assert out_channels % num_heads == 0, "out_channels must be divisible by num_heads"

        # 输入投影层
        self.input_proj = nn.Linear(in_channels, out_channels)

        # 残差连接的投影层（处理维度不匹配的情况）
        self.residual_proj = nn.Linear(in_channels, out_channels) if in_channels != out_channels else None

        # Multi-head attention components
        self.q_linear = nn.Linear(out_channels, out_channels)
        self.k_linear = nn.Linear(out_channels, out_channels)
        self.v_linear = nn.Linear(out_channels, out_channels)
        self.o_linear = nn.Linear(out_channels, out_channels)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels * 4, out_channels)
        )

        # Layer normalization
        self.layer_norm1 = nn.LayerNorm(out_channels)
        self.layer_norm2 = nn.LayerNorm(out_channels)
        self.layer_norm3 = nn.LayerNorm(out_channels)

        # Original GatedGraphConv components
        self.weight = nn.Parameter(torch.Tensor(num_layers, out_channels, out_channels))

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 添加边特征注意力
        self.edge_attn = nn.Sequential(
            nn.Linear(out_channels * 2, out_channels),
            nn.LeakyReLU(),
            nn.Linear(out_channels, num_heads)
        )

        # 添加全局节点注意力
        self.global_attn = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.LeakyReLU(),
            nn.Linear(out_channels, 1)
        )

        self.layer_norm_add = nn.LayerNorm(out_channels)

        # 位置编码
        if use_pos_enc:
            self.pos_encoder = EnhancedPositionalEncoding(out_channels, dropout)

        self.reset_parameters()

        self.layer_adaptive = LayerAdaptiveAggregation(num_layers, out_channels)

        self.update_gate = nn.Linear(out_channels * 2, out_channels)
        self.layer_norm_gate = nn.LayerNorm(out_channels)

    def reset_parameters(self):
        """初始化所有参数"""
        nn.init.xavier_uniform_(self.input_proj.weight)
        if self.residual_proj is not None:
            nn.init.xavier_uniform_(self.residual_proj.weight)
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.q_linear.weight)
        nn.init.xavier_uniform_(self.k_linear.weight)
        nn.init.xavier_uniform_(self.v_linear.weight)
        nn.init.xavier_uniform_(self.o_linear.weight)

    def forward(self, x: torch.Tensor, edge_index: Adj,
                edge_weight: OptTensor = None) -> torch.Tensor:
        """前向传播"""
        layer_outputs = []

        # 保存原始输入用于残差连接
        original_x = x

        # 首先将输入投影到所需的维度
        x = self.input_proj(x)

        # 添加位置编码
        if self.use_pos_enc:
            x = self.pos_encoder(x)

        # 添加自环
        edge_index, edge_weight = remove_self_loops(edge_index, edge_weight)
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight)

        h = x
        for i in range(self.num_layers):
            # 保存当前层的输入作为残差
            residual = h

            # 1. 多头注意力层
            att_out = self._sdaf_multi_head_attention(h, edge_index, edge_weight)
            att_out = self.layer_norm1(residual + self.dropout(att_out))

            # 2. 前馈网络
            residual = att_out
            ff_out = self.ffn(att_out)
            ff_out = self.layer_norm2(residual + self.dropout(ff_out))

            # 3. 图卷积操作
            m = torch.matmul(ff_out, self.weight[i])
            m = self.propagate(edge_index, x=m, edge_weight=edge_weight)

            h = self.layer_norm_add(h + m)

            # 4. 最后的残差连接和归一化
            # 使用原始输入的投影作为残差
            if i == self.num_layers - 1:  # 只在最后一层添加原始输入的残差
                if self.residual_proj is not None:
                    residual_connection = self.residual_proj(original_x)
                else:
                    residual_connection = original_x
                h = self.layer_norm3(h + residual_connection)

            layer_outputs.append(h)
        # 自适应聚合各层输出
        h = self.layer_adaptive(layer_outputs)
        return h

    def _sdaf_multi_head_attention(self, x, edge_index, edge_weight):
        """增强的多头注意力"""
        n_nodes = x.size(0)
        row, col = edge_index

        # 1. 原有的多头注意力计算
        q = self.q_linear(x).view(n_nodes, self.num_heads, self.head_dim)
        k = self.k_linear(x).view(n_nodes, self.num_heads, self.head_dim)
        v = self.v_linear(x).view(n_nodes, self.num_heads, self.head_dim)

        # 2. 添加边特征注意力
        edge_features = torch.cat([x[row], x[col]], dim=-1)
        edge_attn_weights = self.edge_attn(edge_features).softmax(dim=-1)

        # 3. 组合注意力权重
        q_i = q[row].view(-1, self.num_heads, self.head_dim)
        k_j = k[col].view(-1, self.num_heads, self.head_dim)

        attn_scores = (q_i * k_j).sum(dim=-1) / math.sqrt(self.head_dim)
        attn_scores = attn_scores * edge_attn_weights

        if edge_weight is not None:
            attn_scores = attn_scores * edge_weight.view(-1, 1)

        attn_probs = te_softmax(attn_scores, row)
        attn_probs = self.dropout(attn_probs)

        # 4. 全局节点注意力
        global_scores = self.global_attn(x)
        global_attn = torch.sigmoid(global_scores)

        # 5. 注意力加权聚合
        v_j = v[col].view(-1, self.num_heads, self.head_dim)
        out = scatter(attn_probs.unsqueeze(-1) * v_j,
                      row, dim=0, dim_size=n_nodes, reduce='sum')

        # 结合全局注意力
        out = out * global_attn.view(-1, 1, 1)

        return self.o_linear(out.view(n_nodes, -1))

    def message(self, x_j: torch.Tensor, edge_weight: OptTensor) -> torch.Tensor:
        """定义消息传递方式"""
        return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class EnhancedPositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 静态位置编码
        self.static_pe = PositionalEncoding(d_model, dropout, max_len)

        # 可学习的位置编码
        self.learned_pe = nn.Parameter(torch.randn(max_len, d_model))

        # 融合门控
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 获取两种位置编码
        static_pos = self.static_pe(x)
        learned_pos = self.learned_pe[:x.size(0)]

        # 自适应融合
        gate = self.fusion_gate(torch.cat([static_pos, learned_pos], dim=-1))
        pos_encoding = gate * static_pos + (1 - gate) * learned_pos

        return self.dropout(x + pos_encoding)