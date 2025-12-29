import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from src.models.mp_encoder import Mp_encoder
from src.models.sn_encoder import Sn_encoder
from src.models.distillation import ReciprocalDistillation


class Encoder(nn.Module):
    def __init__(self, hidden_dim, feats_dim_list, feat_drop, attn_drop, P,
                 nei_num, tau, lam, mp_ngcn, sn_ngcn, drug_num, microbe_num):
        super(Encoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.feats_dim = feats_dim_list
        self.fc_list = nn.Linear(self.feats_dim, hidden_dim, bias=True)
        nn.init.xavier_normal_(self.fc_list.weight, gain=1.414)
        self.mp_ngcn = mp_ngcn
        self.sn_ngcn = sn_ngcn

        if feat_drop > 0:
            self.feat_drop = nn.Dropout(0.1)
        else:
            self.feat_drop = lambda x: x
        self.mp = Mp_encoder(P, hidden_dim, attn_drop, self.mp_ngcn, drug_num, microbe_num)
        self.sn = Sn_encoder(hidden_dim, nei_num, attn_drop, self.sn_ngcn)
        self.distillation_d = ReciprocalDistillation(hidden_dim, hidden_dim)
        self.distillation_m = ReciprocalDistillation(hidden_dim, hidden_dim)

    def forward(self, feats, pos, mps, nei_index, sn_edge, mp_edge, epoch):
        h_all = F.elu(self.feat_drop(self.fc_list(feats)))
        z_mp = self.mp(h_all, mps, mp_edge)
        z_sn = self.sn(h_all, nei_index, sn_edge)
        loss = self.distillation_d(z_mp[:len(pos[0]), :], z_sn[:len(pos[0]), :]) + \
               self.distillation_m(z_mp[len(pos[0]):, :], z_sn[len(pos[0]):, :])
        return loss

    def get_embeds_sn(self, feats, nei_index, sn_edge):
        h = F.elu(self.fc_list(feats))
        z_sn = self.sn(h, nei_index, sn_edge)
        return z_sn


class NN(nn.Module):
    def __init__(self, ninput, nhidden, noutput, nlayers, dropout=0.5):
        super(NN, self).__init__()
        self.dropout = dropout
        self.nlayers = nlayers
        self.encode = torch.nn.ModuleList([
            torch.nn.Linear(ninput, noutput) for l in range(self.nlayers)])

    def forward(self, x):
        for l, linear in enumerate(self.encode):
            x = F.relu(linear(x))
        return x


class MDA_Decoder(nn.Module):
    def __init__(self, microbe_num, Drug_num, Nodefeat_size, nhidden, nlayers, dropout=0.3):
        super(MDA_Decoder, self).__init__()
        self.dropout = dropout
        self.nlayers = nlayers
        self.drug_num = Drug_num
        self.microbe_num = microbe_num

        self.mlp_layers = nn.ModuleList([
            nn.Linear(Nodefeat_size if l == 0 else Nodefeat_size, Nodefeat_size) for l in range(nlayers)
        ])

        self.linear = nn.Linear(Nodefeat_size, 1)
        self.drug_linear = nn.Linear(Nodefeat_size, Nodefeat_size)
        self.microbe_linear = nn.Linear(Nodefeat_size, Nodefeat_size)

    def forward(self, nodes_features, drug_index, microbe_index):
        microbe_features = nodes_features[microbe_index]
        drug_features = nodes_features[drug_index]

        # 映射到交互空间
        microbe_features = self.microbe_linear(microbe_features)
        drug_features = self.drug_linear(drug_features)

        # 1. 获取交互特征 (Pairwise Features)
        pair_nodes_features = drug_features * microbe_features

        # 2. 经过 MLP 提取深度特征
        for l, mlp in enumerate(self.mlp_layers):
            pair_nodes_features = F.relu(mlp(pair_nodes_features))

        pair_nodes_features = F.dropout(pair_nodes_features, self.dropout)

        # 3. 最终预测分数
        output = self.linear(pair_nodes_features)

        # === 修改点：同时返回预测值和用于可视化的交互特征 ===
        return torch.sigmoid(output), pair_nodes_features


class MDA_Graph(nn.Module):

    def __init__(self, PNN_hyper, DECO_hyper, microbe_num, Drug_num, dropout, args_pre, feats_dim_list, P,
                 train_type=1):
        super(MDA_Graph, self).__init__()
        self.mp_nn = NN(PNN_hyper[0], PNN_hyper[1], PNN_hyper[2], PNN_hyper[3], dropout)
        self.sn_nn = NN(PNN_hyper[0], PNN_hyper[1], PNN_hyper[2], PNN_hyper[3], dropout)
        self.MDA_Decoder = MDA_Decoder(microbe_num, Drug_num, DECO_hyper[0], DECO_hyper[0], DECO_hyper[2], dropout)
        self.LayerNorm = torch.nn.LayerNorm(DECO_hyper[0])

        self.encoder = Encoder(args_pre.hidden_dim, feats_dim_list, args_pre.feat_drop, args_pre.attn_drop,
                               P, args_pre.nei_num, args_pre.tau, args_pre.lam, args_pre.mp_ngcn, args_pre.sn_ngcn,
                               Drug_num, microbe_num)
        self.encoder.cuda()
        self.drug_num = Drug_num
        self.microbe_num = microbe_num

    def forward(self, microbe_index, drug_index, feats, pos, mps, nei_index, sn_edge, mp_edge, epoch):
        loss = self.encoder(feats, pos, mps, nei_index, sn_edge, mp_edge, epoch)

        embs_sn = self.encoder.get_embeds_sn(feats, nei_index, sn_edge)
        embs_sn = self.sn_nn(embs_sn)
        embs_sn = self.LayerNorm(embs_sn)
        Nodes_features = embs_sn

        # Decoder 修改点：接收两个返回值
        output, pair_features = self.MDA_Decoder(Nodes_features, drug_index, microbe_index)
        output = output.view(-1)

        # === 修改点：返回 output, loss, 和 pair_features ===
        # 注意：这里我们把原来的 Nodes_features 换成了 pair_features
        return output, loss, Nodes_features
