import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math


class EMA:
    """Exponential Moving Average for model parameters"""

    def __init__(self, beta=0.999):
        super().__init__()
        self.beta = beta

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


class VICRegRegularizer(nn.Module):
    def __init__(self, num_features, variance_mu=30, covariance_v=0.6):
        super().__init__()
        self.num_features = num_features
        self.variance_mu = variance_mu
        self.covariance_v = covariance_v

    def forward(self, x, y):
        # Variance loss (maintains feature variance)
        std_x = torch.sqrt(x.var(dim=0) + 1e-04)
        std_y = torch.sqrt(y.var(dim=0) + 1e-04)
        var_loss = torch.mean(F.relu(1 - std_x)) + torch.mean(F.relu(1 - std_y))

        # Covariance loss (decorrelates feature dimensions)
        batch_size = x.shape[0]
        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)
        cov_x = (x.T @ x) / (batch_size - 1)
        cov_y = (y.T @ y) / (batch_size - 1)

        diagonal = torch.eye(self.num_features, device=x.device)
        # Power of 2 on off-diagonal elements
        cov_loss = (cov_x * (1 - diagonal)).pow(2).sum() / self.num_features + \
                   (cov_y * (1 - diagonal)).pow(2).sum() / self.num_features

        loss = self.variance_mu * var_loss + self.covariance_v * cov_loss
        return loss


class ReciprocalDistillation(nn.Module):
    def __init__(
            self,
            struct_hidden_dim,
            sem_hidden_dim,
            projection_dim=128,
            prediction_dim=128,
            momentum=0.999,
            temperature=0.1,
            use_simsiam=True,
            use_vic_reg_regularizer=True,
            lambda_alig=1.5,
            lambda_reg=0.1
    ):
        super().__init__()
        self.temperature = temperature
        self.use_simsiam = use_simsiam
        self.use_vic_reg_regularizer = use_vic_reg_regularizer

        self.lambda_alig = lambda_alig
        self.lambda_reg = lambda_reg

        # --- Modality-Specific Online Encoders ---
        self.online_encoder_struct = nn.Sequential(
            nn.Linear(struct_hidden_dim, struct_hidden_dim),
            nn.LayerNorm(struct_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(struct_hidden_dim, struct_hidden_dim)
        )
        self.online_encoder_sem = nn.Sequential(
            nn.Linear(sem_hidden_dim, sem_hidden_dim),
            nn.LayerNorm(sem_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(sem_hidden_dim, sem_hidden_dim)
        )

        hidden_dim = struct_hidden_dim
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim)
        )
        self.predictor = nn.Sequential(
            nn.Linear(projection_dim, prediction_dim),
            nn.LayerNorm(prediction_dim),
            nn.ReLU(inplace=True),
            nn.Linear(prediction_dim, projection_dim)
        )

        # --- Target Networks ---
        self.target_encoder_struct = None
        self.target_encoder_sem = None
        self.target_projector = None  # Projector 仍然是共享的，所以只有一个
        self.momentum = momentum
        self.ema_updater = EMA(momentum)

        # VICReg regularizer (作用于共享的projection space)
        if use_vic_reg_regularizer:
            self.vicreg_reg = VICRegRegularizer(projection_dim)

        self._init_target_networks()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _init_target_networks(self):
        self.target_encoder_struct = copy.deepcopy(self.online_encoder_struct)
        self.target_encoder_sem = copy.deepcopy(self.online_encoder_sem)
        self.target_projector = copy.deepcopy(self.projector)

        # <<< MODIFIED: 分别禁用梯度
        for param in self.target_encoder_struct.parameters():
            param.requires_grad = False
        for param in self.target_encoder_sem.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def _update_target_networks(self):
        for online, target in zip(self.online_encoder_struct.parameters(), self.target_encoder_struct.parameters()):
            target.data = self.ema_updater.update_average(target.data, online.data)
        for online, target in zip(self.online_encoder_sem.parameters(), self.target_encoder_sem.parameters()):
            target.data = self.ema_updater.update_average(target.data, online.data)

        # Projector的更新不变
        for online, target in zip(self.projector.parameters(), self.target_projector.parameters()):
            target.data = self.ema_updater.update_average(target.data, online.data)

    def forward(self, z_struct, z_sem):  # <<< MODIFIED: 参数名更清晰
        # --- Online Path ---
        # <<< MODIFIED: 使用各自的专属encoder
        online_feat_struct = self.online_encoder_struct(z_struct)
        online_feat_sem = self.online_encoder_sem(z_sem)

        # 后续进入共享网络
        online_proj_struct = self.projector(online_feat_struct)
        online_proj_sem = self.projector(online_feat_sem)
        online_pred_struct = self.predictor(online_proj_struct)
        online_pred_sem = self.predictor(online_proj_sem)

        total_loss = 0
        distill_loss = 0
        reg_loss = 0

        if self.use_simsiam:
            with torch.no_grad():
                target_feat_struct = self.target_encoder_struct(z_struct)
                target_feat_sem = self.target_encoder_sem(z_sem)
                # 进入共享的target projector
                target_proj_struct = self.target_projector(target_feat_struct)
                target_proj_sem = self.target_projector(target_feat_sem)

            loss1 = self.simsiam_loss(online_pred_struct, target_proj_sem)
            loss2 = self.simsiam_loss(online_pred_sem, target_proj_struct)
            distill_loss = (loss1 + loss2) * 0.5
            total_loss += self.lambda_alig * distill_loss

        if self.use_vic_reg_regularizer:
            reg_loss = self.vicreg_reg(online_proj_struct, online_proj_sem)
            total_loss += self.lambda_reg * reg_loss

        self._update_target_networks()
        return total_loss

    def simsiam_loss(self, pred, target):
        pred = F.normalize(pred, dim=-1, p=2)
        target = F.normalize(target, dim=-1, p=2)
        return -(pred * target).sum(dim=-1).mean()