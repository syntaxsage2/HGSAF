import time
import os
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc as sklearn_auc
from tqdm import tqdm

from src.models.model import MDA_Graph
from src.utils.load_data import load_data
from src.utils.utils import accuracy1, mcc1, auc1, aupr1, f11
from src.processdata import first_spilt_label, add_mda_info
from src.utils.visualize_utils import plot_link_separation_umap, plot_training_comparison_tsne  # 确保此函数已添加到 utils 中
import os
# === 新增：解决 Windows 下 joblib 报错 ===
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

class FocalLoss(nn.Module):
    """
    Focal Loss implementation.
    """

    def __init__(self, alpha=1.0, gamma=2.0, reduction='sum'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss


class ExperimentTrainer:
    """
    Encapsulates the entire training, evaluation, and results logging pipeline.
    """

    def __init__(self, args, data_folds):
        self.args = args
        self.drugfeat, self.microbefeat, self.adj, self.folds, self.nodefeatures = data_folds

        # Metrics storage for cross-validation
        self.fold_num = 5 if args.crossvalidation else 1
        self.fold_acc_score = np.zeros(self.fold_num)
        self.fold_auc1_score = np.zeros(self.fold_num)
        self.fold_aupr1_score = np.zeros(self.fold_num)
        self.fold_mcc1_score = np.zeros(self.fold_num)
        self.fold_f11_score = np.zeros(self.fold_num)

        # For plotting curves
        self.fold_fpr, self.fold_tpr, self.fold_roc_auc = [], [], []
        self.fold_recall, self.fold_precision = [], []

    def _train_epoch(self, model, optimizer, link_mda_id_train, train_mda_inter_mat, feats, pos, mps, nei_index,
                     sn_edge, mp_edge, epoch):
        model.train()
        optimizer.zero_grad()
        row_mda_id, col_mda_id = link_mda_id_train.permute(1, 0)
        drug_index = row_mda_id
        protein_index = col_mda_id + train_mda_inter_mat.shape[0]

        # Model forward now returns: output, loss, pair_features
        output, loss_encoder, _ = model(protein_index, drug_index, feats, pos, mps, nei_index, sn_edge, mp_edge, epoch)

        preds = output
        targets = train_mda_inter_mat[row_mda_id, col_mda_id]
        loss_focal = FocalLoss()(preds, targets)
        loss_all = self.args.encoder_loss_rate * loss_focal + loss_encoder * (1 - self.args.encoder_loss_rate)
        loss_all.backward()
        optimizer.step()

    def _test_epoch(self, model, link_mda_id_test, test_mda_inter_mat, feats, pos, mps, nei_index, sn_edge, mp_edge,
                    epoch):
        model.eval()
        with torch.no_grad():
            drug_index_all = torch.arange(self.args.drug_num).view(-1, 1).repeat(1, self.args.microbe_num)
            protein_index_all = torch.arange(self.args.microbe_num).repeat(self.args.drug_num, 1) + self.args.drug_num
            if self.args.cuda:
                drug_index_all, protein_index_all = drug_index_all.cuda(), protein_index_all.cuda()

            # === 修改点：我们要画 Drug vs Microbe，所以需要 Node Features (encoder_embeds) ===
            # model 的第3个返回值应该是 Node Features (请确保 model.py 里也是这样返回的)
            full_output, _, features = model(protein_index_all.long().flatten(),
                                             drug_index_all.long().flatten(),
                                             feats, pos, mps, nei_index,
                                             sn_edge, mp_edge, epoch)

            full_preds_matrix = full_output.view(self.args.drug_num, self.args.microbe_num)
            row_mda_id, col_mda_id = link_mda_id_test.permute(1, 0)
            preds_on_test_set = full_preds_matrix[row_mda_id, col_mda_id]
            targets_on_test_set = test_mda_inter_mat[row_mda_id, col_mda_id]

            return preds_on_test_set, targets_on_test_set, full_preds_matrix, features

    def _log_results(self, fold_index):
        print("\n-***************************************----")
        print("acc socre:{} avg:{} var:{}".format(self.fold_acc_score, np.mean(self.fold_acc_score),
                                                  np.std(self.fold_acc_score)))
        print("auc socre:{} avg:{} var:{}".format(self.fold_auc1_score, np.mean(self.fold_auc1_score),
                                                  np.std(self.fold_auc1_score)))
        print("aupr score:{} avg:{} var:{}".format(self.fold_aupr1_score, np.mean(self.fold_aupr1_score),
                                                   np.std(self.fold_aupr1_score)))
        print("f11 score:{} avg:{} var:{}".format(self.fold_f11_score, np.mean(self.fold_f11_score),
                                                  np.std(self.fold_f11_score)))
        print("mcc1 score:{} avg:{} var:{}".format(self.fold_mcc1_score, np.mean(self.fold_mcc1_score),
                                                   np.std(self.fold_mcc1_score)))

        log_file_path = f"results/logs/Logs_{self.args.dataset}.txt"
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        with open(log_file_path, "a") as log_file:
            if fold_index == 0:
                log_file.write("-*********time:{} dataset：{}****ratios:(1:{})**********----\n".format(
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self.args.dataset, self.args.rate))

            log_file.write("acc score:{} avg:{} var:{}\n".format(self.fold_acc_score, np.mean(self.fold_acc_score),
                                                                 np.std(self.fold_acc_score)))
            log_file.write("auc score:{} avg:{} var:{}\n".format(self.fold_auc1_score, np.mean(self.fold_auc1_score),
                                                                 np.std(self.fold_auc1_score)))
            log_file.write("aupr score:{} avg:{} var:{}\n".format(self.fold_aupr1_score, np.mean(self.fold_aupr1_score),
                                                                  np.std(self.fold_aupr1_score)))
            log_file.write("f11 score:{} avg:{} var:{}\n".format(self.fold_f11_score, np.mean(self.fold_f11_score),
                                                                 np.std(self.fold_f11_score)))
            log_file.write("mcc1 score:{} avg:{} var:{}\n".format(self.fold_mcc1_score, np.mean(self.fold_mcc1_score),
                                                                  np.std(self.fold_mcc1_score)))
            if fold_index == self.fold_num - 1:
                log_file.write("-***************************************----\n")

    def run_cross_validation(self):
        t_start = time.time()
        train_pos, val_pos, test_train_pos, test_train_label, \
            test_val_pos, test_val_label, _ = first_spilt_label(
            self.adj, self.folds, self.args.seed, self.args.dataset, self.args.pos_num, self.args.isradom
        )

        for i in range(self.fold_num):
            print(f"\n----- Starting Fold {i + 1}/{self.fold_num} -----")
            # 1. 准备数据
            ori_mda_inter_mat = -np.ones((self.args.drug_num, self.args.microbe_num))
            for j, inter in enumerate(test_train_pos[i]):
                ori_mda_inter_mat[inter[0], inter[1]] = test_train_label[i][j]
            for j, inter in enumerate(test_val_pos[i]):
                ori_mda_inter_mat[inter[0], inter[1]] = test_val_label[i][j]
            ori_mda_inter_mat = torch.FloatTensor(ori_mda_inter_mat)
            ori_val_interact_pos = torch.LongTensor(test_val_pos[i])

            nei_index, feats, mps, poss, sn_edge, mp_edge = load_data(self.args.dataset, i)

            # 2. 初始化模型
            model = MDA_Graph(
                PNN_hyper=[self.args.microbe_input, self.args.pnn_nhid, self.args.hidden_dim, self.args.nn_nlayers],
                DECO_hyper=[self.args.hidden_dim, self.args.MDA_nhid, self.args.MDA_nlayers],
                microbe_num=self.args.microbe_num, Drug_num=self.args.drug_num, dropout=self.args.dropout,
                args_pre=self.args, feats_dim_list=feats.shape[0], P=int(len(mps)))

            optimizer = optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=1e-5)

            if self.args.cuda:
                model.cuda()
                ori_mda_inter_mat, ori_val_interact_pos = ori_mda_inter_mat.cuda(), ori_val_interact_pos.cuda()
                feats, mps, poss, nei_index, sn_edge, mp_edge = self.move_to_cuda(feats, mps, poss, nei_index, sn_edge,
                                                                                  mp_edge)
            os.makedirs("results/embeddings", exist_ok=True)
            # ======================================================
            # 1. Before Training: 只保存数据
            # ======================================================
            if i == 0:
                print(">>> Saving 'Before Training' embeddings...")
                model.eval()
                with torch.no_grad():
                    random_feats = torch.randn_like(feats)
                    if self.args.cuda: random_feats = random_feats.cuda()

                    _, _, _, initial_node_embeds = self._test_epoch(
                        model, ori_val_interact_pos, ori_mda_inter_mat,
                        random_feats, poss, mps, nei_index, sn_edge, mp_edge, 0
                    )

                    # === 核心修改：保存为 .npy 文件 ===
                    np.save(
                        f"results/embeddings/{self.args.dataset}_before_embeds.npy",
                        initial_node_embeds.detach().cpu().numpy()
                    )
                    print(">>> Before embeddings saved.")
            # 3. 正常训练循环 (使用真实 Feats)
            best_acc_on_val = 0.0
            last_epoch_full_output = torch.ones(self.args.drug_num * self.args.microbe_num,
                                                device='cuda' if self.args.cuda else 'cpu')

            for epoch in tqdm(range(self.args.epochs), desc=f"Fold {i + 1} Training Progress"):
                mda_list, train_interact_pos, _ = add_mda_info(self.args.microbe_num, self.args.drug_num,
                                                               ori_mda_inter_mat, len(self.adj) // 2, train_pos[i],
                                                               val_pos[i], test_val_pos, last_epoch_full_output, epoch,
                                                               self.args, self.args.rate, model)
                mda_inter_mat = torch.FloatTensor(mda_list)
                train_interact_pos = torch.LongTensor(train_interact_pos)
                if self.args.cuda:
                    mda_inter_mat, train_interact_pos = mda_inter_mat.cuda(), train_interact_pos.cuda()

                self._train_epoch(model, optimizer, train_interact_pos, mda_inter_mat, feats, poss, mps, nei_index,
                                  sn_edge, mp_edge, epoch)
                scheduler.step()

                preds, targets, full_preds_matrix, _ = self._test_epoch(
                    model, ori_val_interact_pos, ori_mda_inter_mat,
                    feats, poss, mps, nei_index, sn_edge, mp_edge, epoch
                )
                last_epoch_full_output = full_preds_matrix.flatten()

                current_acc_on_val = accuracy1(preds, targets)
                if current_acc_on_val > best_acc_on_val:
                    best_acc_on_val = current_acc_on_val

            # ======================================================
            # 4. 训练结束：获取 After Embedding 并画图
            # ======================================================
            final_preds, final_targets, full_preds_matrix, final_node_embeds = self._test_epoch(
                model, ori_val_interact_pos, ori_mda_inter_mat,
                feats, poss, mps, nei_index, sn_edge, mp_edge, self.args.epochs
            )

            # 保存预测结果 (不变)
            pred_txt_path = f"results/predictions/{self.args.dataset}_predictions_fold_{i + 1}.txt"
            os.makedirs(os.path.dirname(pred_txt_path), exist_ok=True)
            np.savetxt(pred_txt_path, full_preds_matrix.detach().cpu().numpy(), fmt='%.6f')

            if i == 0:
                print(">>> Saving 'After Training' embeddings...")
                # === 核心修改：保存为 .npy 文件 ===
                np.save(
                    f"results/embeddings/{self.args.dataset}_after_embeds.npy",
                    final_node_embeds.detach().cpu().numpy()
                )
                print(">>> After embeddings saved.")

            # 5. 记录指标
            targets_cpu, preds_cpu = final_targets.cpu(), final_preds.cpu()
            self.fold_acc_score[i] = round(accuracy1(preds_cpu, targets_cpu), 4)
            self.fold_auc1_score[i] = round(auc1(preds_cpu, targets_cpu), 4)
            self.fold_aupr1_score[i] = round(aupr1(preds_cpu, targets_cpu), 4)
            self.fold_mcc1_score[i] = round(mcc1(preds_cpu, targets_cpu), 4)
            self.fold_f11_score[i] = round(f11(preds_cpu, targets_cpu), 4)

            # 记录曲线数据
            fpr, tpr, _ = roc_curve(targets_cpu, preds_cpu)
            precision, recall, _ = precision_recall_curve(targets_cpu, preds_cpu)
            self.fold_fpr.append(fpr)
            self.fold_tpr.append(tpr)
            self.fold_roc_auc.append(sklearn_auc(fpr, tpr))
            self.fold_recall.append(recall)
            self.fold_precision.append(precision)

            self._log_results(i)

        t_end = time.time()
        print(f"\n五折交叉时间：{t_end - t_start:.2f}")
        self._plot_and_save_curves()

    def move_to_cuda(self, feats, mps, poss, nei_index, sn_edge, mp_edge):
        """Helper function to move a list of tensors to CUDA."""
        feats = feats.cuda()
        mps = [mp.cuda() for mp in mps]
        poss = [p.cuda() for p in poss]
        nei_index = [n.cuda() for n in nei_index]
        sn_edge = [s.cuda() for s in sn_edge]
        mp_edge = [m.cuda() for m in mp_edge]
        return feats, mps, poss, nei_index, sn_edge, mp_edge

    def _plot_and_save_curves(self):
        # 保持原有的绘图代码不变
        colors = ['aqua', 'darkorange', 'cornflowerblue', 'darkred', 'green']
        plt.figure(figsize=(8, 8))
        mean_fpr = np.linspace(0, 1, 100)
        tprs = []
        for i in range(self.fold_num):
            plt.plot(self.fold_fpr[i], self.fold_tpr[i], color=colors[i], lw=1.5, alpha=0.7,
                     label=f'Fold {i + 1} AUC: {self.fold_roc_auc[i]:.4f}')
            tprs.append(np.interp(mean_fpr, self.fold_fpr[i], self.fold_tpr[i]))
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = np.mean(self.fold_auc1_score)
        std_auc = np.std(self.fold_auc1_score)
        plt.plot(mean_fpr, mean_tpr, color='b', lw=2, label=r'Mean AUC: %0.4f $\pm$ %0.4f' % (mean_auc, std_auc))
        plt.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r', label='Chance', alpha=.8)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('1-Specificity (False Positive Rate)')
        plt.ylabel('Sensitivity (True Positive Rate)')
        plt.title(f'Receiver Operating Characteristic - {self.args.dataset}')
        plt.legend(loc="lower right")
        plt.savefig(f'results/figures/{self.args.dataset}_roc_curve_{mean_auc:.4f}.svg', format='svg')
        # plt.show() # 如果在服务器上跑建议注释掉

        plt.figure(figsize=(8, 8))
        mean_recall = np.linspace(0, 1, 100)
        precisions = []
        for i in range(self.fold_num):
            plt.plot(self.fold_recall[i], self.fold_precision[i], color=colors[i], lw=1.5, alpha=0.7,
                     label=f'Fold {i + 1} AUPR: {self.fold_aupr1_score[i]:.4f}')
            precisions.append(np.interp(mean_recall, self.fold_recall[i][::-1], self.fold_precision[i][::-1]))
        mean_precision = np.mean(precisions, axis=0)
        mean_aupr = np.mean(self.fold_aupr1_score)
        std_aupr = np.std(self.fold_aupr1_score)
        plt.plot(mean_recall, mean_precision, color='b', lw=1.5,
                 label=r'Mean AUPR: %0.4f $\pm$ %0.4f' % (mean_aupr, std_aupr))
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {self.args.dataset}')
        plt.legend(loc="lower left")
        plt.savefig(f'results/figures/{self.args.dataset}_PR_curve_{mean_aupr:.4f}.svg', format='svg')
        plt.show()