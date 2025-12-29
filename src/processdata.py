import os
import scipy.sparse as sp
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils import shuffle

from src.utils.data_reformat import processdata_encoder
from src.utils.load_data import preprocess_adj

def _load_raw_data(parent_dir):
    """从txt文件加载原始数据。"""
    path_drugfeat = os.path.join(parent_dir, "drugfeatures.txt")
    path_microbefeat = os.path.join(parent_dir, "microbefeatures.txt")
    path_adj = os.path.join(parent_dir, "adj.txt")

    drug_features = np.loadtxt(path_drugfeat)
    microbe_features = np.loadtxt(path_microbefeat)
    associations = np.loadtxt(path_adj, dtype=np.int32)
    associations[:, :2] -= 1

    return drug_features, microbe_features, associations


def _create_association_matrix(associations, num_drugs, num_microbes):
    """创建药物-微生物关联矩阵。"""
    adj_matrix = sp.csr_matrix(
        (associations[:, 2], (associations[:, 0], associations[:, 1])),
        shape=(num_drugs, num_microbes)
    ).toarray()
    return adj_matrix


def _get_cv_folds(associations, dataset, seed):
    """为正样本分配5折交叉验证的折叠索引。"""
    num_associations = associations.shape[0]
    if dataset in ['DrugVirus', 'MDAD', 'aBiofilm']:
        labels = associations[:, 2]
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        fold_iterator = kf.split(np.zeros(num_associations), labels)
    else:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        fold_iterator = kf.split(np.zeros(num_associations))

    folds = np.zeros(num_associations, dtype=np.int32)
    for fold_index, (_, test_indices) in enumerate(fold_iterator):
        folds[test_indices] = fold_index

    return folds


def _generate_samples(associations, folds, num_drugs, num_microbes, rate):
    existing_pos_pairs = set(map(tuple, associations[:, :2]))
    all_samples, all_folds = [], []

    for i in range(len(associations)):
        positive_sample = associations[i]
        current_fold = folds[i]
        all_samples.append(positive_sample)
        all_folds.append(current_fold)

        neg_count = 0
        while neg_count < rate:
            drug_id = random.randint(0, num_drugs - 1)
            microbe_id = random.randint(0, num_microbes - 1)

            if (drug_id, microbe_id) not in existing_pos_pairs:
                negative_sample = [drug_id, microbe_id, 0]
                all_samples.append(negative_sample)
                all_folds.append(current_fold)
                existing_pos_pairs.add((drug_id, microbe_id))
                neg_count += 1

    return np.array(all_samples), np.array(all_folds)


def _augment_data(samples, folds, num_drugs, num_microbes, rate, dataset):
    if dataset not in ['DrugVirus', 'MDAD', 'aBiofilm']:
        return samples, folds

    count = 120 if dataset == 'DrugVirus' else 80
    pos_samples_by_fold = {i: samples[(folds == i) & (samples[:, 2] == 1)] for i in range(5)}

    new_pos_samples, new_pos_folds = [], []
    added_pos_counts = {i: 0 for i in range(5)}

    for target_fold in range(5):
        aux_samples_list = []
        test_edges_in_fold = set(map(tuple, samples[folds == target_fold][:, :2]))

        for other_fold in range(5):
            if target_fold == other_fold: continue

            source_pos_samples = pos_samples_by_fold[other_fold]
            if len(source_pos_samples) > 0:
                sample_size = min(len(source_pos_samples) // 3, count)
                if sample_size > 0:
                    sample_indices = np.random.choice(len(source_pos_samples), size=sample_size, replace=False)
                    selected_samples = source_pos_samples[sample_indices]
                    filtered_samples = [s for s in selected_samples if tuple(s[:2]) not in test_edges_in_fold]
                    if filtered_samples:
                        aux_samples_list.extend(filtered_samples)

        if aux_samples_list:
            added_pos_counts[target_fold] = len(aux_samples_list)
            new_pos_samples.extend(aux_samples_list)
            new_pos_folds.extend([target_fold] * len(aux_samples_list))

    if not new_pos_samples:
        return samples, folds

    new_neg_samples, new_neg_folds = [], []
    existing_pairs = set(map(tuple, samples[:, :2])) | set(map(tuple, np.array(new_pos_samples)[:, :2]))

    for fold_idx in range(5):
        num_neg_to_add = int(added_pos_counts[fold_idx] * rate)
        if num_neg_to_add == 0: continue

        neg_added_count = 0
        while neg_added_count < num_neg_to_add:
            drug_id = random.randint(0, num_drugs - 1)
            microbe_id = random.randint(0, num_microbes - 1)
            if (drug_id, microbe_id) not in existing_pairs:
                new_neg_samples.append([drug_id, microbe_id, 0])
                new_neg_folds.append(fold_idx)
                existing_pairs.add((drug_id, microbe_id))
                neg_added_count += 1

    final_samples = np.vstack([samples, np.array(new_pos_samples), np.array(new_neg_samples)])
    final_folds = np.concatenate([folds, np.array(new_pos_folds), np.array(new_neg_folds)])

    return final_samples, final_folds


def cross_5_folds(dataset: str, seed: int, isradom: int, rate: int):

    parent_dir = os.path.join("data", dataset)
    os.makedirs(parent_dir, exist_ok=True)
    npz_path = os.path.join(parent_dir, f"data_d{dataset}_s{seed}_r{rate}.npz")

    if isradom > 10 and os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=True)
        return data['drugfeat'], data['microbefeat'], data['adj'], data['folds'], data['nodefeat']

    drug_feat, microbe_feat, associations = _load_raw_data(parent_dir)
    num_drugs, num_microbes = len(drug_feat), len(microbe_feat)

    adj_matrix = _create_association_matrix(associations, num_drugs, num_microbes)
    positive_associations = associations[associations[:, 2] == 1]
    folds_for_positives = _get_cv_folds(positive_associations, dataset, seed)

    temp_adj, temp_folds = _generate_samples(
        positive_associations, folds_for_positives, num_drugs, num_microbes, rate
    )

    final_adj, final_folds = _augment_data(
        temp_adj, temp_folds, num_drugs, num_microbes, rate, dataset
    )

    node_features = np.vstack((
        np.hstack((drug_feat, adj_matrix)),
        np.hstack((adj_matrix.transpose(), microbe_feat))
    ))

    np.savez(
        npz_path,
        drugfeat=drug_feat,
        microbefeat=microbe_feat,
        adj=final_adj,
        folds=final_folds,
        nodefeat=node_features
    )

    return drug_feat, microbe_feat, final_adj, final_folds, node_features


import numpy as np
import torch
import random


def focal_loss_sampling(pred, y, gamma=2.0, alpha=0.25):
    pt = pred * y + (1 - pred) * (1 - y)
    # 防止1 - pt 为负数
    focal_weight = alpha * torch.pow(torch.clamp(1 - pt, min=0), gamma)
    return focal_weight


def adaptive_margin_sampling(pred, margin_min=0.2, margin_max=0.8):
    margins = torch.abs(pred - 0.5)
    margins_clipped = torch.clamp(margins, min=margin_min, max=margin_max)
    return margins_clipped


def ensemble_sampling_strategy(pred, y):
    focal_weights = focal_loss_sampling(pred, y, gamma=2.0, alpha=0.25)

    margin_weights = adaptive_margin_sampling(pred, margin_min=0.2, margin_max=0.8)

    combined_weights = focal_weights * margin_weights

    combined_weights = torch.nan_to_num(combined_weights, nan=1e-6, posinf=1e-6, neginf=1e-6)

    combined_weights = torch.clamp(combined_weights, min=1e-6)

    # 归一化权重
    sum_weights = combined_weights.sum()
    if sum_weights > 0:
        combined_weights /= sum_weights
    else:
        # 如果所有权重为0，使用均匀分布
        combined_weights = torch.ones_like(combined_weights) / len(combined_weights)

    return combined_weights


def add_mda_info(microbe_num, drug_num, ori_mda_inter_mat, positive_sample_num,
                 train_positive_inter_pos, val_positive_inter_pos, refer_val_interact_pos,
                 pred, i_iter, args, rate, model):
    """
    通过集成Focal Loss和自适应边界采样策略生成负样本，并更新mda交互矩阵。

    参数：
    - microbe_num (int): 微生物数量。
    - drug_num (int): 药物数量。
    - ori_mda_inter_mat (torch.Tensor): 原始mda交互矩阵，形状为 (drug_num, microbe_num)。
    - positive_sample_num (int): 正样本数量。
    - train_positive_inter_pos (np.ndarray): 训练集正样本位置，形状为 (n_train_positive, 2)。
    - val_positive_inter_pos (np.ndarray): 验证集正样本位置，形状为 (n_val_positive, 2)。
    - refer_val_interact_pos (np.ndarray): 参考验证集交互位置，形状为 (n_refer_val, 2)。
    - pred (torch.Tensor): 预测值，形状为 (drug_num * microbe_num,)。
    - i_iter (int): 当前迭代次数。
    - args: 包含参数（如seed和epochs）的对象。
    - rate (float): 采样比例。
    - model (torch.nn.Module): 模型实例。

    返回：
    - mda_inter_mat (np.ndarray): 更新后的mda交互矩阵，形状为 (drug_num, microbe_num)。
    - train_interact_pos (np.ndarray): 训练集交互位置，形状为 (n_train, 2)。
    - val_interact_pos (np.ndarray): 验证集交互位置，形状为 (n_val, 2)。
    """
    # 设置随机种子
    np.random.seed(args.seed)

    # 设置模型为args.model，便于在采样函数中使用
    args.model = model

    # 计算目标负样本数量
    n_target = int(positive_sample_num * rate)

    # 创建可能的负样本索引
    ori_mda_inter_mat = ori_mda_inter_mat.cpu().numpy().flatten()
    index_mask = ori_mda_inter_mat == -1
    potential_neg_indices = np.where(index_mask)[0]

    # 准备数据
    pred = pred.detach().cpu()
    pred_masked = pred[index_mask]
    y = torch.zeros_like(pred_masked)

    # 将正样本转换为Tensor，并确保在GPU上
    train_positive_inter_pos = torch.tensor(train_positive_inter_pos, dtype=torch.long).to(pred.device)

    # 使用集成采样策略计算权重
    sample_weights = ensemble_sampling_strategy(pred_masked, y).cpu().numpy()

    # 检查权重是否包含NaN或负值
    if np.isnan(sample_weights).any():
        print("Warning: sample_weights contain NaN. Replacing NaN with small positive value.")
        sample_weights = np.nan_to_num(sample_weights, nan=1e-6)

    if (sample_weights < 0).any():
        print("Warning: sample_weights contain negative values. Setting them to small positive value.")
        sample_weights = np.maximum(sample_weights, 1e-6)

    # 归一化权重再次确保
    sum_weights = sample_weights.sum()
    if sum_weights > 0:
        sample_weights /= sum_weights
    else:
        # 如果所有权重为0，使用均匀分布
        sample_weights = np.ones_like(sample_weights) / len(sample_weights)
        print("Warning: All sample_weights are zero. Using uniform distribution instead.")

    # 使用加权采样选择负样本
    try:
        if rate > 1:
            chosen_indices = np.random.choice(potential_neg_indices, size=n_target, replace=True, p=sample_weights) ######修改
        else:
            chosen_indices = np.random.choice(potential_neg_indices, size=n_target, replace=False,
                                              p=sample_weights)  ######修改
    except ValueError as e:
        print("Error during np.random.choice:", e)
        print("sample_weights:", sample_weights)
        print("Sum of sample_weights:", sample_weights.sum())
        raise

    # 转换为药物和微生物ID
    drug_id = chosen_indices // microbe_num
    microbe_id = chosen_indices % microbe_num
    negative_interact_pos = np.column_stack((drug_id, microbe_id))

    # 分配训练集和验证集
    train_size = int(len(train_positive_inter_pos) * rate)
    train_negative_inter_pos = negative_interact_pos[:train_size]
    val_negative_inter_pos = negative_interact_pos[train_size:]

    # 合并正样本和负样本
    train_interact_pos = np.concatenate((train_positive_inter_pos.cpu().numpy(), train_negative_inter_pos))
    val_interact_pos = np.concatenate((val_positive_inter_pos, val_negative_inter_pos))

    # 创建标签
    train_label = np.concatenate((np.ones(len(train_positive_inter_pos)), np.zeros(len(train_negative_inter_pos))))
    val_label = np.concatenate((np.ones(len(val_positive_inter_pos)), np.zeros(len(val_negative_inter_pos))))

    # 打乱数据
    train_interact_pos, train_label = shuffle(train_interact_pos, train_label, random_state=args.seed)
    val_interact_pos, val_label = shuffle(val_interact_pos, val_label, random_state=args.seed)

    # 创建mda矩阵
    mda_inter_mat = -np.ones((drug_num, microbe_num))
    all_interact_pos = np.vstack((train_interact_pos, val_interact_pos))
    all_labels = np.hstack((train_label, val_label))

    for inter, label in zip(all_interact_pos, all_labels):
        mda_inter_mat[inter[0], inter[1]] = label

    return mda_inter_mat, train_interact_pos, val_interact_pos

def first_spilt_label(inter, groups, seed, dataset,pos_num,isradom):
    """
    inter: 1:1 pos and neg pairs
    groups: the 5-CV folds of 1:1 pos neg pairs
    """

    np.random.seed(seed)

    """
    inter_folds: According to the groups division, divide inter into five group
    label_folds = the label of pairs in inter_folds; 1 for pod, 0 for neg
    pos_inter_folds = the pos pairs in each group
    neg_inter_folds = the neg pairs in each group
    """

    inter_folds = [[],[],[],[],[]]
    label_folds = [[],[],[],[],[]]
    pos_inter_folds = [[],[],[],[],[]]
    pos_label_folds = [[],[],[],[],[]]
    neg_inter_folds = [[],[],[],[],[]]
    neg_label_folds = [[],[],[],[],[]]
    for i, inter_k in enumerate(inter):
        inter_type = inter_k[-1]  # 1 positive, 0 negative
        microbe_node_id = inter_k[1]
        drug_node_id = inter_k[0]
        fold_id = int(groups[i])
        inter_folds[fold_id].append([drug_node_id, microbe_node_id])
        label_folds[fold_id].append(inter_type)
        if inter_type == 1:
            #  positive sample
            pos_inter_folds[fold_id].append([drug_node_id, microbe_node_id])
            pos_label_folds[fold_id].append(inter_type)
        elif inter_type == 0:
            # negative sample
            neg_inter_folds[fold_id].append([drug_node_id, microbe_node_id])
            neg_label_folds[fold_id].append(inter_type)
        else:
            print("inter type has problem")

    train_positive_inter_pos = [[],[],[],[],[]]
    val_positive_inter_pos = [[],[],[],[],[]]
    train_negative_inter_pos = [[],[],[],[],[]]
    val_negative_inter_pos = [[],[],[],[],[]]

    train_interact_pos = [[],[],[],[],[]]
    val_interact_pos = [[],[],[],[],[]]
    train_label = [[],[],[],[],[]]
    val_label = [[],[],[],[],[]]

    for i in range(5):
        val_fold_id = i
        for j in range(5):
            if j != val_fold_id:
                train_positive_inter_pos[i] += pos_inter_folds[j]
                train_negative_inter_pos[i] += neg_inter_folds[j]

                train_interact_pos[i] += inter_folds[j]
                train_label[i] += label_folds[j]
            else:
                val_positive_inter_pos[i] += pos_inter_folds[j]
                val_negative_inter_pos[i] += neg_inter_folds[j]

                val_interact_pos[i] += inter_folds[j]
                val_label[i] += label_folds[j]
        """
            shuffle the data
        """
        train_interact_pos[i] = np.array(train_interact_pos[i])
        train_label[i] = np.array(train_label[i])
        shuffle_train = np.arange(0,len(train_interact_pos[i]))
        random.shuffle(shuffle_train)
        train_interact_pos[i] = train_interact_pos[i][shuffle_train]
        train_label[i] = train_label[i][shuffle_train]

        val_interact_pos[i] = np.array(val_interact_pos[i])
        val_label[i] = np.array(val_label[i])
        shuffle_test = np.arange(0,len(val_interact_pos[i]))
        random.shuffle(shuffle_test)
        val_interact_pos[i] = val_interact_pos[i][shuffle_test]
        val_label[i] = val_label[i][shuffle_test]




    """
    get the data needed for encoder
    only need to run once for each dataset
    """

    processdata_encoder(dataset, train_positive_inter_pos, pos_num,isradom)

    """
    train_positive_inter_pos: pos pairs in each train set for 5-fold cv
    val_positive_inter_pos: pos pairs in each test set for 5-fold cv
    train_interact_pos: pos and neg pairs in each train set for 5-fold cv
    train_label: the labels for pairs in train_interact_pos
    val_interact_pos: pos and neg pairs in each test set for 5-fold cv
    val_label: the labels for pairs in val_interact_pos
    train_negative_inter_pos: neg pairs in each train set for 5-fold cv
    """

    return train_positive_inter_pos, val_positive_inter_pos, train_interact_pos, train_label, val_interact_pos, val_label, train_negative_inter_pos




def constr_adj(node_num, interact_index, neg_inter_index, drug_num):
    """
    DAD
    """
    interact_index = np.array(interact_index)
    adj = sp.csr_matrix((np.ones((len(interact_index))), (interact_index[:, 0], interact_index[:, 1]+drug_num)), shape=(node_num, node_num)).toarray()
    adj = adj + adj.transpose()
    adj = preprocess_adj(adj)
    return adj


