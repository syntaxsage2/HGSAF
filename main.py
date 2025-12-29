# LAGTRD/main.py

import os
import argparse
import numpy as np
import torch
import re

from src.trainer import ExperimentTrainer
from src.processdata import cross_5_folds


def create_output_dirs(args):

    try:
        os.makedirs(f'results/figures', exist_ok=True)
        os.makedirs(f'results/logs', exist_ok=True)
    except OSError as e:
        print(f"Error creating directories: {e}")


def main(args):
    # 1. 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)

    # 2. 创建输出目录 (如果不存在)
    create_output_dirs(args)

    # 3. 解析模型隐藏层参数
    p1 = re.compile(r'[[](.*?)[]]', re.S)
    args.dnn_nhid = [] if args.dnn_nhid == '[]' else [int(i) for i in
                                                      re.findall(p1, args.dnn_nhid)[0].replace(' ', '').split(',')]
    args.pnn_nhid = [] if args.pnn_nhid == '[]' else [int(i) for i in
                                                      re.findall(p1, args.pnn_nhid)[0].replace(' ', '').split(',')]
    args.MDA_nhid = [int(i) for i in re.findall(p1, args.MDA_nhid)[0].replace(' ', '').split(',')]

    # 4. 加载数据
    data_folds = cross_5_folds(args.dataset, args.seed, args.isradom, args.rate)

    # 5. 初始化并运行实验训练器
    trainer = ExperimentTrainer(args, data_folds)
    trainer.run_cross_validation()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MDA-GRAPH')
    parser.add_argument('--seed', type=int, default=2, help='Random seed.')
    parser.add_argument('--epochs', type=int, default=1000, help='Number of epochs to train.')  # 1000
    parser.add_argument('--lr', type=float, default=0.0006, help='Initial learning rate.')  # 0.0005
    parser.add_argument("--k_bins", type=int, default=12, help='bin number of negtive sample')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay (L2 loss on parameters).')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate (1 - keep probability).')
    parser.add_argument('--crossvalidation', type=int, default=1, help='whether use crossvalidation or not')

    # Model hyper setting
    parser.add_argument('--microbe_input', type=int, default=128, help='microbe vector size')  # 220  95
    parser.add_argument('--nn_nlayers', type=int, default=1, help='microbe_nn layers num')
    parser.add_argument('--pnn_nhid', type=str, default='[]',
                        help='pnn hidden layer dim, like [200,100] for tow hidden layers')
    parser.add_argument('--drug_ninput', type=int, default=128, help='Drug fingerprint dimension')  # 881  175
    parser.add_argument('--dnn_nlayers', type=int, default=1, help='dnn_nlayers num')
    parser.add_argument('--dnn_nhid', type=str, default='[]',
                        help='dnn hidden layer dim, like [200,100] for tow hidden layers')
    parser.add_argument('--MDA_nlayers', type=int, default=2, help='Protein_nn layers num')
    parser.add_argument('--MDA_nhid', type=str, default='[128,128,128]',
                        help='MDA hidden layer dim, like [200,100] for tow hidden layers')

    # Data
    parser.add_argument('--dataset', type=str, default='DrugVirus', help='dataset name')  # DrugVirus  MDAD aBiofilm
    parser.add_argument('--drug_num', type=int, default=175, help='drug node num')  # 175 1373 1720
    parser.add_argument('--microbe_num', type=int, default=95, help='microbe node num')  # 95 173 140
    parser.add_argument('--rate', type=int, default=1, help='neg sample rate')  # 1..5..10
    parser.add_argument('--pos_num', type=int, default=10,
                        help='pos_num, the pos sample number for each node in contrast')  # 2,4...10

    # Encoder
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--tau', type=float, default=0.8)
    parser.add_argument('--feat_drop', type=float, default=0.3)
    parser.add_argument('--attn_drop', type=float, default=0.5)
    parser.add_argument('--lam', type=float, default=0.5)
    parser.add_argument('--mp_ngcn', type=int, default=1)
    parser.add_argument('--sn_ngcn', type=int, default=1)
    parser.add_argument("--encoder_loss_rate", type=float, default=0.3)
    parser.add_argument('--embs_rate', type=float, default=0.99)
    parser.add_argument("--isradom", type=int, default=100)  # 大于10 关闭随机  小于等于10 开启随机
    # ===============================================================

    args = parser.parse_args()
    args.nei_num = 2  # the number of neighbors' types
    args.cuda = torch.cuda.is_available()

    main(args)
