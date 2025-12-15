"""
=================================================
GAT-HierFL 配置文件（支援多種分群方法）
=================================================
【新增功能】：
    --clustering: 選擇分群方法
        - 'gat': 使用 GAT + K-means 分群（你的方法）
        - 'random': 隨機分群（基線）
        - 'kmeans': 直接 K-means（不經過 GAT）

【使用範例】：
    # GAT 分群
    python main_hfl.py --clustering gat --exp_name gat_exp
    
    # 隨機分群（基線）
    python main_hfl.py --clustering random --exp_name random_baseline
    
    # 直接 K-means
    python main_hfl.py --clustering kmeans --exp_name kmeans_exp
=================================================
"""

import torch
import numpy as np
import argparse
import os
import json


def parse_args():
    """解析命令列參數"""
    parser = argparse.ArgumentParser(
        description='GAT-HierFL: GAT-based Hierarchical Federated Learning',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # ==========================================
    # 基礎設定
    # ==========================================
    parser.add_argument('--seed', type=int, default=42,
                        help='隨機種子')
    parser.add_argument('--device', type=str, default='auto',
                        help='運算設備: auto, cpu, cuda:0, cuda:1')
    
    # ==========================================
    # 數據集設定
    # ==========================================
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100', 'mnist'],
                        help='數據集名稱')
    parser.add_argument('--dirichlet_alpha', type=float, default=0.3,
                        help='Dirichlet分佈參數（越小越Non-IID）')
    
    # ==========================================
    # 聯邦學習架構設定
    # ==========================================
    parser.add_argument('--num_clients', type=int, default=20,
                        help='客戶端總數')
    parser.add_argument('--num_edges', type=int, default=5,
                        help='Edge server數量（= cluster數量）')
    parser.add_argument('--frac', type=float, default=1.0,
                        help='客戶端參與比例 (0.0~1.0)')
    parser.add_argument('--batch_size', type=int, default=20,
                        help='本地訓練 batch size')
    
    # ==========================================
    # ✅ 新增：分群方法設定
    # ==========================================
    parser.add_argument('--clustering', type=str, default='gat',
                        choices=['gat', 'random', 'kmeans'],
                        help='分群方法: gat=GAT+K-means, random=隨機, kmeans=直接K-means')
    
    # ==========================================
    # Phase 1: 本地預訓練設定
    # ==========================================
    parser.add_argument('--pretrain_epochs', type=int, default=20,
                        help='本地預訓練 epochs（Phase 1）')
    
    # ==========================================
    # Phase 3: HFL 訓練設定
    # ==========================================
    parser.add_argument('--total_rounds', type=int, default=100,
                        help='HFL總輪數（Phase 3）')
    parser.add_argument('--local_epochs', type=int, default=5,
                        help='每輪本地訓練 epochs (τ₁)')
    parser.add_argument('--edge_agg', type=int, default=1,
                        help='Edge聚合次數 (τ₂)')
    
    # ==========================================
    # CNN訓練超參數
    # ==========================================
    parser.add_argument('--lr', type=float, default=0.01,
                        help='CNN學習率')
    parser.add_argument('--lr_decay', type=float, default=0.995,
                        help='學習率衰減率')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD動量')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='權重衰減（L2正則化）')
    
    # ==========================================
    # GAT模型設定
    # ==========================================
    parser.add_argument('--gat_hidden', type=int, default=64,
                        help='GAT隱藏層維度')
    parser.add_argument('--gat_output', type=int, default=32,
                        help='GAT輸出維度')
    parser.add_argument('--gat_heads', type=int, default=4,
                        help='GAT注意力頭數')
    parser.add_argument('--gat_layers', type=int, default=2,
                        help='GAT層數')
    parser.add_argument('--gat_dropout', type=float, default=0.3,
                        help='GAT Dropout比例')
    parser.add_argument('--gat_epochs', type=int, default=50,
                        help='GAT訓練epochs')
    parser.add_argument('--gat_lr', type=float, default=0.001,
                        help='GAT學習率')
    
    # ==========================================
    # 對比學習設定
    # ==========================================
    parser.add_argument('--temperature', type=float, default=0.1,
                        help='對比學習溫度參數')
    parser.add_argument('--alpha', type=float, default=0.6,
                        help='結構對比損失權重')
    parser.add_argument('--beta', type=float, default=0.3,
                        help='語義對比損失權重')
    parser.add_argument('--delta', type=float, default=0.1,
                        help='弱監督損失權重')
    
    # ==========================================
    # 圖構建設定
    # ==========================================
    parser.add_argument('--k_neighbors', type=int, default=8,
                        help='K-NN的K值')
    
    # ==========================================
    # 實驗控制
    # ==========================================
    parser.add_argument('--exp_name', type=str, default='default',
                        help='實驗名稱（用於保存結果）')
    parser.add_argument('--save_dir', type=str, default='results',
                        help='結果保存目錄')
    parser.add_argument('--verbose', type=int, default=1,
                        help='是否打印詳細訊息: 0=否, 1=是')
    
    args = parser.parse_args()
    return args


class Config:
    """配置類：支援預設值和命令列參數"""
    
    def __init__(self, args=None):
        # ==========================================
        # 基礎設定
        # ==========================================
        self.SEED = args.seed if args else 42
        
        if args and args.device != 'auto':
            self.DEVICE = torch.device(args.device)
        else:
            self.DEVICE = torch.device(
                'cuda:0' if torch.cuda.is_available() else 'cpu'
            )
        
        # ==========================================
        # 數據集設定
        # ==========================================
        self.DATASET = args.dataset if args else 'cifar10'
        self.DATASET_ROOT = 'data'
        self.NUM_CLASSES = 10
        self.DIRICHLET_ALPHA = args.dirichlet_alpha if args else 0.1
        
        # ==========================================
        # 聯邦學習架構設定
        # ==========================================
        self.NUM_CLIENTS = args.num_clients if args else 20
        self.NUM_EDGES = args.num_edges if args else 5
        self.NUM_CLUSTERS = self.NUM_EDGES
        self.FRAC = args.frac if args else 1.0
        self.BATCH_SIZE = args.batch_size if args else 20
        
        # ==========================================
        # ✅ 新增：分群方法
        # ==========================================
        self.CLUSTERING_METHOD = args.clustering if args else 'gat'
        
        # ==========================================
        # Phase 1: 本地預訓練設定
        # ==========================================
        self.LOCAL_PRETRAIN_EPOCHS = args.pretrain_epochs if args else 20
        
        # ==========================================
        # Phase 3: HFL 訓練設定
        # ==========================================
        self.HFL_TOTAL_ROUNDS = args.total_rounds if args else 100
        self.LOCAL_EPOCHS = args.local_epochs if args else 5
        self.NUM_EDGE_AGGREGATION = args.edge_agg if args else 10
        
        # ==========================================
        # CNN模型設定
        # ==========================================
        self.CNN_MODEL = 'cnn_complex'
        self.INPUT_CHANNELS = 3
        self.OUTPUT_CHANNELS = self.NUM_CLASSES
        self.CNN_LR = args.lr if args else 0.01
        self.CNN_LR_DECAY = args.lr_decay if args else 0.995
        self.CNN_LR_DECAY_EPOCH = 1
        self.CNN_MOMENTUM = args.momentum if args else 0.9
        self.CNN_WEIGHT_DECAY = args.weight_decay if args else 1e-4
        
        # ==========================================
        # Embedding設定
        # ==========================================
        self.MODEL_STATS_DIM = 16
        self.PROXY_TASK_DIM = 23
        self.TOTAL_EMBEDDING_DIM = 39
        self.LAYERS_TO_EXTRACT = ['conv1', 'conv2', 'conv3', 'fc1', 'fc2']
        self.TOP_K_CLASSES = 5
        
        # ==========================================
        # 圖構建設定
        # ==========================================
        self.K_NEIGHBORS = args.k_neighbors if args else 8
        self.LATENCY_RANGE = (10, 200)
        self.BANDWIDTH_RANGE = (1, 100)
        self.DISTANCE_RANGE = (0.1, 50)
        self.EDGE_FEATURE_DIM = 3
        
        # ==========================================
        # GAT模型設定
        # ==========================================
        self.GAT_INPUT_DIM = self.TOTAL_EMBEDDING_DIM
        self.GAT_HIDDEN_DIM = args.gat_hidden if args else 64
        self.GAT_OUTPUT_DIM = args.gat_output if args else 32
        self.GAT_NUM_HEADS = args.gat_heads if args else 4
        self.GAT_NUM_LAYERS = args.gat_layers if args else 2
        self.GAT_DROPOUT = args.gat_dropout if args else 0.3
        self.GAT_EPOCHS = args.gat_epochs if args else 50
        self.GAT_LR = args.gat_lr if args else 0.001
        self.GAT_WEIGHT_DECAY = 5e-4
        
        # ==========================================
        # Loss函數權重
        # ==========================================
        self.ALPHA_STRUCTURAL = args.alpha if args else 0.6
        self.BETA_SEMANTIC = args.beta if args else 0.3
        self.DELTA_WEAK = args.delta if args else 0.1
        self.TEMPERATURE = args.temperature if args else 0.1
        
        # ==========================================
        # 聚類設定
        # ==========================================
        self.KMEANS_N_INIT = 20
        self.KMEANS_MAX_ITER = 300
        
        # ==========================================
        # 實驗控制
        # ==========================================
        self.EXP_NAME = args.exp_name if args else 'default'
        self.SAVE_DIR = args.save_dir if args else 'results'
        self.VERBOSE = bool(args.verbose) if args else True
        
        # 其他
        self.INITIAL_FL_ROUNDS = 0
        self.CLASSES_PER_CLIENT = 3
        self.ENABLE_REGROUPING = False
        self.REGROUP_INTERVAL = 10
    
    
    def __str__(self):
        """打印配置信息"""
        # 分群方法名稱
        clustering_names = {
            'gat': 'GAT + K-means（你的方法）',
            'random': '隨機分群（基線）',
            'kmeans': '直接 K-means'
        }
        
        info = "\n" + "="*60 + "\n"
        info += f"GAT-HierFL 配置摘要 [{self.EXP_NAME}]\n"
        info += "="*60 + "\n"
        info += f"【分群方法】: {clustering_names.get(self.CLUSTERING_METHOD, self.CLUSTERING_METHOD)} ⭐\n"
        info += f"【數據集】: {self.DATASET} (Dirichlet α={self.DIRICHLET_ALPHA})\n"
        info += f"【客戶端數】: {self.NUM_CLIENTS}\n"
        info += f"【Edge數】: {self.NUM_EDGES}\n"
        info += f"【本地預訓練epochs】: {self.LOCAL_PRETRAIN_EPOCHS}\n"
        info += f"【HFL總輪數】: {self.HFL_TOTAL_ROUNDS}\n"
        info += f"【τ₁（本地epochs）】: {self.LOCAL_EPOCHS}\n"
        info += f"【τ₂（Edge聚合）】: {self.NUM_EDGE_AGGREGATION}\n"
        info += f"【設備】: {self.DEVICE}\n"
        info += "="*60 + "\n"
        return info
    
    
    def set_seed(self):
        """設定隨機種子"""
        import random
        random.seed(self.SEED)
        np.random.seed(self.SEED)
        torch.manual_seed(self.SEED)
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.SEED)
            torch.cuda.manual_seed_all(self.SEED)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        if self.VERBOSE:
            print(f"✓ 隨機種子已設定為 {self.SEED}")
    
    
    def save_config(self, filepath=None):
        """保存配置到JSON檔案"""
        if filepath is None:
            os.makedirs(self.SAVE_DIR, exist_ok=True)
            filepath = os.path.join(self.SAVE_DIR, f'{self.EXP_NAME}_config.json')
        
        config_dict = {
            'exp_name': self.EXP_NAME,
            'clustering_method': self.CLUSTERING_METHOD,
            'seed': self.SEED,
            'dataset': self.DATASET,
            'dirichlet_alpha': self.DIRICHLET_ALPHA,
            'num_clients': self.NUM_CLIENTS,
            'num_edges': self.NUM_EDGES,
            'local_pretrain_epochs': self.LOCAL_PRETRAIN_EPOCHS,
            'hfl_total_rounds': self.HFL_TOTAL_ROUNDS,
            'local_epochs': self.LOCAL_EPOCHS,
            'edge_aggregation': self.NUM_EDGE_AGGREGATION,
            'frac': self.FRAC,
            'batch_size': self.BATCH_SIZE,
            'cnn_lr': self.CNN_LR,
            'cnn_momentum': self.CNN_MOMENTUM,
            'temperature': self.TEMPERATURE,
            'device': str(self.DEVICE)
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=4, ensure_ascii=False)
        
        if self.VERBOSE:
            print(f"✓ 配置已保存至 {filepath}")
        
        return filepath


if __name__ == '__main__':
    args = parse_args()
    cfg = Config(args)
    print(cfg)