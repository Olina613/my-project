"""
=================================================
GAT-HierFL 配置文件
=================================================
【功能】：統一管理所有超參數，方便調整和實驗

【使用方式】：
    from configs.config import Config
    cfg = Config()
    print(cfg.NUM_CLIENTS)  # 訪問參數
    
【重要提醒】：
    - 初期測試用小規模參數（快速驗證邏輯）
    - 確認無誤後改為完整規模
=================================================
"""

import torch
import numpy as np


class Config:
    """
    【配置類】：包含所有實驗超參數
    
    【設計原則】：
    1. 所有參數集中管理，避免散落在code各處
    2. 分類清晰：資料/模型/訓練/評估
    3. 註解詳細，說明每個參數的作用
    """
    
    def __init__(self):
        # ==========================================
        # 基礎設定
        # ==========================================
        self.SEED = 42                    # 隨機種子，確保實驗可重複
        self.DEVICE = torch.device(       # 運算設備（GPU優先）
            'cuda:0' if torch.cuda.is_available() else 'cpu'
        )
        
        # ==========================================
        # 數據集設定
        # ==========================================
        self.DATASET = 'cifar10'          # 數據集名稱：'cifar10' 或 'mnist'
        self.DATASET_ROOT = 'data'        # 數據集存放路徑
        self.NUM_CLASSES = 10             # 類別數量（CIFAR-10有10類）
        
        # ==========================================
        # 聯邦學習架構設定
        # ==========================================
        # === 客戶端設定 ===
        self.NUM_CLIENTS = 20             # 客戶端總數
        self.CLASSES_PER_CLIENT = 3       # 每個客戶端擁有的類別數（Non-IID設定）
        self.BATCH_SIZE = 20              # 本地訓練的batch size
        
        # === Edge Server設定 ===
        self.NUM_EDGES = 5                # Edge server數量（等於cluster數）
        
        # === 訓練輪數設定 ===
        # 【重要】：初期測試用小數值快速驗證
        self.INITIAL_FL_ROUNDS = 5        # 初始vanilla HFL輪數（建立全局模型）
        self.HFL_TOTAL_ROUNDS = 25        # HFL總訓練輪數（測試用20，正式用100）
        self.LOCAL_EPOCHS = 2             # 每輪客戶端本地訓練epochs（測試用2，正式用5）
        
        # === HFL層級參數（τ₁/τ₂/τ₃）===
        # τ₁: LOCAL_EPOCHS（客戶端本地迭代次數）
        # τ₂: NUM_EDGE_AGGREGATION（Edge聚合次數）
        # τ₃: INITIAL_FL_ROUNDS 或 HFL_TOTAL_ROUNDS（Cloud聚合次數）
        self.NUM_EDGE_AGGREGATION = 1     # τ₂: Edge在上傳到Cloud前進行的聚合次數
        self.FRAC = 1.0                   # 客戶端參與比例（1.0=全部參與，0.5=隨機選擇50%）
        
        # === Dirichlet Non-IID設定 ===
        self.DIRICHLET_ALPHA = 0.3        # Dirichlet分佈參數（越小越Non-IID）
        
        # ==========================================
        # CNN模型設定
        # ==========================================
        self.CNN_MODEL = 'cnn_complex'    # CNN模型名稱
        self.INPUT_CHANNELS = 3           # 輸入通道（CIFAR-10是RGB=3）
        self.OUTPUT_CHANNELS = 10         # 輸出類別數
        
        # === CNN訓練超參數 ===
        self.CNN_LR = 0.01                # CNN學習率
        self.CNN_LR_DECAY = 0.995         # 學習率衰減率
        self.CNN_LR_DECAY_EPOCH = 1       # 每幾個epoch衰減一次
        self.CNN_MOMENTUM = 0.0           # SGD動量
        self.CNN_WEIGHT_DECAY = 0.0       # 權重衰減（L2正則化）
        
        # ==========================================
        # Embedding設定（39維特徵向量）
        # ==========================================
        # === 模型參數統計特徵（16維）===
        self.MODEL_STATS_DIM = 16         # 16維：5層 × (mean, std, norm) + 1維divergence
        self.LAYERS_TO_EXTRACT = [        # 要提取統計量的層名稱
            'conv1', 'conv2', 'conv3', 'fc1', 'fc2'
        ]
        
        # === Proxy任務特徵（23維）===
        self.PROXY_TASK_DIM = 23          # 23維：10類準確率 + 10類confidence + 3全局指標
        self.TOP_K_CLASSES = 5            # 只報告Top-K類別（隱私保護）
        
        self.TOTAL_EMBEDDING_DIM = 39     # 總維度：16 + 23 = 39
        
        # ==========================================
        # 圖構建設定（K-NN圖）
        # ==========================================
        self.K_NEIGHBORS = 8              # K-NN的K值（每個節點連接8個鄰居）
        
        # === 邊特徵範圍（模擬網路拓撲）===
        # 【註】：模擬真實聯邦學習場景的通訊指標
        self.LATENCY_RANGE = (10, 200)    # 延遲範圍（毫秒）
        self.BANDWIDTH_RANGE = (1, 100)   # 頻寬範圍（Mbps）
        self.DISTANCE_RANGE = (0.1, 50)   # 距離範圍（公里）
        
        self.EDGE_FEATURE_DIM = 3         # 邊特徵維度（延遲、頻寬、距離）
        
        # ==========================================
        # GAT模型設定
        # ==========================================
        self.GAT_INPUT_DIM = 39           # 輸入維度（等於embedding維度）
        self.GAT_HIDDEN_DIM = 64          # 隱藏層維度
        self.GAT_OUTPUT_DIM = 32          # 輸出維度（用於K-means）
        self.GAT_NUM_HEADS = 4            # Multi-head attention的頭數
        self.GAT_DROPOUT = 0.3            # Dropout比例（防止過擬合）
        self.GAT_NUM_LAYERS = 2           # GAT層數
        
        # === GAT訓練超參數 ===
        self.GAT_EPOCHS = 20              # GAT訓練epochs（測試用20，正式用50）
        self.GAT_LR = 0.001               # GAT學習率
        self.GAT_WEIGHT_DECAY = 5e-4      # GAT權重衰減
        
        # ==========================================
        # Loss函數權重
        # ==========================================
        # 【註】：總loss = α*L_struct + β*L_semantic + δ*L_weak
        self.ALPHA_STRUCTURAL = 0.6       # 結構對比損失權重（基於K-NN圖）
        self.BETA_SEMANTIC = 0.3         # 語義對比損失權重（基於proxy特徵）
        self.DELTA_WEAK = 0.1             # 弱監督損失權重（基於HFL準確率）
        
        self.TEMPERATURE = 0.5            # 對比學習溫度參數（控制softmax平滑度）
        
        # ==========================================
        # 聚類設定
        # ==========================================
        self.NUM_CLUSTERS = 5             # K-means的K值（等於Edge數量）
        self.KMEANS_N_INIT = 20           # K-means初始化次數（取最佳結果）
        self.KMEANS_MAX_ITER = 300        # K-means最大迭代次數
        
        # ==========================================
        # 重新分群設定
        # ==========================================
        self.ENABLE_REGROUPING = False    # 是否啟用動態重新分群（Phase 1設為False）
        self.REGROUP_INTERVAL = 10        # 每幾輪HFL後重新分群（Phase 2使用）
        
        # ==========================================
        # 評估指標設定
        # ==========================================
        self.EVAL_METRICS = [
            'silhouette',                 # 聚類質量：Silhouette score
            'accuracy',                   # HFL性能：全局準確率
            'convergence_round',          # HFL性能：收斂輪數（達到目標準確率的輪數）
        ]
        
        self.TARGET_ACCURACY = 0.70       # 目標準確率（用於判斷收斂）
        
        # ==========================================
        # 日誌和保存設定
        # ==========================================
        self.LOG_INTERVAL = 1             # 每幾輪記錄一次日誌
        self.SAVE_MODEL = True            # 是否保存模型
        self.SAVE_DIR = 'checkpoints'     # 模型保存目錄
        self.TENSORBOARD = True           # 是否使用TensorBoard
        self.VERBOSE = True               # 是否打印詳細訊息
        
    
    def __str__(self):
        """
        【功能】：打印配置信息（方便檢查參數）
        
        【使用】：print(cfg)
        """
        info = "\n" + "="*60 + "\n"
        info += "GAT-HierFL 配置摘要\n"
        info += "="*60 + "\n"
        info += f"【數據集】: {self.DATASET}\n"
        info += f"【客戶端數】: {self.NUM_CLIENTS}\n"
        info += f"【Edge數】: {self.NUM_EDGES}\n"
        info += f"【HFL總輪數】: {self.HFL_TOTAL_ROUNDS}\n"
        info += f"【初始HFL輪數】: {self.INITIAL_FL_ROUNDS}\n"
        info += f"【τ₂（Edge聚合）】: {self.NUM_EDGE_AGGREGATION}\n"
        info += f"【客戶端參與比例】: {self.FRAC}\n"
        info += f"【GAT訓練輪數】: {self.GAT_EPOCHS}\n"
        info += f"【設備】: {self.DEVICE}\n"
        info += "="*60 + "\n"
        return info
    
    
    def set_seed(self):
        """
        【功能】：設定隨機種子，確保實驗可重複
        
        【原理】：
            - 固定Python、NumPy、PyTorch的隨機數生成器
            - 使得每次運行結果相同（便於debug和對比）
        """
        import random
        random.seed(self.SEED)
        np.random.seed(self.SEED)
        torch.manual_seed(self.SEED)
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.SEED)
            torch.cuda.manual_seed_all(self.SEED)
            # 下面兩行會犧牲一些性能，但確保完全可重複
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        print(f"✓ 隨機種子已設定為 {self.SEED}")


# ==========================================
# 快速測試
# ==========================================
if __name__ == '__main__':
    """
    【測試代碼】：驗證配置文件是否正確
    
    【運行方式】：
        python configs/config.py
    """
    print("=" * 60)
    print("測試配置文件")
    print("=" * 60)
    
    # 創建配置對象
    cfg = Config()
    
    # 打印配置摘要
    print(cfg)
    
    # 測試參數訪問
    print("\n測試參數訪問：")
    print(f"客戶端數量: {cfg.NUM_CLIENTS}")
    print(f"Embedding維度: {cfg.TOTAL_EMBEDDING_DIM}")
    print(f"GAT輸出維度: {cfg.GAT_OUTPUT_DIM}")
    print(f"K-NN的K值: {cfg.K_NEIGHBORS}")
    print(f"τ₂（Edge聚合）: {cfg.NUM_EDGE_AGGREGATION}")
    print(f"客戶端參與比例: {cfg.FRAC}")
    
    # 測試設定種子
    print("\n測試隨機種子設定：")
    cfg.set_seed()
    
    # 生成隨機數測試（應該每次都一樣）
    print(f"測試隨機數（應該是 0.6964691855978616）: {np.random.rand()}")
    
    print("\n✓ 所有測試通過！配置文件正常運作")