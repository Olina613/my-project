"""
=================================================================
圖構建器（Graph Builder）
=================================================================
【功能】：基於邊特徵構建通訊圖
=================================================================
"""

# ============================================================
# 【必須】在 class 定義之前先 import
# ============================================================
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from typing import Tuple

class GraphBuilder_edge_features:
    """
    【新版圖構建器】：基於邊特徵構建通訊圖
    
    【設計思想】：
        - 不使用embedding，直接基於網路拓撲
        - 邊的權重由通訊質量決定（低延遲、高頻寬、近距離 = 好）
        - 使用閾值或Top-K策略選擇連接
    """
    
    def __init__(self, config, seed=None):
        self.config = config
        self.k_neighbors = config.K_NEIGHBORS
        
        # 邊特徵範圍
        self.latency_range = config.LATENCY_RANGE
        self.bandwidth_range = config.BANDWIDTH_RANGE
        self.distance_range = config.DISTANCE_RANGE
        
        if seed is not None:
            np.random.seed(seed)
        
        print(f"✓ 新版圖構建器初始化（基於邊特徵）")
    
    
    def build_graph(self, num_nodes: int, return_torch: bool = False):
        """
        【主函數】：基於邊特徵構建圖（不需要embeddings）
        
        【輸入】：
            num_nodes: 客戶端數量
            return_torch: 是否返回PyTorch tensor
        
        【輸出】：
            adjacency_matrix: (N, N)
            edge_features: (N, N, 3)
        
        【流程】：
            1. 生成邊特徵矩陣（所有節點對）
            2. 計算通訊質量分數
            3. 基於質量分數構建K-NN圖
            4. 標準化邊特徵
        """
        print(f"\n開始構建圖（基於邊特徵）...")
        print(f"  - 節點數: {num_nodes}")
        
        # ========================================
        # Step 1: 生成所有節點對的邊特徵
        # ========================================
        edge_features = self._generate_all_edge_features(num_nodes)
        print(f"  ✓ 邊特徵生成完成")
        
        # ========================================
        # Step 2: 基於邊特徵計算通訊質量，構建K-NN圖
        # ========================================
        adjacency_matrix = self._build_topology_based_graph(edge_features)
        print(f"  ✓ 拓撲圖構建完成，邊數: {adjacency_matrix.sum() // 2}")
        
        # ========================================
        # Step 3: 標準化邊特徵
        # ========================================
        edge_features = self._normalize_edge_features(edge_features, adjacency_matrix)
        print(f"  ✓ 邊特徵標準化完成")
        
        if return_torch:
            adjacency_matrix = torch.FloatTensor(adjacency_matrix)
            edge_features = torch.FloatTensor(edge_features)
        
        print(f"✓ 圖構建完成！")
        
        return adjacency_matrix, edge_features
    
    
    def _generate_all_edge_features(self, num_nodes: int) -> np.ndarray:
        """
        【功能】：為所有節點對生成邊特徵
        
        【策略】：
            - 模擬真實網路環境
            - 可以後續替換為真實數據
        
        【輸出】：
            edge_features: (N, N, 3)
        """
        edge_features = np.zeros((num_nodes, num_nodes, 3), dtype=np.float32)
        
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j:
                    # 自環：最優通訊條件
                    edge_features[i, j] = [
                        self.latency_range[0],      # 最低延遲
                        self.bandwidth_range[1],    # 最高頻寬
                        self.distance_range[0]      # 最近距離
                    ]
                else:
                    # 隨機生成（未來可替換為真實數據）
                    latency = np.random.uniform(*self.latency_range)
                    bandwidth = np.random.uniform(*self.bandwidth_range)
                    distance = np.random.uniform(*self.distance_range)
                    
                    edge_features[i, j] = [latency, bandwidth, distance]
        
        # 確保對稱性（無向圖）
        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                avg_features = (edge_features[i, j] + edge_features[j, i]) / 2
                edge_features[i, j] = avg_features
                edge_features[j, i] = avg_features
        
        return edge_features
    
    
    def _build_topology_based_graph(self, edge_features: np.ndarray) -> np.ndarray:
        """
        【核心函數】：基於邊特徵構建K-NN圖
        
        【方法】：計算通訊質量分數，選擇Top-K連接
        
        【通訊質量分數】：
            Score = w1 * (1 - norm_latency) + w2 * norm_bandwidth + w3 * (1 - norm_distance)
            
            - 延遲越低越好 → 1 - norm_latency
            - 頻寬越高越好 → norm_bandwidth
            - 距離越近越好 → 1 - norm_distance
        
        【參數】：
            edge_features: (N, N, 3) - [延遲, 頻寬, 距離]
        
        【輸出】：
            adjacency_matrix: (N, N)
        """
        N = edge_features.shape[0]
        
        # ========================================
        # Step 1: 計算通訊質量分數
        # ========================================
        
        # 提取三個維度
        latency = edge_features[:, :, 0]      # (N, N)
        bandwidth = edge_features[:, :, 1]    # (N, N)
        distance = edge_features[:, :, 2]     # (N, N)
        
        # 標準化到[0, 1]（排除對角線）
        def normalize_matrix(matrix):
            """Min-Max標準化（排除對角線）"""
            mask = ~np.eye(N, dtype=bool)  # 非對角線元素
            values = matrix[mask]
            
            min_val = values.min()
            max_val = values.max()
            
            if max_val - min_val < 1e-6:
                return np.zeros_like(matrix)
            
            normalized = (matrix - min_val) / (max_val - min_val)
            return normalized
        
        norm_latency = normalize_matrix(latency)
        norm_bandwidth = normalize_matrix(bandwidth)
        norm_distance = normalize_matrix(distance)
        
        # 計算通訊質量分數（可調整權重）
        w1, w2, w3 = 0.4, 0.4, 0.2  # 延遲和頻寬更重要
        
        quality_score = (
            w1 * (1 - norm_latency) +    # 延遲越低越好
            w2 * norm_bandwidth +         # 頻寬越高越好
            w3 * (1 - norm_distance)      # 距離越近越好
        )
        
        # 對角線設為0（不選自己作為鄰居）
        np.fill_diagonal(quality_score, 0)
        
        # ========================================
        # Step 2: 基於質量分數構建K-NN圖
        # ========================================
        adjacency_matrix = np.zeros((N, N), dtype=np.float32)
        
        for i in range(N):
            # 找出質量分數最高的K個鄰居
            # argsort默認升序，[::-1]變降序，取前K個
            top_k_neighbors = np.argsort(quality_score[i])[::-1][:self.k_neighbors]
            
            # 在鄰接矩陣中標記這些邊
            adjacency_matrix[i, top_k_neighbors] = 1.0
        
        # 對稱化（無向圖）
        adjacency_matrix = np.maximum(adjacency_matrix, adjacency_matrix.T)
        
        # 添加自環
        np.fill_diagonal(adjacency_matrix, 1.0)
        
        return adjacency_matrix
    
    
    def _normalize_edge_features(self, edge_features: np.ndarray, 
                                 adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        【功能】：標準化邊特徵（Z-score）
        
        【注意】：只標準化存在的邊
        """
        normalized_features = edge_features.copy()
        
        for feature_dim in range(3):
            mask = (adjacency_matrix > 0) & (np.eye(adjacency_matrix.shape[0]) == 0)
            feature_values = edge_features[:, :, feature_dim][mask]
            
            if len(feature_values) > 0:
                mean = feature_values.mean()
                std = feature_values.std()
                
                if std < 1e-6:
                    std = 1.0
                
                normalized_features[:, :, feature_dim][mask] = \
                    (edge_features[:, :, feature_dim][mask] - mean) / std
                
                feature_names = ['延遲', '頻寬', '距離']
                print(f"    - {feature_names[feature_dim]}: mean={mean:.2f}, std={std:.2f}")
        
        # 自環設為0
        for i in range(adjacency_matrix.shape[0]):
            normalized_features[i, i] = [0.0, 0.0, 0.0]
        
        return normalized_features