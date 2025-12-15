"""
=================================================================
圖構建器（Graph Builder）
=================================================================
【功能】：將客戶端的embeddings轉換為圖結構

【輸入】：
    - embeddings: numpy array, shape (N, D)
    - N: 客戶端數量
    - D: embedding維度

【輸出】：
    - adjacency_matrix: shape (N, N) - 鄰接矩陣
    - edge_features: shape (N, N, 3) - 邊特徵（延遲、頻寬、距離）

【使用方式】：
    builder = GraphBuilder(config)
    adj, edge_feat = builder.build_graph(embeddings)
=================================================================
"""

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from typing import Tuple


class GraphBuilder_embedding:
    """
    【圖構建器類】
    
    【功能】：
        1. 基於embeddings構建K-NN圖
        2. 生成模擬的邊特徵（網路拓撲）
        3. 標準化特徵
    
    【初始化參數】：
        config: 配置對象
        seed: 隨機種子（用於生成邊特徵）
    """
    
    def __init__(self, config, seed=None):
        """
        【構造函數】：初始化圖構建器
        """
        self.config = config
        self.k_neighbors = config.K_NEIGHBORS  # K-NN的K值（預設8）
        
        # 邊特徵的範圍（用於生成模擬數據）
        self.latency_range = config.LATENCY_RANGE      # (10, 200) ms
        self.bandwidth_range = config.BANDWIDTH_RANGE  # (1, 100) Mbps
        self.distance_range = config.DISTANCE_RANGE    # (0.1, 50) km
        
        # 設定隨機種子（確保每次生成相同的邊特徵）
        if seed is not None:
            np.random.seed(seed)
        elif hasattr(config, 'SEED'):
            np.random.seed(config.SEED)
        
        print(f"✓ 圖構建器初始化完成")
        print(f"  - K-NN的K值: {self.k_neighbors}")
        print(f"  - 延遲範圍: {self.latency_range} ms")
        print(f"  - 頻寬範圍: {self.bandwidth_range} Mbps")
        print(f"  - 距離範圍: {self.distance_range} km")
    
    
    def build_graph(self, embeddings: np.ndarray, return_torch: bool = False) -> Tuple:
        """
        【主函數】：構建完整的圖結構
        
        【輸入】：
            embeddings: numpy array, shape (N, D)
                - N: 客戶端數量（例如20）
                - D: embedding維度（例如39）
            return_torch: 是否返回PyTorch tensor（預設False）
        
        【輸出】：
            adjacency_matrix: shape (N, N) - 鄰接矩陣
            edge_features: shape (N, N, 3) - 邊特徵矩陣
        
        【流程】：
            1. 使用K-NN算法找出每個節點的K個鄰居
            2. 構建鄰接矩陣
            3. 生成邊特徵
            4. 標準化邊特徵
        """
        num_nodes = embeddings.shape[0]  # 客戶端數量
        
        print(f"\n開始構建圖...")
        print(f"  - 節點數: {num_nodes}")
        print(f"  - Embedding維度: {embeddings.shape[1]}")
        
        # ========================================
        # Step 1: 構建K-NN圖（找鄰居）
        # ========================================
        adjacency_matrix = self._build_knn_graph(embeddings)
        print(f"  ✓ K-NN圖構建完成，邊數: {adjacency_matrix.sum() // 2}")
        
        # ========================================
        # Step 2: 生成邊特徵（模擬網路拓撲）
        # ========================================
        edge_features = self._generate_edge_features(num_nodes, adjacency_matrix)
        print(f"  ✓ 邊特徵生成完成")
        
        # ========================================
        # Step 3: 標準化邊特徵
        # ========================================
        edge_features = self._normalize_edge_features(edge_features, adjacency_matrix)
        print(f"  ✓ 邊特徵標準化完成")
        
        # ========================================
        # Step 4: 轉換為PyTorch tensor（如果需要）
        # ========================================
        if return_torch:
            adjacency_matrix = torch.FloatTensor(adjacency_matrix)
            edge_features = torch.FloatTensor(edge_features)
        
        print(f"✓ 圖構建完成！")
        
        return adjacency_matrix, edge_features
    
    
    def _build_knn_graph(self, embeddings: np.ndarray) -> np.ndarray:
        """
        【功能】：使用K-NN算法構建鄰接矩陣
        
        【原理】：
            - 對於每個節點，找出embedding空間中最近的K個鄰居
            - 如果節點i和節點j互為鄰居，則連接它們
        
        【K-NN算法】：
            1. 計算節點i到所有其他節點的距離（歐氏距離）
            2. 選擇距離最小的K個節點作為鄰居
            3. 在節點i和這K個鄰居之間建立邊
        
        【輸入】：
            embeddings: shape (N, D)
        
        【輸出】：
            adjacency_matrix: shape (N, N)
                - adj[i][j] = 1 表示節點i和j之間有邊
                - adj[i][j] = 0 表示沒有邊
        """
        num_nodes = embeddings.shape[0]
        
        # ========================================
        # Step 1: 使用sklearn的K-NN算法
        # ========================================
        # 【原理】：
        # - K-NN會計算每個點到其他所有點的歐氏距離
        # - 距離公式：d(i,j) = sqrt(sum((x_i - x_j)^2))
        
        # 創建K-NN模型
        # k+1是因為最近的鄰居包括自己，我們需要排除自己
        knn = NearestNeighbors(
            n_neighbors=self.k_neighbors + 1,  # +1因為包括自己
            metric='euclidean',                # 使用歐氏距離
            algorithm='auto'                   # 自動選擇最快算法
        )
        
        # 訓練K-NN模型（實際上是建立索引）
        knn.fit(embeddings)
        
        # 找出每個節點的K個最近鄰居
        # distances: shape (N, K+1) - 到K+1個鄰居的距離
        # indices: shape (N, K+1) - K+1個鄰居的索引
        distances, indices = knn.kneighbors(embeddings)
        
        # ========================================
        # Step 2: 構建鄰接矩陣
        # ========================================
        adjacency_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        
        for i in range(num_nodes):
            # 取得節點i的鄰居（排除第0個，因為是自己）
            neighbors = indices[i, 1:]  # 排除自己，取K個鄰居
            
            # 在鄰接矩陣中標記這些邊
            for neighbor in neighbors:
                adjacency_matrix[i, neighbor] = 1.0
        
        # ========================================
        # Step 3: 對稱化（無向圖）
        # ========================================
        # 【原理】：
        # - 如果節點i連接到節點j，則節點j也應該連接到節點i
        # - 這確保圖是無向的（邊沒有方向）
        
        # 方法：取矩陣和其轉置的最大值
        # 如果adj[i][j]=1 或 adj[j][i]=1，則最終adj[i][j]=adj[j][i]=1
        adjacency_matrix = np.maximum(adjacency_matrix, adjacency_matrix.T)
        
        # ========================================
        # Step 4: 添加自環（可選）
        # ========================================
        # 【說明】：GAT通常需要自環（節點連接到自己）
        # 這讓節點在聚合時也考慮自己的特徵
        np.fill_diagonal(adjacency_matrix, 1.0)
        
        return adjacency_matrix
    
    
    def _generate_edge_features(self, num_nodes: int, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        【功能】：為每條邊生成特徵（模擬網路拓撲）
        
        【邊特徵】：
            1. 延遲（latency）：數據傳輸延遲，單位ms
            2. 頻寬（bandwidth）：網路頻寬，單位Mbps
            3. 距離（distance）：物理距離，單位km
        
        【生成策略】：
            - 目前使用隨機生成（模擬真實場景）
            - 未來可以替換為真實的網路拓撲數據
        
        【輸入】：
            num_nodes: 節點數量
            adjacency_matrix: 鄰接矩陣（用於判斷哪些邊存在）
        
        【輸出】：
            edge_features: shape (N, N, 3)
                - edge_features[i][j] = [延遲, 頻寬, 距離]
                - 如果i和j之間沒有邊，則為[0, 0, 0]
        """
        # 初始化邊特徵矩陣
        edge_features = np.zeros((num_nodes, num_nodes, 3), dtype=np.float32)
        
        # ========================================
        # 遍歷所有可能的邊
        # ========================================
        for i in range(num_nodes):
            for j in range(num_nodes):
                # 只處理存在的邊（adj[i][j] > 0）
                if adjacency_matrix[i, j] > 0:
                    
                    if i == j:
                        # ========================================
                        # 自環的邊特徵（節點到自己）
                        # ========================================
                        # 自環代表節點的局部性，設定為最優值
                        edge_features[i, j] = [
                            10.0,   # 最低延遲（本地）
                            100.0,  # 最高頻寬
                            0.0     # 零距離
                        ]
                    
                    else:
                        # ========================================
                        # 普通邊的特徵（節點i到節點j）
                        # ========================================
                        
                        # 1. 延遲（latency）
                        # - 範圍：10-200 ms
                        # - 符合均勻分佈
                        latency = np.random.uniform(
                            self.latency_range[0],
                            self.latency_range[1]
                        )
                        
                        # 2. 頻寬（bandwidth）
                        # - 範圍：1-100 Mbps
                        # - 符合均勻分佈
                        bandwidth = np.random.uniform(
                            self.bandwidth_range[0],
                            self.bandwidth_range[1]
                        )
                        
                        # 3. 距離（distance）
                        # - 範圍：0.1-50 km
                        # - 符合均勻分佈
                        distance = np.random.uniform(
                            self.distance_range[0],
                            self.distance_range[1]
                        )
                        
                        edge_features[i, j] = [latency, bandwidth, distance]
        
        # ========================================
        # 確保對稱性（無向圖的邊特徵應該相同）
        # ========================================
        # edge[i][j] 和 edge[j][i] 應該相同
        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                if adjacency_matrix[i, j] > 0:
                    # 讓兩個方向的邊特徵相同（取平均）
                    avg_features = (edge_features[i, j] + edge_features[j, i]) / 2
                    edge_features[i, j] = avg_features
                    edge_features[j, i] = avg_features
        
        return edge_features
    
    
    def _normalize_edge_features(self, edge_features: np.ndarray, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        【功能】：標準化邊特徵
        
        【為什麼需要標準化？】
            - 三個特徵的量綱不同：
              * 延遲：10-200 ms
              * 頻寬：1-100 Mbps
              * 距離：0.1-50 km
            - 量綱差異大會導致某些特徵主導訓練
            - 標準化後所有特徵都在相似範圍內
        
        【標準化方法】：Z-score標準化
            x_normalized = (x - mean) / std
            
            - 標準化後：mean=0, std=1
            - 大部分值在[-3, 3]範圍內
        
        【注意】：
            - 只對存在的邊進行標準化
            - 不存在的邊保持為0
        
        【輸入】：
            edge_features: shape (N, N, 3) - 原始邊特徵
            adjacency_matrix: shape (N, N) - 用於判斷哪些邊存在
        
        【輸出】：
            normalized_features: shape (N, N, 3) - 標準化後的邊特徵
        """
        normalized_features = edge_features.copy()
        
        # ========================================
        # 對每個特徵維度分別標準化
        # ========================================
        for feature_dim in range(3):  # 0:延遲, 1:頻寬, 2:距離
            
            # Step 1: 提取所有存在的邊的該維度特徵
            # =======================================
            # 只考慮有邊的位置（adj > 0 且 不是自環）
            mask = (adjacency_matrix > 0) & (np.eye(adjacency_matrix.shape[0]) == 0)
            
            # 提取這些邊的特徵值
            feature_values = edge_features[:, :, feature_dim][mask]
            
            # Step 2: 計算均值和標準差
            # =======================================
            if len(feature_values) > 0:
                mean = feature_values.mean()
                std = feature_values.std()
                
                # 避免除以0（如果所有值都相同）
                if std < 1e-6:
                    std = 1.0
                
                # Step 3: 標準化
                # =======================================
                # 公式：z = (x - mean) / std
                normalized_features[:, :, feature_dim][mask] = \
                    (edge_features[:, :, feature_dim][mask] - mean) / std
                
                # 輸出標準化資訊
                feature_names = ['延遲', '頻寬', '距離']
                print(f"    - {feature_names[feature_dim]}: mean={mean:.2f}, std={std:.2f}")
        
        # ========================================
        # 自環的特徵保持為0（已標準化）
        # ========================================
        for i in range(adjacency_matrix.shape[0]):
            normalized_features[i, i] = [0.0, 0.0, 0.0]
        
        return normalized_features


# ============================================================
# 輔助函數：可視化圖結構
# ============================================================
def visualize_graph(adjacency_matrix, embeddings=None, save_path=None):
    """
    【功能】：可視化圖結構（可選）
    
    【使用】：
        import matplotlib.pyplot as plt
        visualize_graph(adj, embeddings, 'graph.png')
    
    【注意】：這是可選功能，主要用於debug和展示
    """
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
        
        # 創建NetworkX圖對象
        G = nx.Graph()
        num_nodes = adjacency_matrix.shape[0]
        
        # 添加節點
        G.add_nodes_from(range(num_nodes))
        
        # 添加邊（排除自環）
        edges = []
        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                if adjacency_matrix[i, j] > 0:
                    edges.append((i, j))
        
        G.add_edges_from(edges)
        
        # 繪圖
        plt.figure(figsize=(12, 10))
        
        if embeddings is not None:
            # 使用embedding的前兩維作為節點位置（如果有的話）
            pos = {i: embeddings[i, :2] for i in range(num_nodes)}
        else:
            # 使用spring layout自動計算位置
            pos = nx.spring_layout(G, seed=42)
        
        # 繪製節點和邊
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                               node_size=500, alpha=0.9)
        nx.draw_networkx_labels(G, pos, font_size=10)
        nx.draw_networkx_edges(G, pos, alpha=0.5, width=1.5)
        
        plt.title(f"K-NN Graph (Nodes={num_nodes}, Edges={len(edges)})")
        plt.axis('off')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ 圖結構已保存至 {save_path}")
        else:
            plt.show()
        
        plt.close()
        
    except ImportError:
        print("⚠️ 需要安裝 networkx 來可視化圖結構")
        print("   運行: pip install networkx")


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：驗證圖構建器是否正確工作
    
    【運行】：python embedding/graph_builder.py
    """
    print("=" * 60)
    print("測試圖構建器")
    print("=" * 60)
    
    # ========================================
    # 1. 導入配置
    # ========================================
    import sys
    sys.path.append('..')
    from configs.config import Config
    
    cfg = Config()
    cfg.set_seed()
    
    # ========================================
    # 2. 創建假的embeddings（模擬20個客戶端）
    # ========================================
    print("\n1. 創建假embeddings...")
    num_clients = 20
    embedding_dim = 39
    
    # 生成隨機embeddings
    fake_embeddings = np.random.randn(num_clients, embedding_dim)
    print(f"   ✓ Embeddings shape: {fake_embeddings.shape}")
    
    # ========================================
    # 3. 創建圖構建器
    # ========================================
    print("\n2. 創建圖構建器...")
    builder = GraphBuilder(cfg, seed=42)
    
    # ========================================
    # 4. 構建圖
    # ========================================
    print("\n3. 構建圖...")
    adj_matrix, edge_features = builder.build_graph(fake_embeddings)
    
    print(f"\n   ✓ 圖構建成功！")
    print(f"   - 鄰接矩陣 shape: {adj_matrix.shape}")
    print(f"   - 邊特徵矩陣 shape: {edge_features.shape}")
    
    # ========================================
    # 5. 檢查結果的正確性
    # ========================================
    print("\n4. 檢查結果...")
    
    # 檢查1：鄰接矩陣是否對稱
    is_symmetric = np.allclose(adj_matrix, adj_matrix.T)
    print(f"   {'✓' if is_symmetric else '✗'} 鄰接矩陣對稱性: {is_symmetric}")
    
    # 檢查2：每個節點的鄰居數
    degrees = adj_matrix.sum(axis=1) - 1  # -1因為包含自環
    print(f"   ✓ 平均度數（鄰居數）: {degrees.mean():.1f}")
    print(f"   ✓ 度數範圍: [{degrees.min():.0f}, {degrees.max():.0f}]")
    
    # 檢查3：邊特徵是否在合理範圍
    non_zero_edges = adj_matrix > 0
    non_self_edges = non_zero_edges & (np.eye(num_clients) == 0)
    
    if non_self_edges.any():
        latencies = edge_features[:, :, 0][non_self_edges]
        bandwidths = edge_features[:, :, 1][non_self_edges]
        distances = edge_features[:, :, 2][non_self_edges]
        
        print(f"\n   邊特徵統計（標準化後）:")
        print(f"   ✓ 延遲 - mean: {latencies.mean():.3f}, std: {latencies.std():.3f}")
        print(f"   ✓ 頻寬 - mean: {bandwidths.mean():.3f}, std: {bandwidths.std():.3f}")
        print(f"   ✓ 距離 - mean: {distances.mean():.3f}, std: {distances.std():.3f}")
    
    # 檢查4：數值合理性
    checks = [
        (adj_matrix.shape == (num_clients, num_clients), 
         f"鄰接矩陣維度應為({num_clients}, {num_clients})"),
        (edge_features.shape == (num_clients, num_clients, 3), 
         f"邊特徵維度應為({num_clients}, {num_clients}, 3)"),
        (is_symmetric, "鄰接矩陣應對稱"),
        (not np.isnan(edge_features).any(), "邊特徵不應包含NaN"),
        (degrees.mean() >= cfg.K_NEIGHBORS * 0.8, 
         f"平均度數應接近K={cfg.K_NEIGHBORS}"),
    ]
    
    print("\n5. 全面檢查...")
    all_pass = True
    for check, msg in checks:
        if check:
            print(f"   ✓ {msg}")
        else:
            print(f"   ✗ {msg}")
            all_pass = False
    
    # ========================================
    # 6. 可視化（可選）
    # ========================================
    print("\n6. 嘗試可視化圖結構...")
    try:
        visualize_graph(adj_matrix, save_path='test_graph.png')
    except Exception as e:
        print(f"   ℹ️  可視化跳過: {e}")
    
    # ========================================
    # 總結
    # ========================================
    print("\n" + "=" * 60)
    if all_pass:
        print("✓✓✓ 所有測試通過！圖構建器正常運作")
    else:
        print("⚠️⚠️⚠️ 部分測試失敗，請檢查")
    print("=" * 60)