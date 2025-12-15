"""
=================================================================
對比學習損失函數（Contrastive Learning Losses）
=================================================================
【功能】：為GAT訓練提供損失函數

【損失類型】：
    1. L_structural: 結構對比損失（基於K-NN圖）
    2. L_semantic: 語義對比損失（基於proxy特徵）
    3. L_weak_supervision: 弱監督損失（基於HFL準確率）

【對比學習原理】：
    - 正樣本對：應該相似的節點
    - 負樣本對：應該不相似的節點
    - 目標：拉近正樣本，推遠負樣本

【使用方式】：
    loss_fn = ContrastiveLoss(config)
    loss = loss_fn(embeddings, adj, proxy_features, fl_accuracies)
=================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ContrastiveLoss(nn.Module):
    """
    【對比學習損失類】
    
    【功能】：
        - 計算多種對比學習損失
        - 根據權重組合成總損失
    
    【初始化參數】：
        config: 配置對象（包含loss權重、溫度等）
    """
    
    def __init__(self, config):
        """
        【構造函數】：初始化損失函數
        """
        super(ContrastiveLoss, self).__init__()
        
        self.config = config
        
        # Loss權重
        self.alpha = config.ALPHA_STRUCTURAL   # 結構對比損失權重（0.5）
        self.beta = config.BETA_SEMANTIC       # 語義對比損失權重（0.4）
        self.delta = config.DELTA_WEAK         # 弱監督損失權重（0.1）
        
        # 溫度參數（控制softmax的平滑度）
        self.temperature = config.TEMPERATURE  # 0.5
        
        # 語義相似度的Top-K
        self.semantic_top_k = 5  # 選擇最相似的5個節點作為正樣本
        
        print(f"✓ 對比學習損失函數初始化完成")
        print(f"  - α (結構): {self.alpha}")
        print(f"  - β (語義): {self.beta}")
        print(f"  - δ (弱監督): {self.delta}")
        print(f"  - 溫度: {self.temperature}")
    
    
    def forward(self, embeddings, adjacency, proxy_features=None, 
                fl_accuracies=None, cluster_labels=None):
        """
        【前向傳播】：計算總損失
        
        【輸入】：
            embeddings: (N, D) - GAT輸出的節點embeddings
            adjacency: (N, N) - 鄰接矩陣（用於結構對比）
            proxy_features: (N, 23) - Proxy任務特徵（用於語義對比，可選）
            fl_accuracies: (N,) - 每個客戶端的HFL準確率（用於弱監督，可選）
            cluster_labels: (N,) - 聚類標籤（用於弱監督，可選）
        
        【輸出】：
            total_loss: 標量 - 總損失
            loss_dict: 字典 - 各項損失的值（用於記錄）
        """
        loss_dict = {}
        total_loss = 0.0
        
        # ========================================
        # Loss 1: 結構對比損失（必須）
        # ========================================
        l_structural = self.structural_contrastive_loss(embeddings, adjacency)
        total_loss += self.alpha * l_structural
        loss_dict['structural'] = l_structural.item()
        
        # ========================================
        # Loss 2: 語義對比損失（如果提供proxy特徵）
        # ========================================
        if proxy_features is not None:
            l_semantic = self.semantic_contrastive_loss(embeddings, proxy_features)
            total_loss += self.beta * l_semantic
            loss_dict['semantic'] = l_semantic.item()
        else:
            loss_dict['semantic'] = 0.0
        
        # ========================================
        # Loss 3: 弱監督損失（如果提供HFL準確率和聚類標籤）
        # ========================================
        if fl_accuracies is not None and cluster_labels is not None:
            l_weak = self.weak_supervision_loss(fl_accuracies, cluster_labels)
            total_loss += self.delta * l_weak
            loss_dict['weak'] = l_weak.item()
        else:
            loss_dict['weak'] = 0.0
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict
    
    
    def structural_contrastive_loss(self, embeddings, adjacency):
        """
        【結構對比損失】（InfoNCE loss）
        
        【原理】：
            - 正樣本：K-NN圖中的鄰居
            - 負樣本：不是鄰居的節點
            - 目標：讓鄰居在embedding空間中更接近
        
        【公式】：
            L = -log( Σ_j∈N(i) exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ) )
            
            其中：
            - N(i): 節點i的鄰居集合
            - sim(z_i, z_j): cosine相似度
            - τ: 溫度參數
        
        【輸入】：
            embeddings: (N, D) - 節點embeddings
            adjacency: (N, N) - 鄰接矩陣
        
        【輸出】：
            loss: 標量
        """
        N = embeddings.size(0)
        
        # ========================================
        # Step 1: 計算所有節點對的相似度矩陣
        # ========================================
        # 使用cosine相似度
        # embeddings: (N, D)
        # 歸一化：每行的L2 norm = 1
        embeddings_norm = F.normalize(embeddings, p=2, dim=1)  # (N, D)
        
        # 相似度矩陣：(N, D) @ (D, N) = (N, N)
        similarity_matrix = torch.mm(embeddings_norm, embeddings_norm.t())  # (N, N)
        
        # 除以溫度參數
        similarity_matrix = similarity_matrix / self.temperature
        
        # ========================================
        # Step 2: 確保adjacency是tensor
        # ========================================
        if not isinstance(adjacency, torch.Tensor):
            adjacency = torch.FloatTensor(adjacency).to(embeddings.device)
        
        # ========================================
        # Step 3: 創建正樣本mask（排除自環）
        # ========================================
        # 正樣本：鄰居且不是自己
        positive_mask = adjacency.clone()
        positive_mask.fill_diagonal_(0)  # 排除自環
        
        # ========================================
        # Step 4: 計算InfoNCE loss
        # ========================================
        loss = 0.0
        
        for i in range(N):
            # 節點i的鄰居
            neighbors = positive_mask[i] > 0  # 布爾mask
            
            # 如果沒有鄰居（除了自己），跳過
            if not neighbors.any():
                continue
            
            # 分子：正樣本的exp(similarity)之和
            # similarity_matrix[i]: (N,) - 節點i到所有節點的相似度
            # neighbors: (N,) - 布爾mask，True表示是鄰居
            positive_sim = similarity_matrix[i][neighbors]  # (num_neighbors,)
            numerator = torch.exp(positive_sim).sum()  # 標量
            
            # 分母：所有節點的exp(similarity)之和（排除自己）
            # 創建mask：所有節點除了自己
            all_except_self = torch.ones(N, dtype=torch.bool, device=embeddings.device)
            all_except_self[i] = False
            
            denominator = torch.exp(similarity_matrix[i][all_except_self]).sum()  # 標量
            
            # 避免除以0或log(0)
            denominator = torch.clamp(denominator, min=1e-8)
            numerator = torch.clamp(numerator, min=1e-8)
            
            # InfoNCE loss：-log(分子/分母)
            loss += -torch.log(numerator / denominator)
        
        # 平均
        loss = loss / N
        
        return loss
    
    
    def semantic_contrastive_loss(self, embeddings, proxy_features):
        """
        【語義對比損失】
        
        【原理】：
            - 正樣本：proxy特徵相似的節點（Top-K）
            - 負樣本：proxy特徵不相似的節點
            - 目標：讓數據分佈相似的客戶端在embedding空間中更接近
        
        【proxy特徵相似度】：
            - 基於23維的proxy任務特徵（類別準確率、confidence等）
            - 計算cosine相似度，選擇Top-K作為正樣本
        
        【輸入】：
            embeddings: (N, D) - 節點embeddings
            proxy_features: (N, 23) - Proxy任務特徵
        
        【輸出】：
            loss: 標量
        """
        N = embeddings.size(0)
        
        # ========================================
        # Step 1: 計算proxy特徵的相似度矩陣
        # ========================================
        if not isinstance(proxy_features, torch.Tensor):
            proxy_features = torch.FloatTensor(proxy_features).to(embeddings.device)
        
        # 歸一化proxy特徵
        proxy_norm = F.normalize(proxy_features, p=2, dim=1)  # (N, 23)
        
        # 計算proxy特徵之間的相似度
        proxy_similarity = torch.mm(proxy_norm, proxy_norm.t())  # (N, N)
        
        # ========================================
        # Step 2: 為每個節點選擇Top-K相似的節點作為正樣本
        # ========================================
        # 排除自己：設置對角線為-1
        proxy_similarity_no_self = proxy_similarity.clone()
        proxy_similarity_no_self.fill_diagonal_(-1)
        
        # 選擇Top-K
        # topk返回(values, indices)
        _, top_k_indices = torch.topk(
            proxy_similarity_no_self, 
            k=min(self.semantic_top_k, N-1),  # 最多K個，且不超過N-1
            dim=1
        )  # (N, K)
        
        # 創建正樣本mask
        positive_mask = torch.zeros(N, N, dtype=torch.bool, device=embeddings.device)
        for i in range(N):
            positive_mask[i, top_k_indices[i]] = True
        
        # ========================================
        # Step 3: 計算embeddings的相似度矩陣
        # ========================================
        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        similarity_matrix = torch.mm(embeddings_norm, embeddings_norm.t())
        similarity_matrix = similarity_matrix / self.temperature
        
        # ========================================
        # Step 4: 計算InfoNCE loss
        # ========================================
        loss = 0.0
        
        for i in range(N):
            # 節點i的正樣本（proxy特徵相似的Top-K）
            positives = positive_mask[i]
            
            if not positives.any():
                continue
            
            # 分子：正樣本的exp(similarity)之和
            positive_sim = similarity_matrix[i][positives]
            numerator = torch.exp(positive_sim).sum()
            
            # 分母：所有節點的exp(similarity)之和（排除自己）
            all_except_self = torch.ones(N, dtype=torch.bool, device=embeddings.device)
            all_except_self[i] = False
            
            denominator = torch.exp(similarity_matrix[i][all_except_self]).sum()
            
            # 避免數值問題
            denominator = torch.clamp(denominator, min=1e-8)
            numerator = torch.clamp(numerator, min=1e-8)
            
            # InfoNCE loss
            loss += -torch.log(numerator / denominator)
        
        # 平均
        loss = loss / N
        
        return loss
    
    
    def weak_supervision_loss(self, fl_accuracies, cluster_labels):
        """
        【弱監督損失】
        
        【原理】：
            - 假設：同一cluster內的客戶端應該有相似的HFL準確率
            - 目標：最小化cluster內準確率的方差
        
        【使用時機】：
            - 第一輪分群：沒有這個loss（因為還沒有HFL結果）
            - 後續重新分群：可以利用上一輪的HFL準確率
        
        【輸入】：
            fl_accuracies: (N,) - 每個客戶端的測試準確率
            cluster_labels: (N,) - 聚類標籤（0, 1, 2, ...）
        
        【輸出】：
            loss: 標量
        """
        # ========================================
        # Step 1: 確保輸入是tensor
        # ========================================
        if not isinstance(fl_accuracies, torch.Tensor):
            fl_accuracies = torch.FloatTensor(fl_accuracies)
        if not isinstance(cluster_labels, torch.Tensor):
            cluster_labels = torch.LongTensor(cluster_labels)
        
        fl_accuracies = fl_accuracies.to(cluster_labels.device)
        
        # ========================================
        # Step 2: 計算每個cluster內的方差
        # ========================================
        unique_clusters = torch.unique(cluster_labels)
        total_variance = 0.0
        num_clusters = 0
        
        for cluster_id in unique_clusters:
            # 找出該cluster的所有客戶端
            cluster_mask = cluster_labels == cluster_id
            cluster_accs = fl_accuracies[cluster_mask]
            
            # 如果cluster只有1個客戶端，方差為0
            if cluster_accs.size(0) <= 1:
                continue
            
            # 計算方差
            variance = cluster_accs.var()
            total_variance += variance
            num_clusters += 1
        
        # 平均方差
        if num_clusters > 0:
            loss = total_variance / num_clusters
        else:
            loss = torch.tensor(0.0, device=fl_accuracies.device)
        
        return loss


# ============================================================
# 輔助函數：計算對比學習指標
# ============================================================
def compute_contrastive_accuracy(embeddings, adjacency, k=5):
    """
    【評估指標】：計算對比學習的準確率
    
    【定義】：
        - 對於每個節點，在embedding空間中找Top-K最近的鄰居
        - 計算這K個鄰居中有多少是真實鄰居（在圖中有邊）
        - Accuracy = (真實鄰居數) / K
    
    【輸入】：
        embeddings: (N, D)
        adjacency: (N, N)
        k: 選擇多少個最近鄰居
    
    【輸出】：
        accuracy: 平均準確率
    """
    N = embeddings.size(0)
    
    # 計算相似度矩陣
    embeddings_norm = F.normalize(embeddings, p=2, dim=1)
    similarity = torch.mm(embeddings_norm, embeddings_norm.t())
    
    # 排除自己
    similarity.fill_diagonal_(-1)
    
    # 找Top-K最相似的節點
    _, top_k_indices = torch.topk(similarity, k=min(k, N-1), dim=1)
    
    # 確保adjacency是tensor
    if not isinstance(adjacency, torch.Tensor):
        adjacency = torch.FloatTensor(adjacency).to(embeddings.device)
    
    # 計算準確率
    total_correct = 0
    for i in range(N):
        # 真實鄰居（排除自己）
        true_neighbors = (adjacency[i] > 0).nonzero(as_tuple=True)[0]
        true_neighbors = true_neighbors[true_neighbors != i]
        
        if len(true_neighbors) == 0:
            continue
        
        # 預測的Top-K鄰居
        pred_neighbors = top_k_indices[i]
        
        # 計算交集
        correct = sum(1 for pred in pred_neighbors if pred in true_neighbors)
        total_correct += correct / k
    
    accuracy = total_correct / N
    return accuracy


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：驗證損失函數是否正確工作
    
    【運行】：python losses/contrastive_loss.py
    """
    print("=" * 60)
    print("測試對比學習損失函數")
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
    # 2. 創建假數據
    # ========================================
    print("\n1. 創建假數據...")
    
    N = 20  # 節點數
    D = 32  # embedding維度
    
    # GAT輸出的embeddings
    embeddings = torch.randn(N, D)
    embeddings.requires_grad = True  # 需要計算梯度
    print(f"   ✓ Embeddings: {embeddings.shape}")
    
    # 鄰接矩陣
    adj = torch.zeros(N, N)
    for i in range(N):
        neighbors = np.random.choice(N, 8, replace=False)
        adj[i, neighbors] = 1
    adj = torch.maximum(adj, adj.T)
    adj.fill_diagonal_(1)
    print(f"   ✓ 鄰接矩陣: {adj.shape}")
    
    # Proxy特徵
    proxy_features = torch.randn(N, 23)
    print(f"   ✓ Proxy特徵: {proxy_features.shape}")
    
    # HFL準確率（模擬）
    fl_accuracies = torch.rand(N) * 0.3 + 0.5  # 0.5-0.8範圍
    print(f"   ✓ HFL準確率: {fl_accuracies.shape}")
    
    # 聚類標籤（模擬K-means結果）
    cluster_labels = torch.randint(0, 5, (N,))  # 5個clusters
    print(f"   ✓ 聚類標籤: {cluster_labels.shape}")
    
    # ========================================
    # 3. 測試結構對比損失
    # ========================================
    print("\n2. 測試結構對比損失...")
    
    loss_fn = ContrastiveLoss(cfg)
    
    l_struct = loss_fn.structural_contrastive_loss(embeddings, adj)
    print(f"   ✓ L_structural: {l_struct.item():.4f}")
    assert not torch.isnan(l_struct), "Loss不應為NaN"
    assert l_struct.item() > 0, "Loss應為正數"
    
    # ========================================
    # 4. 測試語義對比損失
    # ========================================
    print("\n3. 測試語義對比損失...")
    
    l_sem = loss_fn.semantic_contrastive_loss(embeddings, proxy_features)
    print(f"   ✓ L_semantic: {l_sem.item():.4f}")
    assert not torch.isnan(l_sem), "Loss不應為NaN"
    
    # ========================================
    # 5. 測試弱監督損失
    # ========================================
    print("\n4. 測試弱監督損失...")
    
    l_weak = loss_fn.weak_supervision_loss(fl_accuracies, cluster_labels)
    print(f"   ✓ L_weak: {l_weak.item():.4f}")
    assert not torch.isnan(l_weak), "Loss不應為NaN"
    
    # ========================================
    # 6. 測試總損失
    # ========================================
    print("\n5. 測試總損失...")
    
    total_loss, loss_dict = loss_fn(
        embeddings=embeddings,
        adjacency=adj,
        proxy_features=proxy_features,
        fl_accuracies=fl_accuracies,
        cluster_labels=cluster_labels
    )
    
    print(f"   ✓ Total loss: {total_loss.item():.4f}")
    print(f"   - Structural: {loss_dict['structural']:.4f}")
    print(f"   - Semantic: {loss_dict['semantic']:.4f}")
    print(f"   - Weak: {loss_dict['weak']:.4f}")
    
    # ========================================
    # 7. 測試反向傳播
    # ========================================
    print("\n6. 測試反向傳播...")
    
    total_loss.backward()
    
    has_grad = embeddings.grad is not None and not torch.all(embeddings.grad == 0)
    print(f"   {'✓' if has_grad else '✗'} 梯度已計算")
    print(f"   - 梯度範圍: [{embeddings.grad.min():.4f}, {embeddings.grad.max():.4f}]")
    
    # ========================================
    # 8. 測試對比學習準確率
    # ========================================
    print("\n7. 測試評估指標...")
    
    accuracy = compute_contrastive_accuracy(embeddings, adj, k=5)
    print(f"   ✓ 對比學習準確率: {accuracy:.4f}")
    print(f"   （Top-5鄰居中有多少是真實鄰居）")
    
    # ========================================
    # 9. 全面檢查
    # ========================================
    print("\n8. 全面檢查...")
    
    checks = [
        (not torch.isnan(total_loss), "Total loss不應為NaN"),
        (total_loss.item() > 0, "Total loss應為正數"),
        (has_grad, "應該有梯度"),
        (total_loss.requires_grad, "Loss應可微分"),
        (0 <= accuracy <= 1, "準確率應在[0,1]範圍內"),
    ]
    
    all_pass = True
    for check, msg in checks:
        if check:
            print(f"   ✓ {msg}")
        else:
            print(f"   ✗ {msg}")
            all_pass = False
    
    # ========================================
    # 總結
    # ========================================
    print("\n" + "=" * 60)
    if all_pass:
        print("✓✓✓ 所有測試通過！損失函數正常運作")
    else:
        print("⚠️⚠️⚠️ 部分測試失敗，請檢查")
    print("=" * 60)