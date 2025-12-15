"""
=================================================================
圖注意力網路（Graph Attention Network, GAT）
=================================================================
【功能】：處理圖結構數據，學習節點表示

【核心思想】：
    - 節點聚合鄰居的資訊
    - 使用注意力機制決定鄰居的重要性
    - 融合邊特徵（延遲、頻寬、距離）

【輸入】：
    - node_features: (N, D_in) - 節點特徵（39維embedding）
    - adjacency: (N, N) - 鄰接矩陣
    - edge_features: (N, N, E) - 邊特徵（3維）

【輸出】：
    - new_features: (N, D_out) - 新的節點表示（32維）

【使用方式】：
    model = GATWithEdgeFeatures(
        input_dim=39,
        hidden_dim=64, 
        output_dim=32,
        num_heads=4
    )
    output = model(node_features, adjacency, edge_features)
=================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GATLayer(nn.Module):
    """
    【單層GAT】
    
    【功能】：
        1. 計算節點之間的注意力權重
        2. 融合邊特徵
        3. 聚合鄰居資訊
    
    【參數】：
        input_dim: 輸入特徵維度
        output_dim: 輸出特徵維度
        edge_dim: 邊特徵維度
        dropout: Dropout比例
        alpha: LeakyReLU的負斜率
        concat: 是否連接多頭輸出（最後一層設為False）
    """
    
    def __init__(self, input_dim, output_dim, edge_dim=3, 
                 dropout=0.3, alpha=0.2, concat=True):
        """
        【構造函數】：初始化GAT層
        """
        super(GATLayer, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.edge_dim = edge_dim
        self.dropout = dropout
        self.alpha = alpha
        self.concat = concat
        
        # ========================================
        # 可學習的參數
        # ========================================
        
        # 1. 節點特徵變換矩陣 W
        # 將輸入特徵從 input_dim 維變換到 output_dim 維
        self.W = nn.Parameter(torch.zeros(size=(input_dim, output_dim)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        # 2. 注意力權重向量 a
        # 用於計算節點對之間的注意力分數
        # 輸入是兩個節點的特徵拼接：2 * output_dim
        self.a = nn.Parameter(torch.zeros(size=(2 * output_dim, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        # 3. 邊特徵處理的MLP
        # 將邊特徵從 edge_dim 維映射到 1 維（作為注意力的調製因子）
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_dim * 2),
            nn.ReLU(),
            nn.Linear(edge_dim * 2, 1),
            nn.Sigmoid()  # 輸出範圍[0, 1]，用於調製注意力
        )
        
        # 4. 激活函數和Dropout
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.dropout_layer = nn.Dropout(self.dropout)
    
    
    def forward(self, x, adj, edge_feat=None):
        """
        【前向傳播】
        
        【輸入】：
            x: (N, input_dim) - 節點特徵
            adj: (N, N) - 鄰接矩陣（0或1）
            edge_feat: (N, N, edge_dim) - 邊特徵（可選）
        
        【輸出】：
            out: (N, output_dim) - 新的節點特徵
        
        【流程】：
            1. 節點特徵變換：h = x @ W
            2. 計算注意力分數：e_ij = attention(h_i, h_j)
            3. 融合邊特徵：e_ij = e_ij * edge_weight(edge_ij)
            4. Softmax歸一化：α_ij = softmax_j(e_ij)
            5. 聚合鄰居：h_i' = Σ_j α_ij * h_j
        """
        N = x.size(0)  # 節點數量
        
        # ========================================
        # Step 1: 節點特徵變換
        # ========================================
        # x: (N, input_dim)
        # W: (input_dim, output_dim)
        # h: (N, output_dim)
        h = torch.mm(x, self.W)  # 矩陣乘法：x @ W
        
        # ========================================
        # Step 2: 計算注意力分數（未歸一化）
        # ========================================
        # 我們需要計算每對節點 (i, j) 的注意力分數
        
        # 2.1 準備拼接
        # 對於每個節點i，我們需要它和所有節點j的特徵拼接
        # h_repeat_i: (N, N, output_dim) - 每行是節點i的特徵重複N次
        # h_repeat_j: (N, N, output_dim) - 每列是節點j的特徵重複N次
        
        h_repeat_i = h.unsqueeze(1).repeat(1, N, 1)  # (N, 1, D) → (N, N, D)
        h_repeat_j = h.unsqueeze(0).repeat(N, 1, 1)  # (1, N, D) → (N, N, D)
        
        # 2.2 拼接節點對的特徵
        # (N, N, 2*output_dim)
        h_concat = torch.cat([h_repeat_i, h_repeat_j], dim=2)
        
        # 2.3 計算注意力能量（attention energy）
        # e[i][j] 表示節點j對節點i的重要性（未歸一化）
        # h_concat: (N, N, 2*output_dim)
        # self.a: (2*output_dim, 1)
        # e: (N, N, 1) → squeeze → (N, N)
        e = torch.matmul(h_concat, self.a).squeeze(2)  # (N, N)
        
        # 2.4 應用LeakyReLU激活
        e = self.leakyrelu(e)  # (N, N)
        
        # ========================================
        # Step 3: 融合邊特徵（如果提供）
        # ========================================
        if edge_feat is not None:
            # edge_feat: (N, N, edge_dim)
            # 通過MLP處理邊特徵，得到調製因子
            
            # 將(N, N, edge_dim)展平為(N*N, edge_dim)
            edge_feat_flat = edge_feat.view(-1, self.edge_dim)
            
            # 通過MLP: (N*N, edge_dim) → (N*N, 1)
            edge_weights = self.edge_mlp(edge_feat_flat)
            
            # 恢復形狀: (N*N, 1) → (N, N)
            edge_weights = edge_weights.view(N, N)
            
            # 調製注意力分數
            # 邊特徵好（低延遲、高頻寬、近距離）→ edge_weight接近1 → 保持e
            # 邊特徵差 → edge_weight接近0 → 降低e
            e = e * edge_weights
        
        # ========================================
        # Step 4: 遮罩（Masking）
        # ========================================
        # 只保留鄰接矩陣中存在的邊的注意力分數
        # 不存在的邊設為-∞，softmax後會變成0
        
        # 創建一個很大的負數遮罩
        zero_vec = -9e15 * torch.ones_like(e)
        
        # 將adj轉為與e相同的設備和dtype
        if not isinstance(adj, torch.Tensor):
            adj = torch.FloatTensor(adj).to(e.device)
        
        # 哪裡adj=0（沒有邊），就用-∞替換
        attention = torch.where(adj > 0, e, zero_vec)
        
        # ========================================
        # Step 5: Softmax歸一化
        # ========================================
        # 對每個節點的所有鄰居做softmax
        # attention: (N, N)
        # 沿著dim=1（列）做softmax：每行的和為1
        attention = F.softmax(attention, dim=1)  # (N, N)
        
        # Dropout（訓練時隨機丟棄一些注意力連接）
        attention = self.dropout_layer(attention)
        
        # ========================================
        # Step 6: 聚合鄰居特徵
        # ========================================
        # attention: (N, N) - 注意力權重矩陣
        # h: (N, output_dim) - 變換後的節點特徵
        # 矩陣乘法：(N, N) @ (N, output_dim) = (N, output_dim)
        
        # 對於節點i：
        # h_out[i] = Σ_j attention[i][j] * h[j]
        h_out = torch.mm(attention, h)  # (N, output_dim)
        
        # ========================================
        # Step 7: 激活（如果需要拼接多頭）
        # ========================================
        if self.concat:
            # 中間層：使用ELU激活
            return F.elu(h_out)
        else:
            # 最後一層：直接返回（或在外面激活）
            return h_out


class MultiHeadGATLayer(nn.Module):
    """
    【多頭注意力GAT層】
    
    【功能】：
        - 並行運行多個GAT層（多個注意力頭）
        - 每個頭學習不同的注意力模式
        - 最後拼接或平均多個頭的輸出
    
    【類比】：
        就像Transformer，多個頭可以關注不同方面：
        - Head 1關注數據分佈相似性
        - Head 2關注網路拓撲接近性
        - Head 3關注通訊效率
        - Head 4探索其他模式
    """
    
    def __init__(self, input_dim, output_dim, num_heads=4, 
                 edge_dim=3, dropout=0.3, concat=True):
        """
        【構造函數】
        
        【參數】：
            num_heads: 注意力頭的數量（預設4）
            concat: 是否拼接多頭輸出（True）或平均（False）
        """
        super(MultiHeadGATLayer, self).__init__()
        
        self.num_heads = num_heads
        self.concat = concat
        
        # 如果拼接，每個頭輸出 output_dim // num_heads
        # 如果平均，每個頭輸出 output_dim
        if concat:
            assert output_dim % num_heads == 0, \
                f"output_dim ({output_dim}) 必須能被 num_heads ({num_heads}) 整除"
            self.head_dim = output_dim // num_heads
        else:
            self.head_dim = output_dim
        
        # 創建多個GAT層（每個頭一個）
        self.attention_heads = nn.ModuleList([
            GATLayer(
                input_dim=input_dim,
                output_dim=self.head_dim,
                edge_dim=edge_dim,
                dropout=dropout,
                concat=True  # 每個頭內部使用ELU激活
            )
            for _ in range(num_heads)
        ])
    
    
    def forward(self, x, adj, edge_feat=None):
        """
        【前向傳播】
        
        【輸入】：
            x: (N, input_dim)
            adj: (N, N)
            edge_feat: (N, N, edge_dim)
        
        【輸出】：
            out: (N, output_dim)
        """
        # 每個頭獨立計算
        head_outputs = [
            head(x, adj, edge_feat) 
            for head in self.attention_heads
        ]
        # head_outputs: list of (N, head_dim)
        
        if self.concat:
            # 拼接：[head1, head2, head3, head4] → (N, num_heads * head_dim)
            out = torch.cat(head_outputs, dim=1)  # (N, output_dim)
        else:
            # 平均：(head1 + head2 + head3 + head4) / 4 → (N, head_dim)
            out = torch.mean(torch.stack(head_outputs), dim=0)  # (N, output_dim)
        
        return out


class GATWithEdgeFeatures(nn.Module):
    """
    【完整的GAT模型】
    
    【架構】：
        Input (N, 39)
          ↓
        Multi-Head GAT Layer 1 (4 heads)
          ↓ (N, 64)
        Dropout
          ↓
        Multi-Head GAT Layer 2 (4 heads)
          ↓ (N, 32)
        Output
    
    【參數】：
        input_dim: 輸入維度（39）
        hidden_dim: 隱藏層維度（64）
        output_dim: 輸出維度（32）
        num_heads: 注意力頭數量（4）
        edge_dim: 邊特徵維度（3）
        dropout: Dropout比例（0.3）
        num_layers: GAT層數（2）
    """
    
    def __init__(self, input_dim=39, hidden_dim=64, output_dim=32,
                 num_heads=4, edge_dim=3, dropout=0.3, num_layers=2):
        """
        【構造函數】：構建完整的GAT網路
        """
        super(GATWithEdgeFeatures, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # ========================================
        # 構建多層GAT
        # ========================================
        self.layers = nn.ModuleList()
        
        # 第一層：input_dim → hidden_dim
        self.layers.append(
            MultiHeadGATLayer(
                input_dim=input_dim,
                output_dim=hidden_dim,
                num_heads=num_heads,
                edge_dim=edge_dim,
                dropout=dropout,
                concat=True  # 拼接多頭
            )
        )
        
        # 中間層（如果有）
        for _ in range(num_layers - 2):
            self.layers.append(
                MultiHeadGATLayer(
                    input_dim=hidden_dim,
                    output_dim=hidden_dim,
                    num_heads=num_heads,
                    edge_dim=edge_dim,
                    dropout=dropout,
                    concat=True
                )
            )
        
        # 最後一層：hidden_dim → output_dim
        if num_layers > 1:
            self.layers.append(
                MultiHeadGATLayer(
                    input_dim=hidden_dim,
                    output_dim=output_dim,
                    num_heads=num_heads,
                    edge_dim=edge_dim,
                    dropout=dropout,
                    concat=False  # 平均多頭（最後一層）
                )
            )
        
        print(f"✓ GAT模型構建完成")
        print(f"  - 層數: {num_layers}")
        print(f"  - 注意力頭數: {num_heads}")
        print(f"  - 架構: {input_dim} → {hidden_dim} → {output_dim}")
    
    
    def forward(self, x, adj, edge_feat=None):
        """
        【前向傳播】
        
        【輸入】：
            x: (N, input_dim) - 節點特徵
            adj: (N, N) - 鄰接矩陣
            edge_feat: (N, N, edge_dim) - 邊特徵
        
        【輸出】：
            out: (N, output_dim) - 新的節點embeddings
        """
        # 確保輸入是tensor
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x)
        if not isinstance(adj, torch.Tensor):
            adj = torch.FloatTensor(adj)
        if edge_feat is not None and not isinstance(edge_feat, torch.Tensor):
            edge_feat = torch.FloatTensor(edge_feat)
        
        # 逐層傳播
        for layer in self.layers:
            x = layer(x, adj, edge_feat)
        
        return x


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：驗證GAT模型是否正確工作
    
    【運行】：python models/gat_model.py
    """
    print("=" * 60)
    print("測試GAT模型")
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
    # 2. 創建假數據（模擬20個客戶端）
    # ========================================
    print("\n1. 創建假數據...")
    
    N = 20  # 節點數
    input_dim = 39  # 輸入特徵維度
    edge_dim = 3    # 邊特徵維度
    
    # 節點特徵
    node_features = torch.randn(N, input_dim)
    print(f"   ✓ 節點特徵: {node_features.shape}")
    
    # 鄰接矩陣（隨機生成一個稀疏圖）
    adj = torch.zeros(N, N)
    # 每個節點連接到8個隨機鄰居
    for i in range(N):
        neighbors = np.random.choice(N, 8, replace=False)
        adj[i, neighbors] = 1
    # 對稱化
    adj = torch.maximum(adj, adj.T)
    # 添加自環
    adj.fill_diagonal_(1)
    print(f"   ✓ 鄰接矩陣: {adj.shape}, 邊數: {(adj.sum() - N) // 2:.0f}")
    
    # 邊特徵
    edge_features = torch.randn(N, N, edge_dim)
    print(f"   ✓ 邊特徵: {edge_features.shape}")
    
    # ========================================
    # 3. 測試單層GAT
    # ========================================
    print("\n2. 測試單層GAT...")
    
    gat_layer = GATLayer(
        input_dim=input_dim,
        output_dim=16,
        edge_dim=edge_dim
    )
    
    out_single = gat_layer(node_features, adj, edge_features)
    print(f"   ✓ 單層GAT輸出: {out_single.shape}")
    assert out_single.shape == (N, 16), "輸出維度錯誤"
    
    # ========================================
    # 4. 測試多頭GAT層
    # ========================================
    print("\n3. 測試多頭GAT層...")
    
    multi_head_layer = MultiHeadGATLayer(
        input_dim=input_dim,
        output_dim=64,
        num_heads=4,
        edge_dim=edge_dim
    )
    
    out_multi = multi_head_layer(node_features, adj, edge_features)
    print(f"   ✓ 多頭GAT輸出: {out_multi.shape}")
    assert out_multi.shape == (N, 64), "輸出維度錯誤"
    
    # ========================================
    # 5. 測試完整GAT模型
    # ========================================
    print("\n4. 測試完整GAT模型...")
    
    model = GATWithEdgeFeatures(
        input_dim=cfg.GAT_INPUT_DIM,
        hidden_dim=cfg.GAT_HIDDEN_DIM,
        output_dim=cfg.GAT_OUTPUT_DIM,
        num_heads=cfg.GAT_NUM_HEADS,
        edge_dim=cfg.EDGE_FEATURE_DIM,
        dropout=cfg.GAT_DROPOUT,
        num_layers=cfg.GAT_NUM_LAYERS
    )
    
    # 前向傳播
    output = model(node_features, adj, edge_features)
    print(f"\n   ✓ 完整模型輸出: {output.shape}")
    
    # ========================================
    # 6. 檢查輸出
    # ========================================
    print("\n5. 檢查輸出...")
    
    checks = [
        (output.shape == (N, cfg.GAT_OUTPUT_DIM), 
         f"輸出維度應為({N}, {cfg.GAT_OUTPUT_DIM})"),
        (not torch.isnan(output).any(), "輸出不應包含NaN"),
        (not torch.isinf(output).any(), "輸出不應包含Inf"),
        (output.requires_grad, "輸出應可微分（require_grad=True）"),
    ]
    
    all_pass = True
    for check, msg in checks:
        if check:
            print(f"   ✓ {msg}")
        else:
            print(f"   ✗ {msg}")
            all_pass = False
    
    # ========================================
    # 7. 測試反向傳播
    # ========================================
    print("\n6. 測試反向傳播...")
    
    # 創建一個假的loss
    loss = output.sum()
    loss.backward()
    
    # 檢查梯度是否計算
    has_grad = any(p.grad is not None for p in model.parameters())
    print(f"   {'✓' if has_grad else '✗'} 梯度已計算")
    
    # ========================================
    # 8. 測試不同輸入維度
    # ========================================
    print("\n7. 測試batch處理...")
    
    # 測試是否能處理不同大小的圖
    for test_n in [10, 20, 30]:
        test_x = torch.randn(test_n, input_dim)
        test_adj = torch.eye(test_n)  # 簡單測試：只有自環
        test_edge = torch.randn(test_n, test_n, edge_dim)
        
        test_out = model(test_x, test_adj, test_edge)
        success = test_out.shape == (test_n, cfg.GAT_OUTPUT_DIM)
        print(f"   {'✓' if success else '✗'} N={test_n}: 輸出shape {test_out.shape}")
    
    # ========================================
    # 總結
    # ========================================
    print("\n" + "=" * 60)
    if all_pass and has_grad:
        print("✓✓✓ 所有測試通過！GAT模型正常運作")
        print("\n模型參數統計：")
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  - 總參數量: {total_params:,}")
        print(f"  - 可訓練參數: {trainable_params:,}")
    else:
        print("⚠️⚠️⚠️ 部分測試失敗，請檢查")
    print("=" * 60)