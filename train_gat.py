"""
=================================================================
GAT訓練腳本
=================================================================
【功能】：訓練GAT模型並進行聚類

【流程】：
    1. 載入embeddings、鄰接矩陣、邊特徵
    2. 訓練GAT模型
    3. 用K-means聚類
    4. 評估聚類質量
    5. 保存結果

【使用方式】：
    from train_gat import train_gat_model
    cluster_labels = train_gat_model(embeddings, adj, edge_feat, config)
=================================================================
"""

import torch
import torch.optim as optim
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from tqdm import tqdm

from models.gat_model import GATWithEdgeFeatures
from losses.contrastive_loss import ContrastiveLoss, compute_contrastive_accuracy


def train_gat_model(embeddings, adjacency, edge_features, config, 
                    proxy_features=None, verbose=True):
    """
    【主函數】：訓練GAT模型
    
    【輸入】：
        embeddings: numpy array (N, 39) - 初始節點特徵
        adjacency: numpy array (N, N) - 鄰接矩陣
        edge_features: numpy array (N, N, 3) - 邊特徵
        config: 配置對象
        proxy_features: numpy array (N, 23) - Proxy特徵（可選）
        verbose: 是否打印詳細訊息
    
    【輸出】：
        cluster_labels: numpy array (N,) - 聚類標籤
        gat_embeddings: numpy array (N, 32) - GAT輸出的embeddings
        model: 訓練好的GAT模型
    """
    device = config.DEVICE
    
    if verbose:
        print("\n" + "="*60)
        print("開始訓練GAT模型")
        print("="*60)
    
    # ========================================
    # Step 1: 準備數據
    # ========================================
    if verbose:
        print("\n1. 準備數據...")
    
    # 轉為tensor並移到設備
    x = torch.FloatTensor(embeddings).to(device)
    adj = torch.FloatTensor(adjacency).to(device)
    edge_feat = torch.FloatTensor(edge_features).to(device)
    
    if proxy_features is not None:
        proxy_feat = torch.FloatTensor(proxy_features).to(device)
    else:
        proxy_feat = None
    
    if verbose:
        print(f"   ✓ 節點特徵: {x.shape}")
        print(f"   ✓ 鄰接矩陣: {adj.shape}")
        print(f"   ✓ 邊特徵: {edge_feat.shape}")
        print(f"   ✓ 設備: {device}")
    
    # ========================================
    # Step 2: 創建模型和優化器
    # ========================================
    if verbose:
        print("\n2. 創建模型...")
    
    model = GATWithEdgeFeatures(
        input_dim=config.GAT_INPUT_DIM,
        hidden_dim=config.GAT_HIDDEN_DIM,
        output_dim=config.GAT_OUTPUT_DIM,
        num_heads=config.GAT_NUM_HEADS,
        edge_dim=config.EDGE_FEATURE_DIM,
        dropout=config.GAT_DROPOUT,
        num_layers=config.GAT_NUM_LAYERS
    ).to(device)
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.GAT_LR,
        weight_decay=config.GAT_WEIGHT_DECAY
    )
    
    loss_fn = ContrastiveLoss(config)
    
    if verbose:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"   ✓ 模型參數量: {total_params:,}")
    
    # ========================================
    # Step 3: 訓練循環
    # ========================================
    if verbose:
        print(f"\n3. 訓練模型（{config.GAT_EPOCHS} epochs）...")
    
    model.train()
    
    # 記錄訓練歷史
    history = {
        'loss': [],
        'structural': [],
        'semantic': [],
        'accuracy': []
    }
    
    # 使用tqdm進度條
    pbar = tqdm(range(config.GAT_EPOCHS), desc="Training") if verbose else range(config.GAT_EPOCHS)
    
    for epoch in pbar:
        # 前向傳播
        gat_output = model(x, adj, edge_feat)
        
        # 計算損失
        # 注意：第一輪訓練沒有fl_accuracies和cluster_labels
        total_loss, loss_dict = loss_fn(
            embeddings=gat_output,
            adjacency=adj,
            proxy_features=proxy_feat,
            fl_accuracies=None,  # 第一輪沒有
            cluster_labels=None  # 第一輪沒有
        )
        
        # 反向傳播
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # 計算對比學習準確率（每10個epoch）
        if epoch % 10 == 0:
            with torch.no_grad():
                acc = compute_contrastive_accuracy(gat_output, adj, k=5)
                history['accuracy'].append(acc)
        
        # 記錄損失
        history['loss'].append(loss_dict['total'])
        history['structural'].append(loss_dict['structural'])
        history['semantic'].append(loss_dict['semantic'])
        
        # 更新進度條
        if verbose and isinstance(pbar, tqdm):
            pbar.set_postfix({
                'loss': f"{loss_dict['total']:.4f}",
                'acc': f"{history['accuracy'][-1] if history['accuracy'] else 0:.4f}"
            })
    
    if verbose:
        print(f"\n   ✓ 訓練完成")
        print(f"   - 最終Loss: {history['loss'][-1]:.4f}")
        print(f"   - 最終準確率: {history['accuracy'][-1]:.4f}")
    
    # ========================================
    # Step 4: 獲取最終embeddings
    # ========================================
    if verbose:
        print("\n4. 獲取GAT輸出...")
    
    model.eval()
    with torch.no_grad():
        gat_embeddings = model(x, adj, edge_feat)
        gat_embeddings = gat_embeddings.cpu().numpy()
    
    if verbose:
        print(f"   ✓ GAT embeddings: {gat_embeddings.shape}")
    
    # ========================================
    # Step 5: K-means聚類
    # ========================================
    if verbose:
        print(f"\n5. K-means聚類（K={config.NUM_CLUSTERS}）...")
    
    kmeans = KMeans(
        n_clusters=config.NUM_CLUSTERS,
        n_init=config.KMEANS_N_INIT,
        max_iter=config.KMEANS_MAX_ITER,
        random_state=config.SEED
    )
    
    cluster_labels = kmeans.fit_predict(gat_embeddings)
    
    if verbose:
        print(f"   ✓ 聚類完成")
        
        # 顯示每個cluster的大小
        unique, counts = np.unique(cluster_labels, return_counts=True)
        print(f"\n   Cluster分佈:")
        for cluster_id, count in zip(unique, counts):
            print(f"   - Cluster {cluster_id}: {count} 個客戶端")
    
    # ========================================
    # Step 6: 評估聚類質量
    # ========================================
    if verbose:
        print(f"\n6. 評估聚類質量...")
    
    try:
        silhouette = silhouette_score(gat_embeddings, cluster_labels)
        if verbose:
            print(f"   ✓ Silhouette Score: {silhouette:.4f}")
            print(f"   （範圍[-1,1]，越高越好，>0.5為好）")
    except:
        silhouette = 0.0
        if verbose:
            print(f"   ⚠️  無法計算Silhouette Score（可能cluster太少）")
    
    # ========================================
    # 返回結果
    # ========================================
    if verbose:
        print("\n" + "="*60)
        print("✓ GAT訓練完成！")
        print("="*60)
    
    return cluster_labels, gat_embeddings, model, history


def save_clustering_results(cluster_labels, gat_embeddings, save_dir='results'):
    """
    【功能】：保存聚類結果
    
    【輸入】：
        cluster_labels: numpy array (N,)
        gat_embeddings: numpy array (N, D)
        save_dir: 保存目錄
    """
    import os
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存聚類標籤
    np.save(os.path.join(save_dir, 'cluster_labels.npy'), cluster_labels)
    print(f"✓ 聚類標籤已保存至 {save_dir}/cluster_labels.npy")
    
    # 保存embeddings
    np.save(os.path.join(save_dir, 'gat_embeddings.npy'), gat_embeddings)
    print(f"✓ GAT embeddings已保存至 {save_dir}/gat_embeddings.npy")


def visualize_clustering(gat_embeddings, cluster_labels, save_path='clustering_result.png'):
    """
    【功能】：可視化聚類結果（2D投影）
    
    【輸入】：
        gat_embeddings: (N, D)
        cluster_labels: (N,)
        save_path: 保存路徑
    """
    try:
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
        
        # PCA降維到2D
        if gat_embeddings.shape[1] > 2:
            pca = PCA(n_components=2)
            embeddings_2d = pca.fit_transform(gat_embeddings)
        else:
            embeddings_2d = gat_embeddings
        
        # 繪圖
        plt.figure(figsize=(10, 8))
        
        # 為每個cluster使用不同顏色
        unique_labels = np.unique(cluster_labels)
        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
        
        for cluster_id, color in zip(unique_labels, colors):
            mask = cluster_labels == cluster_id
            plt.scatter(
                embeddings_2d[mask, 0],
                embeddings_2d[mask, 1],
                c=[color],
                label=f'Cluster {cluster_id}',
                s=100,
                alpha=0.7,
                edgecolors='black'
            )
            
            # 標註節點編號
            for i, (x, y) in enumerate(embeddings_2d[mask]):
                node_id = np.where(mask)[0][i]
                plt.annotate(
                    str(node_id),
                    (x, y),
                    fontsize=8,
                    ha='center',
                    va='center'
                )
        
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.title('GAT Clustering Result (2D Projection)')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 聚類可視化已保存至 {save_path}")
        plt.close()
        
    except ImportError as e:
        print(f"⚠️  無法可視化：缺少套件 {e}")
    except Exception as e:
        print(f"⚠️  可視化失敗：{e}")


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：完整測試GAT訓練流程
    
    【運行】：python train_gat.py
    """
    print("="*60)
    print("測試GAT訓練流程")
    print("="*60)
    
    # ========================================
    # 1. 導入配置
    # ========================================
    from configs.config import Config
    
    cfg = Config()
    cfg.set_seed()
    
    # ========================================
    # 2. 創建假數據
    # ========================================
    print("\n1. 創建假數據...")
    
    N = 20  # 客戶端數
    
    # 節點特徵（39維）
    embeddings = np.random.randn(N, 39)
    
    # 鄰接矩陣（K-NN圖）
    adjacency = np.zeros((N, N))
    for i in range(N):
        neighbors = np.random.choice(N, 8, replace=False)
        adjacency[i, neighbors] = 1
    adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 1)
    
    # 邊特徵
    edge_features = np.random.randn(N, N, 3)
    
    # Proxy特徵
    proxy_features = np.random.randn(N, 23)
    
    print(f"   ✓ 數據準備完成")
    
    # ========================================
    # 3. 訓練GAT
    # ========================================
    print("\n2. 訓練GAT...")
    
    cluster_labels, gat_embeddings, model, history = train_gat_model(
        embeddings=embeddings,
        adjacency=adjacency,
        edge_features=edge_features,
        config=cfg,
        proxy_features=proxy_features,
        verbose=True
    )
    
    # ========================================
    # 4. 檢查結果
    # ========================================
    print("\n3. 檢查結果...")
    
    checks = [
        (cluster_labels.shape == (N,), f"聚類標籤shape應為({N},)"),
        (gat_embeddings.shape == (N, cfg.GAT_OUTPUT_DIM), 
         f"GAT embeddings shape應為({N}, {cfg.GAT_OUTPUT_DIM})"),
        (len(np.unique(cluster_labels)) == cfg.NUM_CLUSTERS, 
         f"應該有{cfg.NUM_CLUSTERS}個clusters"),
        (len(history['loss']) == cfg.GAT_EPOCHS, 
         f"應該有{cfg.GAT_EPOCHS}個loss記錄"),
    ]
    
    all_pass = True
    for check, msg in checks:
        if check:
            print(f"   ✓ {msg}")
        else:
            print(f"   ✗ {msg}")
            all_pass = False
    
    # ========================================
    # 5. 保存結果（可選）
    # ========================================
    print("\n4. 保存結果...")
    save_clustering_results(cluster_labels, gat_embeddings, save_dir='test_results')
    
    # ========================================
    # 6. 可視化（可選）
    # ========================================
    print("\n5. 可視化...")
    visualize_clustering(gat_embeddings, cluster_labels, save_path='test_clustering.png')
    
    
    # ========================================
    # 總結
    # ========================================
    print("\n" + "="*60)
    if all_pass:
        print("✓✓✓ GAT訓練流程測試通過！")
    else:
        print("⚠️⚠️⚠️ 部分測試失敗")
    print("="*60)