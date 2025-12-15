"""
=================================================================
GAT-HierFL 完整系統（支援多種分群方法）
=================================================================
【支援的分群方法】：
    --clustering gat    : GAT + K-means（你的方法）
    --clustering random : 隨機分群（基線）
    --clustering kmeans : 直接在 embedding 上 K-means

【使用範例】：
    # GAT 分群
    python main_hfl.py --clustering gat --exp_name gat_exp
    
    # 隨機分群
    python main_hfl.py --clustering random --exp_name random_baseline

【運行】：python main_hfl.py --help
=================================================================
"""

import torch
import torch.nn as nn
import numpy as np
import os
import copy
from tqdm import tqdm
import time
from datetime import timedelta
from sklearn.cluster import KMeans

# 導入federated模組
from federated import Client, Edge, Cloud

# 導入配置和GAT相關模組
from configs.config import Config, parse_args
from embedding.extractor import EmbeddingExtractor
from embedding.graph_builder_edge import GraphBuilder_edge_features
from train_gat import train_gat_model, save_clustering_results


# ============================================================
# 數據載入（使用Dirichlet分配）
# ============================================================
def load_and_split_cifar10(config):
    """載入CIFAR-10並使用Dirichlet分佈分配給客戶端（Non-IID）"""
    import torchvision
    import torchvision.transforms as transforms
    from torch.utils.data import DataLoader, Subset
    
    print("\n" + "="*60)
    print("載入和分配CIFAR-10數據")
    print("="*60)
    
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )
    
    print(f"✓ CIFAR-10載入完成")
    print(f"  - 訓練集: {len(trainset)} 張")
    print(f"  - 測試集: {len(testset)} 張")
    
    alpha = config.DIRICHLET_ALPHA
    print(f"\n使用Dirichlet分佈分配（Alpha={alpha}）...")
    
    train_labels = np.array(trainset.targets)
    n_classes = 10
    n_clients = config.NUM_CLIENTS
    
    client_indices = [[] for _ in range(n_clients)]
    
    for k in range(n_classes):
        idx_k = np.where(train_labels == k)[0]
        np.random.shuffle(idx_k)
        
        proportions = np.random.dirichlet(np.repeat(alpha, n_clients))
        proportions = np.array([p * len(idx_k) for p in proportions])
        proportions = proportions / proportions.sum()
        split_idx = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        
        idx_batch_split = np.split(idx_k, split_idx)
        
        for i in range(n_clients):
            client_indices[i] += idx_batch_split[i].tolist()
    
    train_loaders = []
    test_loaders = []
    client_classes_info = []
    
    for client_id, indices in enumerate(client_indices):
        indices = np.array(indices)
        np.random.shuffle(indices)
        
        client_labels = train_labels[indices]
        unique, counts = np.unique(client_labels, return_counts=True)
        
        if len(unique) >= 3:
            top3_indices = np.argsort(counts)[-3:][::-1]
            top3_classes = unique[top3_indices]
            top3_counts = counts[top3_indices]
        else:
            top3_classes = unique
            top3_counts = counts
        
        dist_str = ", ".join([f"類{c}({n}張)" for c, n in zip(top3_classes, top3_counts)])
        client_classes_info.append(unique.tolist())
        
        print(f"  ✓ 客戶端{client_id}: {len(indices)}樣本 | 主導: {dist_str}")
        
        subset = Subset(trainset, indices)
        loader = DataLoader(subset, batch_size=config.BATCH_SIZE, shuffle=True)
        train_loaders.append(loader)
        
        test_indices = []
        for cls in unique:
            cls_test_indices = np.where(np.array(testset.targets) == cls)[0]
            num_samples = min(100, len(cls_test_indices))
            selected = np.random.choice(cls_test_indices, num_samples, replace=False)
            test_indices.extend(selected)
        
        test_subset = Subset(testset, test_indices)
        test_loader = DataLoader(test_subset, batch_size=config.BATCH_SIZE, shuffle=False)
        test_loaders.append(test_loader)
    
    global_test_loader = DataLoader(testset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    print(f"\n✓ 數據分配完成")
    
    return train_loaders, test_loaders, global_test_loader, client_classes_info


# ============================================================
# CNN模型
# ============================================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ============================================================
# 客戶端選擇
# ============================================================
def select_clients(edge_cids, frac):
    num_selected = max(int(len(edge_cids) * frac), 1)
    selected_cids = np.random.choice(edge_cids, num_selected, replace=False).tolist()
    return selected_cids


# ============================================================
# 本地預訓練
# ============================================================
def local_pretrain(clients, config, num_epochs=20):
    """每個 Client 獨立訓練，不聚合"""
    print(f"\n每個 Client 獨立訓練 {num_epochs} epochs...")
    
    accuracies = []
    for client in tqdm(clients, desc="本地預訓練"):
        client.local_update(num_epochs=num_epochs)
        correct, total = client.test_model()
        acc = 100.0 * correct / total if total > 0 else 0
        accuracies.append(acc)
    
    print(f"\n✓ 本地預訓練完成！")
    print(f"  - 平均本地準確率: {np.mean(accuracies):.2f}%")
    print(f"  - 標準差: {np.std(accuracies):.2f}%")
    
    return accuracies


# ============================================================
# ✅ 新增：分群函數（支援多種方法）
# ============================================================
def perform_clustering(clients, config, initial_model_state, global_test_loader):
    """
    【分群函數】：根據 config.CLUSTERING_METHOD 執行不同的分群方法
    
    【支援方法】：
        - 'gat': GAT + K-means（你的方法）
        - 'random': 隨機分群
        - 'kmeans': 直接 K-means
    
    【返回】：
        cluster_labels: np.array - 每個 client 的 cluster 標籤
        clustering_info: dict - 分群相關資訊
    """
    method = config.CLUSTERING_METHOD
    num_clients = config.NUM_CLIENTS
    num_clusters = config.NUM_CLUSTERS
    
    clustering_info = {
        'method': method,
        'embeddings': None,
        'gat_embeddings': None,
        'silhouette_score': None
    }
    
    print(f"\n【分群方法】: {method.upper()}")
    
    # ========================================
    # 方法 1: 隨機分群（基線）
    # ========================================
    if method == 'random':
        print("執行隨機分群...")
        
        # 隨機打亂後平均分配
        client_ids = np.arange(num_clients)
        np.random.shuffle(client_ids)
        
        cluster_labels = np.zeros(num_clients, dtype=int)
        clients_per_cluster = num_clients // num_clusters
        
        for i, cid in enumerate(client_ids):
            cluster_labels[cid] = min(i // clients_per_cluster, num_clusters - 1)
        
        print(f"✓ 隨機分群完成")
        
    # ========================================
    # 方法 2: 直接 K-means（在 embedding 上）
    # ========================================
    elif method == 'kmeans':
        print("執行直接 K-means 分群...")
        
        # 提取 embeddings
        embeddings = extract_embeddings(clients, config, initial_model_state, global_test_loader)
        clustering_info['embeddings'] = embeddings
        
        # K-means
        kmeans = KMeans(
            n_clusters=num_clusters,
            n_init=config.KMEANS_N_INIT,
            max_iter=config.KMEANS_MAX_ITER,
            random_state=config.SEED
        )
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # 計算 Silhouette Score
        from sklearn.metrics import silhouette_score
        sil_score = silhouette_score(embeddings, cluster_labels)
        clustering_info['silhouette_score'] = sil_score
        
        print(f"✓ K-means 分群完成")
        print(f"  - Silhouette Score: {sil_score:.4f}")
        
    # ========================================
    # 方法 3: GAT + K-means（你的方法）
    # ========================================
    elif method == 'gat':
        print("執行 GAT + K-means 分群...")
        
        # 提取 embeddings
        embeddings = extract_embeddings(clients, config, initial_model_state, global_test_loader)
        clustering_info['embeddings'] = embeddings
        proxy_features = embeddings[:, 16:]
        
        # 構建圖
        print("\n構建K-NN圖...")
        graph_builder = GraphBuilder_edge_features(config, seed=config.SEED)
        adjacency, edge_features = graph_builder.build_graph(num_nodes=num_clients)
        
        # 訓練 GAT
        print("\n訓練GAT...")
        cluster_labels, gat_embeddings, gat_model, gat_history = train_gat_model(
            embeddings=embeddings,
            adjacency=adjacency,
            edge_features=edge_features,
            config=config,
            proxy_features=proxy_features,
            verbose=True
        )
        
        clustering_info['gat_embeddings'] = gat_embeddings
        
        # 計算 Silhouette Score
        from sklearn.metrics import silhouette_score
        sil_score = silhouette_score(gat_embeddings, cluster_labels)
        clustering_info['silhouette_score'] = sil_score
        
        print(f"✓ GAT + K-means 分群完成")
        print(f"  - Silhouette Score: {sil_score:.4f}")
        
        # 保存 GAT 相關結果
        os.makedirs(config.SAVE_DIR, exist_ok=True)
        np.save(f'{config.SAVE_DIR}/{config.EXP_NAME}_adjacency.npy', adjacency)
        np.save(f'{config.SAVE_DIR}/{config.EXP_NAME}_edge_features.npy', edge_features)
        np.save(f'{config.SAVE_DIR}/{config.EXP_NAME}_gat_embeddings.npy', gat_embeddings)
    
    else:
        raise ValueError(f"未知的分群方法: {method}")
    
    # 顯示分群結果
    print(f"\n分群結果:")
    for cluster_id in range(num_clusters):
        client_ids = np.where(cluster_labels == cluster_id)[0]
        print(f"  Cluster {cluster_id}: {len(client_ids)}個客戶端 - {client_ids.tolist()}")
    
    return cluster_labels, clustering_info


def extract_embeddings(clients, config, initial_model_state, global_test_loader):
    """提取所有客戶端的 embeddings"""
    print("\n提取所有客戶端的 embeddings...")
    
    global_model = SimpleCNN().to(config.DEVICE)
    global_model.load_state_dict(initial_model_state)
    
    extractor = EmbeddingExtractor(
        config=config,
        global_model=global_model,
        public_test_loader=global_test_loader,
        device=config.DEVICE
    )
    
    embeddings_list = []
    for client in clients:
        embedding = extractor.extract(
            client_model=client.model,
            client_test_loader=None,
            num_samples=len(client.train_loader.dataset)
        )
        embeddings_list.append(embedding)
    
    embeddings = np.stack(embeddings_list)
    print(f"✓ Embeddings提取完成：{embeddings.shape}")
    
    return embeddings


# ============================================================
# HFL訓練函數
# ============================================================
def train_hfl(clients, edges, cloud, config, num_rounds, desc="HFL訓練"):
    """HFL訓練"""
    print(f"\n開始{desc}（{num_rounds}輪）...")
    print(f"  τ₁（本地epochs）: {config.LOCAL_EPOCHS}")
    print(f"  τ₂（Edge聚合）: {config.NUM_EDGE_AGGREGATION}")
    
    # 分發初始模型
    print(f"初始化：分發全局模型...")
    for edge in edges:
        cloud.send_to_edge(edge)
        for cid in edge.cids:
            edge.send_to_client(clients[cid])
            clients[cid].sync_with_edgeserver()
    print(f"✓ 初始模型分發完成")
    
    history = {'round': [], 'accuracy': [], 'round_time': []}
    
    for comm_round in tqdm(range(num_rounds), desc=desc):
        round_start = time.time()
        
        cloud.refresh_cloudserver()
        selected_clients_per_edge = {}
        
        for edge in edges:
            edge.refresh_edgeserver()
            selected_cids = select_clients(edge.cids, config.FRAC)
            selected_clients_per_edge[edge.id] = selected_cids
            for cid in selected_cids:
                edge.client_register(clients[cid])
        
        for edge_agg in range(config.NUM_EDGE_AGGREGATION):
            for edge in edges:
                selected_cids = selected_clients_per_edge[edge.id]
                
                for cid in selected_cids:
                    edge.send_to_client(clients[cid])
                    clients[cid].sync_with_edgeserver()
                
                for cid in selected_cids:
                    clients[cid].local_update(num_epochs=config.LOCAL_EPOCHS)
                
                for cid in selected_cids:
                    clients[cid].send_to_edgeserver(edge)
                
                edge.aggregate(config)
        
        for edge in edges:
            cloud.edge_register(edge)
        for edge in edges:
            edge.send_to_cloudserver(cloud)
        cloud.aggregate(config)
        for edge in edges:
            cloud.send_to_edge(edge)
        
        avg_acc = evaluate_global_model(cloud, clients, config)
        
        history['round'].append(comm_round + 1)
        history['accuracy'].append(avg_acc)
        
        if (comm_round + 1) % 5 == 0 or comm_round == 0:
            print(f"  Round {comm_round + 1}/{num_rounds}: 準確率 = {avg_acc:.2f}%")

        round_time = time.time() - round_start
        history['round_time'].append(round_time)
        
        if (comm_round + 1) % 10 == 0:
            avg_time = np.mean(history['round_time'])
            remaining = (num_rounds - comm_round - 1) * avg_time
            print(f"  預估剩餘時間: {str(timedelta(seconds=int(remaining)))}")
    
    return history


def evaluate_global_model(cloud, clients, config):
    """評估全局模型"""
    test_model = SimpleCNN().to(config.DEVICE)
    test_model.load_state_dict(cloud.shared_state_dict)
    test_model.eval()
    
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for client in clients:
            for data, labels in client.test_loader:
                data = data.to(config.DEVICE)
                labels = labels.to(config.DEVICE)
                outputs = test_model(data)
                _, predicted = torch.max(outputs, 1)
                total_samples += labels.size(0)
                total_correct += (predicted == labels).sum().item()
    
    return 100.0 * total_correct / total_samples if total_samples > 0 else 0.0


# ============================================================
# 主函數
# ============================================================
def main():
    """主函數"""
    total_start = time.time()
    print(f"🕐 訓練開始時間: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    print("\n" + "="*70)
    print(" "*10 + "GAT-HierFL（支援多種分群方法）")
    print("="*70)
    
    # ========================================
    # Phase 0: 初始化
    # ========================================
    print("\n" + "="*60)
    print("Phase 0: 初始化")
    print("="*60)
    
    args = parse_args()
    config = Config(args)
    config.set_seed()
    config.save_config()
    
    print(config)
    
    LOCAL_PRETRAIN_EPOCHS = config.LOCAL_PRETRAIN_EPOCHS
    
    # 載入數據
    train_loaders, test_loaders, global_test_loader, client_classes = load_and_split_cifar10(config)
    
    # 創建模型
    print(f"\n創建CNN模型...")
    model = SimpleCNN().to(config.DEVICE)
    initial_model_state = copy.deepcopy(model.state_dict())
    print(f"✓ CNN模型創建完成，初始模型已保存")
    
    # 創建客戶端
    print(f"\n創建{config.NUM_CLIENTS}個客戶端...")
    clients = []
    for i in range(config.NUM_CLIENTS):
        client = Client(
            id=i,
            train_loader=train_loaders[i],
            test_loader=test_loaders[i],
            model=model,
            config=config,
            device=config.DEVICE
        )
        clients.append(client)
    print(f"✓ 客戶端創建完成")
    
    # 創建 Edge Servers
    print(f"\n創建{config.NUM_EDGES}個Edge Servers...")
    edges = []
    clients_per_edge = config.NUM_CLIENTS // config.NUM_EDGES
    
    for i in range(config.NUM_EDGES):
        start_idx = i * clients_per_edge
        if i == config.NUM_EDGES - 1:
            cids = list(range(start_idx, config.NUM_CLIENTS))
        else:
            cids = list(range(start_idx, start_idx + clients_per_edge))
        
        edge = Edge(id=i, cids=cids, shared_layers=model)
        edges.append(edge)
        print(f"  Edge {i}: 管理客戶端 {cids}")
    print(f"✓ Edge Servers創建完成")
    
    # 創建 Cloud Server
    print(f"\n創建Cloud Server...")
    cloud = Cloud(shared_layers=model)
    print(f"✓ Cloud Server創建完成")
    
    # ========================================
    # Phase 1: 本地預訓練
    # ========================================
    print("\n" + "="*60)
    print("Phase 1: 本地預訓練")
    print("="*60)
    
    phase1_start = time.time()
    
    # 分發初始模型
    print(f"\n分發初始模型到所有客戶端...")
    for client in clients:
        client.model.load_state_dict(initial_model_state)
    print(f"✓ 初始模型分發完成")
    
    # 本地預訓練
    pretrain_accuracies = local_pretrain(clients, config, num_epochs=LOCAL_PRETRAIN_EPOCHS)
    
    phase1_time = time.time() - phase1_start
    print(f"\n⏱️  Phase 1 耗時: {str(timedelta(seconds=int(phase1_time)))}")
    
    # ========================================
    # Phase 2: 分群（根據 config.CLUSTERING_METHOD）
    # ========================================
    print("\n" + "="*60)
    print(f"Phase 2: 分群（方法: {config.CLUSTERING_METHOD.upper()}）")
    print("="*60)
    
    phase2_start = time.time()
    
    # ✅ 執行分群
    cluster_labels, clustering_info = perform_clustering(
        clients=clients,
        config=config,
        initial_model_state=initial_model_state,
        global_test_loader=global_test_loader
    )
    
    # 更新 Edge 的客戶端分配
    print(f"\n重新分配客戶端到Edges...")
    for cluster_id in range(config.NUM_CLUSTERS):
        new_cids = np.where(cluster_labels == cluster_id)[0].tolist()
        old_cids = edges[cluster_id].cids
        edges[cluster_id].cids = new_cids
        edges[cluster_id].refresh_edgeserver()
        
        changes = len(set(new_cids) ^ set(old_cids))
        if changes > 0:
            print(f"  Edge {cluster_id}: {old_cids} → {new_cids}")
    
    print(f"✓ 重新分配完成")
    
    # 保存分群結果
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    np.save(f'{config.SAVE_DIR}/{config.EXP_NAME}_cluster_labels.npy', cluster_labels)
    np.save(f'{config.SAVE_DIR}/{config.EXP_NAME}_pretrain_acc.npy', pretrain_accuracies)
    if clustering_info['embeddings'] is not None:
        np.save(f'{config.SAVE_DIR}/{config.EXP_NAME}_embeddings.npy', clustering_info['embeddings'])
    
    phase2_time = time.time() - phase2_start
    print(f"\n⏱️  Phase 2 耗時: {str(timedelta(seconds=int(phase2_time)))}")

    # ========================================
    # Phase 3: 正式HFL訓練
    # ========================================
    print("\n" + "="*60)
    print("Phase 3: 正式HFL訓練")
    print("="*60)
    
    phase3_start = time.time()
    
    # 重置所有模型為初始狀態
    print(f"\n重置所有模型為初始狀態...")
    for client in clients:
        client.model.load_state_dict(initial_model_state)
    for edge in edges:
        edge.shared_state_dict = copy.deepcopy(initial_model_state)
    cloud.shared_state_dict = copy.deepcopy(initial_model_state)
    print(f"✓ 模型重置完成")
    
    # HFL訓練
    phase3_history = train_hfl(
        clients=clients,
        edges=edges,
        cloud=cloud,
        config=config,
        num_rounds=config.HFL_TOTAL_ROUNDS,
        desc=f"Phase 3: HFL ({config.CLUSTERING_METHOD})"
    )
    
    phase3_time = time.time() - phase3_start
    print(f"\n✓ Phase 3完成！最終準確率: {phase3_history['accuracy'][-1]:.2f}%")
    print(f"⏱️  Phase 3 耗時: {str(timedelta(seconds=int(phase3_time)))}")

    # ========================================
    # 總結
    # ========================================
    total_time = time.time() - total_start
    
    print("\n" + "="*70)
    print(" "*10 + "✓✓✓ 實驗完成！✓✓✓")
    print("="*70)
    
    print(f"\n【實驗設定】")
    print(f"  - 分群方法: {config.CLUSTERING_METHOD}")
    print(f"  - 實驗名稱: {config.EXP_NAME}")
    
    print(f"\n【最終結果】")
    print(f"  - Phase 1 平均本地準確率: {np.mean(pretrain_accuracies):.2f}%")
    print(f"  - Phase 3 初始準確率: {phase3_history['accuracy'][0]:.2f}%")
    print(f"  - Phase 3 最終準確率: {phase3_history['accuracy'][-1]:.2f}%")
    if clustering_info['silhouette_score'] is not None:
        print(f"  - Silhouette Score: {clustering_info['silhouette_score']:.4f}")
    
    print(f"\n【時間摘要】")
    print(f"  Phase 1: {str(timedelta(seconds=int(phase1_time)))}")
    print(f"  Phase 2: {str(timedelta(seconds=int(phase2_time)))}")
    print(f"  Phase 3: {str(timedelta(seconds=int(phase3_time)))}")
    print(f"  總時間:  {str(timedelta(seconds=int(total_time)))}")
    print(f"🕐 結束時間: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # 保存完整結果
    results = {
        'exp_name': config.EXP_NAME,
        'clustering_method': config.CLUSTERING_METHOD,
        'pretrain_accuracies': pretrain_accuracies,
        'phase3_history': phase3_history,
        'cluster_labels': cluster_labels.tolist(),
        'silhouette_score': clustering_info['silhouette_score'],
        'final_accuracy': phase3_history['accuracy'][-1],
        'timing': {
            'phase1': phase1_time,
            'phase2': phase2_time,
            'phase3': phase3_time,
            'total': total_time
        }
    }
    np.save(f'{config.SAVE_DIR}/{config.EXP_NAME}_results.npy', results)
    
    print(f"\n所有結果已保存至 {config.SAVE_DIR}/ 目錄")
    print("="*70)
    
    return results


if __name__ == '__main__':
    main()