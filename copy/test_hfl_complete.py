"""
=================================================================
完整HFL流程測試
=================================================================
【功能】：演示真正的階層式聯邦學習訓練流程

【流程】：
    for communication_round in range(T3):  # Cloud聚合
        for edge_aggregation in range(T2):  # Edge聚合
            for each_edge:
                1. 選擇客戶端
                2. Edge分發模型
                3. 客戶端同步
                4. 客戶端本地訓練(T1次迭代)
                5. 客戶端上傳
                6. Edge聚合
        
        7. Edges上傳到Cloud
        8. Cloud聚合
        9. Cloud分發到Edges

【運行】：python test_hfl_complete.py
=================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import copy

# 導入我們的模組
from federated import Client, Edge, Cloud


# ============================================================
# 1. 創建簡單的CNN模型
# ============================================================
class SimpleCNN(nn.Module):
    """簡單的CNN模型（用於CIFAR-10類型數據）"""
    
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16 * 16 * 16, 10)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = x.view(-1, 16 * 16 * 16)
        x = self.fc1(x)
        return x


# ============================================================
# 2. 配置類
# ============================================================
class Config:
    """HFL訓練配置"""
    
    # 基礎設定
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 聯邦學習設定
    NUM_CLIENTS = 12          # 客戶端總數
    NUM_EDGES = 3             # Edge Server數量
    
    # 訓練參數（τ₁, τ₂, τ₃）
    NUM_LOCAL_UPDATE = 20     # τ₁: 客戶端本地迭代次數
    NUM_EDGE_AGGREGATION = 2  # τ₂: 每次Cloud聚合前的Edge聚合次數
    NUM_COMMUNICATION = 5     # τ₃: Cloud聚合總輪數
    
    # 客戶端本地訓練設定
    BATCH_SIZE = 10
    LOCAL_EPOCHS = 1          # 每次local_update的epoch數
    CNN_LR = 0.01
    CNN_MOMENTUM = 0.9
    CNN_WEIGHT_DECAY = 0.0
    CNN_LR_DECAY = 0.995
    CNN_LR_DECAY_EPOCH = 1
    
    # 客戶端選擇
    FRAC = 1.0                # 每輪參與的客戶端比例（1.0 = 全部）


# ============================================================
# 3. 創建假數據
# ============================================================
def create_fake_data(num_clients, config):
    """
    創建假的Non-IID數據
    
    每個客戶端100個樣本，類別分佈不均衡
    """
    train_loaders = []
    test_loaders = []
    
    for i in range(num_clients):
        # 每個客戶端100個訓練樣本
        train_data = torch.randn(100, 3, 32, 32)
        train_labels = torch.randint(0, 10, (100,))
        train_dataset = TensorDataset(train_data, train_labels)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.BATCH_SIZE, 
            shuffle=True
        )
        train_loaders.append(train_loader)
        
        # 每個客戶端50個測試樣本
        test_data = torch.randn(50, 3, 32, 32)
        test_labels = torch.randint(0, 10, (50,))
        test_dataset = TensorDataset(test_data, test_labels)
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False
        )
        test_loaders.append(test_loader)
    
    print(f"✓ 創建{num_clients}個客戶端的數據")
    print(f"  - 每個客戶端: 100訓練樣本, 50測試樣本")
    
    return train_loaders, test_loaders


# ============================================================
# 4. 選擇客戶端
# ============================================================
def select_clients(edge_cids, frac):
    """
    從Edge的客戶端中選擇參與本輪訓練的客戶端
    
    【參數】：
        edge_cids: list - Edge管理的所有客戶端ID
        frac: float - 參與比例 (0.0~1.0)
    
    【返回】：
        selected_cids: list - 被選中的客戶端ID
    """
    num_selected = max(int(len(edge_cids) * frac), 1)
    selected_cids = np.random.choice(
        edge_cids,
        num_selected,
        replace=False
    ).tolist()
    return selected_cids


# ============================================================
# 5. 評估函數
# ============================================================
def evaluate_clients(clients, device):
    """評估所有客戶端的準確率"""
    total_correct = 0
    total_samples = 0
    
    for client in clients:
        correct, total = client.test_model()
        total_correct += correct
        total_samples += total
    
    avg_accuracy = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0
    return avg_accuracy


# ============================================================
# 6. 主訓練函數
# ============================================================
def train_hfl(clients, edges, cloud, config):
    """
    【主訓練流程】：真正的階層式聯邦學習
    
    【三層循環】：
        - 外層（τ₃）：Cloud聚合輪數
        - 中層（τ₂）：Edge聚合次數
        - 內層（τ₁）：客戶端本地迭代
    """
    
    print("\n" + "="*70)
    print(" "*20 + "開始HFL訓練")
    print("="*70)
    print(f"配置：τ₁={config.NUM_LOCAL_UPDATE}, "
          f"τ₂={config.NUM_EDGE_AGGREGATION}, "
          f"τ₃={config.NUM_COMMUNICATION}")
    print("="*70)
    
    # 記錄訓練歷史
    history = {
        'communication_round': [],
        'accuracy': []
    }
    
    # ========================================
    # 外層循環：Cloud聚合（τ₃次）
    # ========================================
    for comm_round in range(config.NUM_COMMUNICATION):
        print(f"\n{'='*70}")
        print(f"Communication Round {comm_round + 1}/{config.NUM_COMMUNICATION}")
        print(f"{'='*70}")
        
        # 刷新Cloud（開始新一輪）
        cloud.refresh_cloudserver()
        
        # 所有Edges向Cloud註冊
        for edge in edges:
            cloud.edge_register(edge)
        
        # ========================================
        # 中層循環：Edge聚合（τ₂次）
        # ========================================
        for edge_agg in range(config.NUM_EDGE_AGGREGATION):
            print(f"\n  --- Edge Aggregation {edge_agg + 1}/{config.NUM_EDGE_AGGREGATION} ---")
            
            # 遍歷每個Edge
            for edge in edges:
                # 刷新Edge（開始新一輪）
                edge.refresh_edgeserver()
                
                # 【Step 1】選擇參與本輪的客戶端
                selected_cids = select_clients(edge.cids, config.FRAC)
                print(f"  Edge {edge.id}: 選擇客戶端 {selected_cids}")
                
                # 【Step 2】客戶端註冊到Edge
                for cid in selected_cids:
                    edge.client_register(clients[cid])
                
                # 【Step 3】Edge分發模型到客戶端
                for cid in selected_cids:
                    edge.send_to_client(clients[cid])
                    clients[cid].sync_with_edgeserver()
                
                # 【Step 4】客戶端本地訓練（τ₁次迭代）
                for cid in selected_cids:
                    loss = clients[cid].local_update(num_epochs=config.LOCAL_EPOCHS)
                    # print(f"    客戶端{cid}: Loss={loss:.4f}")
                
                # 【Step 5】客戶端上傳到Edge
                for cid in selected_cids:
                    clients[cid].send_to_edgeserver(edge)
                
                # 【Step 6】Edge聚合
                edge.aggregate()
                print(f"  Edge {edge.id}: 聚合完成（{len(selected_cids)}個客戶端）")
        
        # ========================================
        # Cloud聚合階段
        # ========================================
        print(f"\n  --- Cloud Aggregation ---")
        
        # 【Step 7】所有Edges上傳到Cloud
        for edge in edges:
            edge.send_to_cloudserver(cloud)
        
        # 【Step 8】Cloud全局聚合
        cloud.aggregate()
        print(f"  Cloud: 全局聚合完成（{len(edges)}個Edges）")
        
        # 【Step 9】Cloud分發到Edges
        for edge in edges:
            cloud.send_to_edge(edge)
        
        # ========================================
        # 評估
        # ========================================
        # 將全局模型同步到所有客戶端（用於評估）
        for edge in edges:
            for cid in edge.cids:
                edge.send_to_client(clients[cid])
                clients[cid].sync_with_edgeserver()
        
        avg_acc = evaluate_clients(clients, config.DEVICE)
        
        # 記錄
        history['communication_round'].append(comm_round + 1)
        history['accuracy'].append(avg_acc)
        
        print(f"\n  ✓ Round {comm_round + 1} 完成")
        print(f"  - 平均準確率: {avg_acc:.2f}%")
    
    return history


# ============================================================
# 7. 主函數
# ============================================================
def main():
    """主函數"""
    
    print("="*70)
    print(" "*15 + "完整HFL流程測試")
    print("="*70)
    
    # ========================================
    # Step 1: 初始化
    # ========================================
    print("\nStep 1: 初始化...")
    
    config = Config()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    # 創建數據
    train_loaders, test_loaders = create_fake_data(config.NUM_CLIENTS, config)
    
    # 創建模型
    model = SimpleCNN().to(config.DEVICE)
    print(f"✓ 模型創建完成")
    
    # ========================================
    # Step 2: 創建客戶端
    # ========================================
    print("\nStep 2: 創建客戶端...")
    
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
    
    print(f"✓ 創建{config.NUM_CLIENTS}個客戶端")
    
    # ========================================
    # Step 3: 創建Edge Servers（隨機分配）
    # ========================================
    print("\nStep 3: 創建Edge Servers...")
    
    edges = []
    clients_per_edge = config.NUM_CLIENTS // config.NUM_EDGES
    
    for i in range(config.NUM_EDGES):
        # 計算該Edge管理的客戶端ID
        start_idx = i * clients_per_edge
        if i == config.NUM_EDGES - 1:  # 最後一個Edge包含剩餘所有客戶端
            cids = list(range(start_idx, config.NUM_CLIENTS))
        else:
            cids = list(range(start_idx, start_idx + clients_per_edge))
        
        edge = Edge(
            id=i,
            cids=cids,
            shared_layers=model
        )
        edges.append(edge)
        
        print(f"  Edge {i}: 管理客戶端 {cids}")
    
    print(f"✓ 創建{config.NUM_EDGES}個Edge Servers")
    
    # ========================================
    # Step 4: 創建Cloud Server
    # ========================================
    print("\nStep 4: 創建Cloud Server...")
    
    cloud = Cloud(shared_layers=model)
    print(f"✓ Cloud Server創建完成")
    
    # ========================================
    # Step 5: 開始HFL訓練
    # ========================================
    history = train_hfl(clients, edges, cloud, config)
    
    # ========================================
    # Step 6: 總結
    # ========================================
    print("\n" + "="*70)
    print(" "*10 + "✓✓✓ HFL訓練完成！✓✓✓")
    print("="*70)
    
    print("\n訓練摘要：")
    print(f"  - 初始準確率: {history['accuracy'][0]:.2f}%")
    print(f"  - 最終準確率: {history['accuracy'][-1]:.2f}%")
    print(f"  - 提升: {history['accuracy'][-1] - history['accuracy'][0]:.2f}%")
    
    print("\n每輪準確率：")
    for round_num, acc in zip(history['communication_round'], history['accuracy']):
        print(f"  Round {round_num}: {acc:.2f}%")
    
    print("\n" + "="*70)
    print("測試完成！你已經掌握了真正的HFL架構 🎉")
    print("="*70)


if __name__ == '__main__':
    main()