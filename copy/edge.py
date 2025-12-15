"""
=================================================================
Edge Server類 - 邊緣服務器
=================================================================
【功能】：HierFL的中間聚合層

【核心職責】：
    1. 接收所屬客戶端的模型更新
    2. 聚合客戶端模型（FedAvg）
    3. 發送聚合模型給客戶端
    4. 與Cloud Server通訊（上傳/下載）
    
【使用】：
    from federated.edge import Edge
    edge = Edge(id, client_ids, shared_layers, config)
    edge.aggregate()
=================================================================
"""

import copy
from federated.average import average_weights


class Edge:
    """
    【Edge Server類】：管理一組客戶端的邊緣服務器
    
    【屬性】：
        id: Edge ID
        cids: 所屬客戶端ID列表
        receiver_buffer: 接收客戶端模型的緩衝區
        shared_state_dict: 聚合後的模型參數
        id_registration: 當前輪次參與訓練的客戶端ID
        sample_registration: 各客戶端的樣本數
        all_trainsample_num: 所有客戶端的總樣本數
    """
    
    def __init__(self, id, cids, shared_layers):
        """
        【初始化Edge Server】
        
        【參數】：
            id: int - Edge ID
            cids: list - 所屬客戶端ID列表
            shared_layers: nn.Module - 共享層結構（用於獲取state_dict）
        
        【說明】：
            - cids由聚類算法決定（GAT-HierFL中）
            - shared_layers用於初始化模型結構
        """
        self.id = id
        self.cids = cids  # 所屬客戶端ID列表
        
        # 通訊緩衝區
        self.receiver_buffer = {}  # {client_id: state_dict}
        self.shared_state_dict = {}  # 聚合後的模型參數
        
        # 註冊信息（當前輪次）
        self.id_registration = []  # 參與訓練的客戶端ID
        self.sample_registration = {}  # {client_id: num_samples}
        
        # 總樣本數（用於向Cloud報告權重）
        self.all_trainsample_num = 0
        
        # 初始化shared_state_dict
        if shared_layers is not None:
            self.shared_state_dict = shared_layers.state_dict()
        
        # 時間戳（可選）
        self.clock = []
    
    
    def refresh_edgeserver(self):
        """
        【刷新Edge】：清空當前輪次的緩衝區和註冊信息
        
        【說明】：
            - 在每輪FL開始前調用
            - 清空上一輪的數據
        
        【重要】：
            - 必須重置all_trainsample_num，否則會累積舊值
        """
        self.receiver_buffer.clear()
        del self.id_registration[:]
        self.sample_registration.clear()
        self.all_trainsample_num = 0  # ← 重要：重置總樣本數
    
    
    def client_register(self, client):
        """
        【客戶端註冊】：記錄參與本輪訓練的客戶端
        
        【參數】：
            client: Client對象
        
        【說明】：
            - 記錄客戶端ID和樣本數
            - 用於後續的加權聚合
        """
        self.id_registration.append(client.id)
        self.sample_registration[client.id] = len(client.train_loader.dataset)
        
        # 累加總樣本數
        self.all_trainsample_num += len(client.train_loader.dataset)
    
    
    def receive_from_client(self, client_id, cshared_state_dict):
        """
        【接收客戶端模型】：存入緩衝區
        
        【參數】：
            client_id: int - 客戶端ID
            cshared_state_dict: dict - 客戶端的模型參數
        """
        self.receiver_buffer[client_id] = cshared_state_dict
    
    
    def aggregate(self, args=None):
        """
        【聚合客戶端模型】：使用FedAvg算法
        
        【參數】：
            args: 配置對象（保持接口兼容，可選）
        
        【流程】：
            1. 從receiver_buffer中提取所有客戶端的模型
            2. 提取對應的樣本數
            3. 調用average_weights進行加權平均
            4. 更新shared_state_dict
        """
        # 提取所有客戶端的模型參數
        received_dict = [state_dict for state_dict in self.receiver_buffer.values()]
        
        # 提取對應的樣本數（按照receiver_buffer的順序）
        sample_num = [
            self.sample_registration[client_id] 
            for client_id in self.receiver_buffer.keys()
        ]
        
        # FedAvg聚合
        self.shared_state_dict = average_weights(
            w=received_dict,
            s_num=sample_num
        )
    
    
    def send_to_client(self, client):
        """
        【發送模型給客戶端】：將聚合後的模型發給客戶端
        
        【參數】：
            client: Client對象
        """
        client.receive_from_edgeserver(copy.deepcopy(self.shared_state_dict))
    
    
    def send_to_cloudserver(self, cloud):
        """
        【發送模型給Cloud】：上傳Edge的聚合模型
        
        【參數】：
            cloud: CloudServer對象
        
        【說明】：
            - Cloud會收集所有Edge的模型
            - 進行全局聚合
        """
        cloud.receive_from_edge(
            edge_id=self.id,
            eshared_state_dict=copy.deepcopy(self.shared_state_dict)
        )
    
    
    def receive_from_cloudserver(self, shared_state_dict):
        """
        【接收Cloud的模型】：下載全局模型
        
        【參數】：
            shared_state_dict: dict - Cloud聚合後的全局模型
        """
        self.shared_state_dict = shared_state_dict


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：驗證Edge類是否正確
    
    【運行】：python federated/edge.py
    """
    print("="*60)
    print("測試Edge Server類")
    print("="*60)
    
    import torch
    import torch.nn as nn
    
    # ========================================
    # 1. 創建假的模型
    # ========================================
    print("\n1. 創建假的模型...")
    
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 5)
            self.fc2 = nn.Linear(5, 2)
        
        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    model = SimpleModel()
    print(f"  ✓ 模型創建完成")
    
    # ========================================
    # 2. 創建Edge Server
    # ========================================
    print("\n2. 創建Edge Server...")
    
    client_ids = [0, 1, 2, 3]  # 管理4個客戶端
    edge = Edge(id=0, cids=client_ids, shared_layers=model)
    
    print(f"  ✓ Edge {edge.id}創建完成")
    print(f"  - 管理客戶端: {edge.cids}")
    
    # ========================================
    # 3. 模擬客戶端註冊和發送模型
    # ========================================
    print("\n3. 模擬客戶端發送模型...")
    
    # 創建假的Client對象
    class MockClient:
        def __init__(self, client_id, num_samples):
            self.id = client_id
            self.train_loader = type('obj', (object,), {'dataset': [None]*num_samples})()
    
    clients = [
        MockClient(0, 100),
        MockClient(1, 200),
        MockClient(2, 150),
        MockClient(3, 250),
    ]
    
    # 刷新Edge（開始新一輪）
    edge.refresh_edgeserver()
    
    # 客戶端註冊並發送模型
    for client in clients:
        edge.client_register(client)
        
        # 創建假的模型參數（隨機初始化）
        fake_state_dict = {
            'fc1.weight': torch.randn(5, 10) * (client.id + 1),
            'fc1.bias': torch.randn(5) * (client.id + 1),
            'fc2.weight': torch.randn(2, 5) * (client.id + 1),
            'fc2.bias': torch.randn(2) * (client.id + 1),
        }
        
        edge.receive_from_client(client.id, fake_state_dict)
        print(f"  ✓ 客戶端{client.id}發送模型（{len(client.train_loader.dataset)}樣本）")
    
    # ========================================
    # 4. 測試聚合
    # ========================================
    print("\n4. 測試FedAvg聚合...")
    
    initial_state = copy.deepcopy(edge.shared_state_dict)
    edge.aggregate()
    aggregated_state = edge.shared_state_dict
    
    # 檢查是否聚合成功
    aggregated = False
    for key in initial_state:
        if not torch.equal(initial_state[key], aggregated_state[key]):
            aggregated = True
            break
    
    print(f"  ✓ 聚合完成")
    print(f"  - 參與客戶端數: {len(edge.receiver_buffer)}")
    print(f"  - 總樣本數: {edge.all_trainsample_num}")
    print(f"  - 聚合成功: {aggregated}")
    
    # ========================================
    # 5. 測試與客戶端和Cloud的通訊
    # ========================================
    print("\n5. 測試通訊...")
    
    # 創建假的Cloud
    class MockCloud:
        def __init__(self):
            self.received_edges = {}
        
        def receive_from_edge(self, edge_id, eshared_state_dict):
            self.received_edges[edge_id] = eshared_state_dict
            print(f"  ✓ Cloud收到Edge {edge_id}的模型")
    
    cloud = MockCloud()
    
    # Edge發送模型給Cloud
    edge.send_to_cloudserver(cloud)
    
    # 檢查Cloud是否收到
    assert edge.id in cloud.received_edges
    print(f"  ✓ Edge成功發送模型給Cloud")
    
    # Cloud發送全局模型給Edge
    global_model = model.state_dict()
    edge.receive_from_cloudserver(global_model)
    print(f"  ✓ Edge收到Cloud的全局模型")
    
    # Edge發送模型給客戶端
    class MockClientReceiver:
        def __init__(self):
            self.received_model = None
        
        def receive_from_edgeserver(self, state_dict):
            self.received_model = state_dict
    
    mock_client = MockClientReceiver()
    edge.send_to_client(mock_client)
    
    assert mock_client.received_model is not None
    print(f"  ✓ Edge成功發送模型給客戶端")
    
    # ========================================
    # 總結
    # ========================================
    print("\n" + "="*60)
    if aggregated and edge.id in cloud.received_edges:
        print("✓✓✓ Edge Server類測試通過！")
    else:
        print("⚠️⚠️⚠️ Edge Server類存在問題")
    print("="*60)