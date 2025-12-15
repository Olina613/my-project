"""
=================================================================
Cloud Server類 - 雲端服務器
=================================================================
【功能】：HierFL的最高層聚合節點

【核心職責】：
    1. 接收所有Edge的模型更新
    2. 全局聚合（FedAvg）
    3. 發送全局模型給所有Edge
    
【使用】：
    from federated.cloud import Cloud
    cloud = Cloud(shared_layers)
    cloud.aggregate()
=================================================================
"""

import copy
from federated.average import average_weights


class Cloud:
    """
    【Cloud Server類】：HierFL的全局聚合器
    
    【屬性】：
        receiver_buffer: 接收Edge模型的緩衝區
        shared_state_dict: 全局聚合模型
        id_registration: 當前輪次參與的Edge ID
        sample_registration: 各Edge管理的總樣本數
    """
    
    def __init__(self, shared_layers):
        """
        【初始化Cloud Server】
        
        【參數】：
            shared_layers: nn.Module - 共享層結構（用於獲取state_dict）
        
        【說明】：
            - shared_layers可以是任意模型，只要結構匹配即可
        """
        # 通訊緩衝區
        self.receiver_buffer = {}  # {edge_id: state_dict}
        self.shared_state_dict = {}  # 全局模型參數
        
        # 註冊信息
        self.id_registration = []  # 參與的Edge ID
        self.sample_registration = {}  # {edge_id: total_samples}
        
        # 初始化shared_state_dict
        if shared_layers is not None:
            self.shared_state_dict = shared_layers.state_dict()
        
        # 時間戳（可選）
        self.clock = []
    
    
    def refresh_cloudserver(self):
        """
        【刷新Cloud】：清空當前輪次的緩衝區和註冊信息
        
        【說明】：
            - 在每輪FL開始前調用
            - 清空上一輪的數據
        """
        self.receiver_buffer.clear()
        del self.id_registration[:]
        self.sample_registration.clear()
    
    
    def edge_register(self, edge):
        """
        【Edge註冊】：記錄參與本輪訓練的Edge
        
        【參數】：
            edge: Edge對象
        
        【說明】：
            - 記錄Edge ID和其管理的總樣本數
            - 用於加權聚合
        """
        self.id_registration.append(edge.id)
        self.sample_registration[edge.id] = edge.all_trainsample_num
    
    
    def receive_from_edge(self, edge_id, eshared_state_dict):
        """
        【接收Edge模型】：存入緩衝區
        
        【參數】：
            edge_id: int - Edge ID
            eshared_state_dict: dict - Edge聚合後的模型參數
        """
        self.receiver_buffer[edge_id] = eshared_state_dict
    
    
    def aggregate(self, args=None):
        """
        【全局聚合】：使用FedAvg算法聚合所有Edge的模型
        
        【參數】：
            args: 配置對象（保持接口兼容，可選）
        
        【流程】：
            1. 從receiver_buffer中提取所有Edge的模型
            2. 提取對應的樣本數（Edge管理的總樣本數）
            3. 調用average_weights進行加權平均
            4. 更新shared_state_dict
        
        【權重計算】：
            Edge的權重 = 該Edge管理的總樣本數 / 所有Edge的總樣本數
        """
        # 提取所有Edge的模型參數
        received_dict = [state_dict for state_dict in self.receiver_buffer.values()]
        
        # 提取對應的樣本數（按照receiver_buffer的順序）
        sample_num = [
            self.sample_registration[edge_id] 
            for edge_id in self.receiver_buffer.keys()
        ]
        
        # FedAvg全局聚合
        self.shared_state_dict = average_weights(
            w=received_dict,
            s_num=sample_num
        )
    
    
    def send_to_edge(self, edge):
        """
        【發送模型給Edge】：將全局模型發給Edge
        
        【參數】：
            edge: Edge對象
        """
        edge.receive_from_cloudserver(copy.deepcopy(self.shared_state_dict))


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：驗證Cloud Server類是否正確
    
    【運行】：python federated/cloud.py
    """
    print("="*60)
    print("測試Cloud Server類")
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
    # 2. 創建Cloud Server
    # ========================================
    print("\n2. 創建Cloud Server...")
    
    cloud = Cloud(shared_layers=model)
    
    print(f"  ✓ Cloud Server創建完成")
    
    # ========================================
    # 3. 模擬Edge註冊和發送模型
    # ========================================
    print("\n3. 模擬Edge發送模型...")
    
    # 創建假的Edge對象
    class MockEdge:
        def __init__(self, edge_id, num_samples):
            self.id = edge_id
            self.all_trainsample_num = num_samples
            self.received_model = None
        
        def receive_from_cloudserver(self, state_dict):
            self.received_model = state_dict
    
    edges = [
        MockEdge(0, 500),   # Edge 0管理500個樣本
        MockEdge(1, 300),   # Edge 1管理300個樣本
        MockEdge(2, 700),   # Edge 2管理700個樣本
    ]
    
    # 刷新Cloud（開始新一輪）
    cloud.refresh_cloudserver()
    
    # Edge註冊並發送模型
    for edge in edges:
        cloud.edge_register(edge)
        
        # 創建假的模型參數（模擬Edge聚合後的模型）
        fake_state_dict = {
            'fc1.weight': torch.randn(5, 10) * (edge.id + 1),
            'fc1.bias': torch.randn(5) * (edge.id + 1),
            'fc2.weight': torch.randn(2, 5) * (edge.id + 1),
            'fc2.bias': torch.randn(2) * (edge.id + 1),
        }
        
        cloud.receive_from_edge(edge.id, fake_state_dict)
        print(f"  ✓ Edge {edge.id}發送模型（管理{edge.all_trainsample_num}樣本）")
    
    # ========================================
    # 4. 測試全局聚合
    # ========================================
    print("\n4. 測試全局聚合...")
    
    initial_state = copy.deepcopy(cloud.shared_state_dict)
    cloud.aggregate()
    aggregated_state = cloud.shared_state_dict
    
    # 檢查是否聚合成功
    aggregated = False
    for key in initial_state:
        if not torch.equal(initial_state[key], aggregated_state[key]):
            aggregated = True
            break
    
    print(f"  ✓ 全局聚合完成")
    print(f"  - 參與Edge數: {len(cloud.receiver_buffer)}")
    print(f"  - 總樣本數: {sum(cloud.sample_registration.values())}")
    print(f"  - 聚合成功: {aggregated}")
    
    # ========================================
    # 5. 測試發送全局模型給Edge
    # ========================================
    print("\n5. 測試發送全局模型給Edge...")
    
    for edge in edges:
        cloud.send_to_edge(edge)
        assert edge.received_model is not None
        print(f"  ✓ Cloud成功發送全局模型給Edge {edge.id}")
    
    # ========================================
    # 6. 驗證加權聚合的正確性
    # ========================================
    print("\n6. 驗證加權聚合正確性...")
    
    # 重新創建一個簡單場景進行驗證
    cloud2 = Cloud(shared_layers=model)
    cloud2.refresh_cloudserver()
    
    # 兩個Edge，樣本數1:1
    edge_a = MockEdge(0, 100)
    edge_b = MockEdge(1, 100)
    
    cloud2.edge_register(edge_a)
    cloud2.edge_register(edge_b)
    
    # Edge A的模型全為1
    state_a = {k: torch.ones_like(v) for k, v in model.state_dict().items()}
    # Edge B的模型全為3
    state_b = {k: torch.ones_like(v) * 3 for k, v in model.state_dict().items()}
    
    cloud2.receive_from_edge(0, state_a)
    cloud2.receive_from_edge(1, state_b)
    cloud2.aggregate()
    
    # 期望值：(1*100 + 3*100) / 200 = 2
    expected_value = 2.0
    actual_value = cloud2.shared_state_dict['fc1.weight'][0, 0].item()
    
    print(f"  期望值: {expected_value}")
    print(f"  實際值: {actual_value:.6f}")
    print(f"  差異: {abs(expected_value - actual_value):.6f}")
    
    correct_aggregation = abs(expected_value - actual_value) < 1e-6
    
    if correct_aggregation:
        print(f"  ✓ 加權聚合計算正確！")
    else:
        print(f"  ✗ 加權聚合計算錯誤")
    
    # ========================================
    # 總結
    # ========================================
    print("\n" + "="*60)
    if aggregated and correct_aggregation:
        print("✓✓✓ Cloud Server類測試通過！")
    else:
        print("⚠️⚠️⚠️ Cloud Server類存在問題")
    print("="*60)