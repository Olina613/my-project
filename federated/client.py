"""
=================================================================
Client類 - 客戶端
=================================================================
【功能】：聯邦學習的客戶端，負責本地訓練

【核心職責】：
    1. 本地數據訓練
    2. 發送模型更新給Edge
    3. 接收Edge的聚合模型
    4. 本地模型評估
    
【使用】：
    from federated.client import Client
    client = Client(client_id, train_loader, test_loader, model, config)
    client.local_update(num_epochs)
    client.send_to_edgeserver(edge)
=================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
import copy
from torch.autograd import Variable


class Client:
    """
    【客戶端類】：HierFL的基本訓練單元
    
    【屬性】：
        id: 客戶端ID
        train_loader: 本地訓練數據
        test_loader: 本地測試數據
        model: 本地模型
        receiver_buffer: 接收Edge的模型更新
    """
    
    def __init__(self, id, train_loader, test_loader, model, config, device):
        """
        【初始化客戶端】
        
        【參數】：
            id: int - 客戶端ID
            train_loader: DataLoader - 訓練數據
            test_loader: DataLoader - 測試數據
            model: nn.Module - 模型（會被深拷貝）
            config: Config - 配置對象
            device: torch.device - 運算設備
        """
        self.id = id
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device
        
        # 深拷貝模型（每個客戶端獨立）
        self.model = copy.deepcopy(model).to(device)
        
        # 用於接收Edge的模型更新
        self.receiver_buffer = {}
        
        # 本地訓練的超參數
        self.batch_size = config.BATCH_SIZE
        self.lr = config.CNN_LR
        self.momentum = config.CNN_MOMENTUM
        self.weight_decay = config.CNN_WEIGHT_DECAY
        
        # 記錄本地更新的epoch數（用於學習率調整）
        self.epoch = 0
        
        # 記錄時間戳（可選）
        self.clock = []
    
    
    def local_update(self, num_epochs=None):
        """
        【本地訓練】：訓練指定epoch數
        
        【參數】：
            num_epochs: int - 訓練的epoch數（默認使用config中的LOCAL_EPOCHS）
        
        【返回】：
            avg_loss: float - 平均損失
        
        【流程】：
            1. 設置優化器和損失函數
            2. 訓練指定輪數
            3. 返回平均損失
        """
        if num_epochs is None:
            num_epochs = self.config.LOCAL_EPOCHS
        
        self.model.train()
        
        # 設置優化器
        optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay
        )
        
        # 設置損失函數
        criterion = nn.CrossEntropyLoss()
        
        # 訓練循環
        total_loss = 0.0
        total_batches = 0
        
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            
            for data, labels in self.train_loader:
                # 資料移到設備
                data = Variable(data).to(self.device)
                labels = Variable(labels).to(self.device)
                
                # 前向傳播
                optimizer.zero_grad()
                outputs = self.model(data)
                loss = criterion(outputs, labels)
                
                # 反向傳播
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                total_batches += 1
            
            total_loss += epoch_loss
            
            # 更新epoch計數器（用於學習率調度）
            self.epoch += 1
            self._adjust_learning_rate(optimizer)
        
        # 計算平均損失
        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0
        
        return avg_loss
    
    
    def _adjust_learning_rate(self, optimizer):
        """
        【學習率調度】：指數衰減
        
        【策略】：
            每隔 lr_decay_epoch 輪，學習率乘以 lr_decay
        """
        if (self.epoch + 1) % self.config.CNN_LR_DECAY_EPOCH == 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= self.config.CNN_LR_DECAY
    
    
    def test_model(self):
        """
        【模型測試】：評估本地模型在測試集上的準確率
        
        【返回】：
            correct: int - 正確預測的樣本數
            total: int - 總樣本數
        """
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, labels in self.test_loader:
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(data)
                _, predicted = torch.max(outputs, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        return correct, total
    
    
    def send_to_edgeserver(self, edgeserver):
        """
        【發送模型給Edge】：上傳本地模型參數
        
        【參數】：
            edgeserver: EdgeServer對象
        
        【說明】：
            - 只發送state_dict（參數），不發送整個模型
            - 使用深拷貝避免引用問題
        """
        edgeserver.receive_from_client(
            client_id=self.id,
            cshared_state_dict=copy.deepcopy(self.model.state_dict())
        )
    
    
    def receive_from_edgeserver(self, shared_state_dict):
        """
        【接收Edge的模型】：存入緩衝區
        
        【參數】：
            shared_state_dict: dict - Edge聚合後的模型參數
        """
        self.receiver_buffer = shared_state_dict
    
    
    def sync_with_edgeserver(self):
        """
        【同步模型】：用緩衝區中的模型更新本地模型
        
        【說明】：
            - 在收到Edge的模型更新後調用
            - 將全局模型同步到本地
        """
        if self.receiver_buffer:
            self.model.load_state_dict(self.receiver_buffer)
            # 清空緩衝區
            self.receiver_buffer = {}


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：驗證Client類是否正確
    
    【運行】：python federated/client.py
    """
    print("="*60)
    print("測試Client類")
    print("="*60)
    
    # ========================================
    # 1. 創建假的配置和數據
    # ========================================
    print("\n1. 準備測試環境...")
    
    class MockConfig:
        BATCH_SIZE = 32
        LOCAL_EPOCHS = 2
        CNN_LR = 0.01
        CNN_MOMENTUM = 0.9
        CNN_WEIGHT_DECAY = 0.0
        CNN_LR_DECAY = 0.99
        CNN_LR_DECAY_EPOCH = 1
    
    config = MockConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 創建假數據
    from torch.utils.data import TensorDataset, DataLoader
    
    # 訓練數據：100個樣本，3通道32x32圖片，10類
    train_data = torch.randn(100, 3, 32, 32)
    train_labels = torch.randint(0, 10, (100,))
    train_dataset = TensorDataset(train_data, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # 測試數據
    test_data = torch.randn(50, 3, 32, 32)
    test_labels = torch.randint(0, 10, (50,))
    test_dataset = TensorDataset(test_data, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 創建簡單CNN模型
    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(16 * 16 * 16, 10)
        
        def forward(self, x):
            x = self.pool(torch.relu(self.conv1(x)))
            x = x.view(-1, 16 * 16 * 16)
            x = self.fc1(x)
            return x
    
    model = SimpleCNN()
    
    print(f"  ✓ 配置和數據準備完成")
    
    # ========================================
    # 2. 創建客戶端
    # ========================================
    print("\n2. 創建客戶端...")
    
    client = Client(
        id=0,
        train_loader=train_loader,
        test_loader=test_loader,
        model=model,
        config=config,
        device=device
    )
    
    print(f"  ✓ 客戶端{client.id}創建成功")
    
    # ========================================
    # 3. 測試本地訓練
    # ========================================
    print("\n3. 測試本地訓練...")
    
    initial_params = copy.deepcopy(client.model.state_dict())
    loss = client.local_update(num_epochs=2)
    updated_params = client.model.state_dict()
    
    # 檢查參數是否更新
    params_changed = False
    for key in initial_params:
        if not torch.equal(initial_params[key], updated_params[key]):
            params_changed = True
            break
    
    print(f"  ✓ 訓練完成，平均損失: {loss:.4f}")
    print(f"  ✓ 參數已更新: {params_changed}")
    
    # ========================================
    # 4. 測試模型評估
    # ========================================
    print("\n4. 測試模型評估...")
    
    correct, total = client.test_model()
    accuracy = 100.0 * correct / total
    
    print(f"  ✓ 測試集準確率: {accuracy:.2f}% ({correct}/{total})")
    
    # ========================================
    # 5. 測試與Edge的通訊
    # ========================================
    print("\n5. 測試與Edge的通訊...")
    
    # 創建假的EdgeServer
    class MockEdgeServer:
        def __init__(self):
            self.received_models = {}
        
        def receive_from_client(self, client_id, cshared_state_dict):
            self.received_models[client_id] = cshared_state_dict
            print(f"  ✓ Edge收到客戶端{client_id}的模型")
    
    edge = MockEdgeServer()
    
    # 客戶端發送模型
    client.send_to_edgeserver(edge)
    
    # 檢查Edge是否收到
    assert client.id in edge.received_models
    print(f"  ✓ 模型發送成功")
    
    # Edge發送聚合模型回客戶端
    aggregated_model = copy.deepcopy(model.state_dict())
    client.receive_from_edgeserver(aggregated_model)
    print(f"  ✓ 收到Edge的聚合模型")
    
    # 同步模型
    client.sync_with_edgeserver()
    print(f"  ✓ 模型同步完成")
    
    # ========================================
    # 總結
    # ========================================
    print("\n" + "="*60)
    if params_changed and client.id in edge.received_models:
        print("✓✓✓ Client類測試通過！")
    else:
        print("⚠️⚠️⚠️ Client類存在問題")
    print("="*60)