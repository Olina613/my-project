"""
=================================================================
Embedding特徵提取器
=================================================================
【功能】：從客戶端的CNN模型中提取39維特徵向量

【特徵組成】：
    - 模型參數統計 (16維)
    - Proxy任務特徵 (23維)

【使用方式】：
    extractor = EmbeddingExtractor(config, global_model, test_loader)
    embedding = extractor.extract(client_model, client_test_loader)
    # 輸出shape: (39,)
=================================================================
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional


class EmbeddingExtractor:
    """
    【Embedding提取器類】
    
    【功能】：
        1. 提取模型參數的統計特徵
        2. 在公共測試集上評估proxy任務表現
        3. 組合成39維向量
    
    【初始化參數】：
        config: 配置對象（包含超參數）
        global_model: 全局模型（用於計算divergence）
        public_test_loader: 公共測試集（CIFAR-10標準測試集）
        device: 運算設備（cuda或cpu）
    """
    
    def __init__(self, config, global_model=None, public_test_loader=None, device=None):
        """
        【構造函數】：初始化提取器
        
        【參數說明】：
            global_model: 可選，如果是第一輪HFL可能沒有
            public_test_loader: 所有客戶端共用的測試集
        """
        self.config = config
        self.global_model = global_model
        self.public_test_loader = public_test_loader
        self.device = device if device else config.DEVICE
        
        # 要提取統計量的層名稱（來自config）
        self.layers_to_extract = config.LAYERS_TO_EXTRACT  # ['conv1', 'conv2', 'conv3', 'fc1', 'fc2']
        
        print(f"✓ Embedding提取器初始化完成")
        print(f"  - 設備: {self.device}")
        print(f"  - 提取層: {self.layers_to_extract}")
        print(f"  - 全局模型: {'已提供' if global_model else '未提供（第一輪）'}")
    
    
    def extract(self, client_model, client_test_loader=None, num_samples=None):
        """
        【主函數】：提取完整的39維embedding
        
        【輸入】：
            client_model: 客戶端的CNN模型
            client_test_loader: 客戶端的測試集（可選，用於計算樣本數）
            num_samples: 客戶端的訓練樣本數（如果不提供，從test_loader推算）
        
        【輸出】：
            numpy array, shape (39,)
        
        【流程】：
            1. 提取模型參數統計 → 16維
            2. 在公共測試集上評估proxy任務 → 23維
            3. 拼接成39維
        """
        # ========================================
        # Part 1: 模型參數統計（16維）
        # ========================================
        model_stats = self._extract_model_stats(client_model)  # shape: (16,)
        
        # ========================================
        # Part 2: Proxy任務特徵（23維）
        # ========================================
        if self.public_test_loader is not None:
            proxy_features = self._extract_proxy_features(
                client_model, 
                client_test_loader,
                num_samples
            )  # shape: (23,)
        else:
            # 如果沒有公共測試集，用零填充（僅限測試階段）
            print("  ⚠️  警告：沒有公共測試集，proxy特徵用0填充")
            proxy_features = np.zeros(self.config.PROXY_TASK_DIM)
        
        # ========================================
        # Part 3: 拼接成39維
        # ========================================
        embedding = np.concatenate([model_stats, proxy_features])  # (16,) + (23,) = (39,)
        
        # 檢查
        assert embedding.shape == (self.config.TOTAL_EMBEDDING_DIM,), \
            f"Embedding維度錯誤！預期{self.config.TOTAL_EMBEDDING_DIM}，實際{embedding.shape[0]}"
        
        assert not np.isnan(embedding).any(), "Embedding包含NaN值！"
        
        return embedding
    
    
    def _extract_model_stats(self, model):
        """
        【功能】：提取模型參數統計特徵（16維）
        
        【輸出組成】：
            - 前15維：5層 × (mean, std, norm) = 15維
            - 第16維：與全局模型的cosine divergence
        
        【處理流程】：
            1. 遍歷指定的5層
            2. 對每層計算mean, std, L2 norm
            3. 計算與全局模型的cosine相似度（如果有全局模型）
        """
        model.eval()  # 設為評估模式
        stats_list = []
        
        # ========================================
        # Step 1: 提取每層的統計量（15維）
        # ========================================
        for layer_name in self.layers_to_extract:
            try:
                # 根據模型結構獲取層
                # 例如：model.shared_layers.conv1 或 model.conv1
                if hasattr(model, 'shared_layers'):
                    # HierFL的模型結構有shared_layers屬性
                    layer = getattr(model.shared_layers, layer_name)
                else:
                    # 標準PyTorch模型
                    layer = getattr(model, layer_name)
                
                # 計算該層的統計量
                layer_stats = self._compute_layer_statistics(layer)
                
                # 依序加入：mean, std, norm
                stats_list.extend([
                    layer_stats['mean'],
                    layer_stats['std'],
                    layer_stats['norm']
                ])
                
            except AttributeError:
                # 如果找不到該層，用0填充
                print(f"  ⚠️  警告：找不到層 {layer_name}，用0填充")
                stats_list.extend([0.0, 0.0, 0.0])
        
        # 現在stats_list應該有15個元素
        assert len(stats_list) == 15, f"統計量數量錯誤！預期15，實際{len(stats_list)}"
        
        # ========================================
        # Step 2: 計算與全局模型的divergence（1維）
        # ========================================
        if self.global_model is not None:
            divergence = self._compute_divergence(model, self.global_model)
        else:
            # 第一輪HFL時沒有全局模型，設為0
            divergence = 0.0
        
        stats_list.append(divergence)
        
        # 轉為numpy array
        model_stats = np.array(stats_list, dtype=np.float32)  # shape: (16,)
        
        return model_stats
    
    
    def _compute_layer_statistics(self, layer):
        """
        【功能】：計算單一層的統計量
        
        【輸入】：
            layer: nn.Module - 神經網路的一層（如Conv2d, Linear）
        
        【輸出】：
            dict - 包含 'mean', 'std', 'norm'
        
        【處理細節】：
            - 取該層的權重參數（layer.weight）
            - 攤平成一維向量
            - 計算統計量
        
        【範例】：
            conv1 = nn.Conv2d(3, 64, 3)  # shape: (64, 3, 3, 3)
            stats = _compute_layer_statistics(conv1)
            # stats = {'mean': 0.01, 'std': 0.5, 'norm': 23.4}
        """
        # 取得權重參數
        if hasattr(layer, 'weight') and layer.weight is not None:
            # layer.weight 是一個Tensor，例如shape (64, 3, 3, 3)
            params = layer.weight.data.flatten()  # 攤平成一維 shape: (1728,)
            
            # 計算統計量
            mean = params.mean().item()      # 平均值
            std = params.std().item()        # 標準差
            norm = params.norm(p=2).item()   # L2範數（向量長度）
            
        else:
            # 如果該層沒有權重（例如Dropout層），返回0
            mean, std, norm = 0.0, 0.0, 0.0
        
        return {
            'mean': mean,
            'std': std,
            'norm': norm
        }
    
    
    def _compute_divergence(self, model1, model2):
        """
        【功能】：計算兩個模型之間的divergence（差異度）
        
        【方法】：Cosine相似度 → 轉換為距離
        
        【原理】：
            1. 將兩個模型的所有參數攤平成向量
            2. 計算cosine相似度：cos(θ) ∈ [-1, 1]
            3. 轉換為距離：divergence = 1 - cos(θ) ∈ [0, 2]
        
        【優點】：
            - 不受參數規模影響（歸一化）
            - 計算快速
            - 隱私友好（不需要傳輸數據）
        """
        # ========================================
        # Step 1: 提取兩個模型的所有參數
        # ========================================
        def get_all_params(model):
            """將模型所有參數攤平成一維向量"""
            params_list = []
            
            # 遍歷模型的所有參數
            if hasattr(model, 'shared_layers'):
                # HierFL結構：只取shared_layers的參數
                for param in model.shared_layers.parameters():
                    params_list.append(param.data.flatten())
            else:
                # 標準結構：取所有參數
                for param in model.parameters():
                    params_list.append(param.data.flatten())
            
            # 拼接成一個長向量
            # 例如：[conv1的1000個參數, conv2的5000個參數, ...] → [總共50000個參數]
            all_params = torch.cat(params_list)
            return all_params
        
        params1 = get_all_params(model1)  # shape: (N,)，例如 (50000,)
        params2 = get_all_params(model2)  # shape: (N,)
        
        # 檢查維度是否相同（同樣的模型結構）
        if params1.shape != params2.shape:
            print(f"  ⚠️  警告：模型參數維度不匹配 {params1.shape} vs {params2.shape}")
            return 0.0
        
        # ========================================
        # Step 2: 計算Cosine相似度
        # ========================================
        # 公式：cos(θ) = (A·B) / (||A|| × ||B||)
        cos_sim = F.cosine_similarity(
            params1.unsqueeze(0),   # 增加batch維度 shape: (1, N)
            params2.unsqueeze(0),   # shape: (1, N)
            dim=1                   # 在特徵維度計算
        )
        
        # cos_sim 的值域是 [-1, 1]
        # -1: 完全相反，0: 正交，1: 完全相同
        
        # ========================================
        # Step 3: 轉換為divergence（距離）
        # ========================================
        # divergence = 1 - cos_sim
        # 值域變為 [0, 2]
        # 0: 完全相同，2: 完全相反
        divergence = (1 - cos_sim).item()
        
        return divergence
    
    
    def _extract_proxy_features(self, model, client_test_loader=None, num_samples=None):
        """
        【功能】：提取Proxy任務特徵（23維）
        
        【輸出組成】：
            [0:10]  → 10類的準確率
            [10:20] → 10類的平均confidence
            [20:23] → 整體準確率、整體loss、log(樣本數)
        
        【處理流程】：
            1. 在公共測試集上運行模型
            2. 統計每類的準確率和confidence
            3. 計算整體指標
        """
        model.eval()  # 評估模式
        
        # 初始化統計容器
        num_classes = self.config.NUM_CLASSES  # 10
        
        # 每類的正確預測數和總數
        class_correct = np.zeros(num_classes)
        class_total = np.zeros(num_classes)
        
        # 每類的confidence總和（用於算平均）
        class_confidence_sum = np.zeros(num_classes)
        class_confidence_count = np.zeros(num_classes)
        
        # 整體統計
        total_correct = 0
        total_samples = 0
        total_loss = 0.0
        
        # ========================================
        # Step 1: 遍歷公共測試集
        # ========================================
        with torch.no_grad():  # 不計算梯度（節省記憶體）
            for data, labels in self.public_test_loader:
                # 將數據移到設備（GPU或CPU）
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                # 前向傳播
                if hasattr(model, 'shared_layers'):
                    # HierFL結構
                    outputs = model.shared_layers(data)
                else:
                    # 標準結構
                    outputs = model(data)
                
                # 計算loss
                loss = F.cross_entropy(outputs, labels)
                total_loss += loss.item() * labels.size(0)
                
                # 計算預測結果
                probs = F.softmax(outputs, dim=1)  # 轉為概率 shape: (batch, 10)
                confidences, predictions = torch.max(probs, dim=1)  # 最大概率和預測類別
                
                # 統計每個樣本
                for i in range(labels.size(0)):
                    label = labels[i].item()       # 真實標籤
                    pred = predictions[i].item()   # 預測標籤
                    conf = confidences[i].item()   # 預測confidence
                    
                    # 更新該類的統計
                    class_total[label] += 1
                    if pred == label:
                        class_correct[label] += 1
                    
                    # 累加confidence（用於計算平均）
                    class_confidence_sum[label] += conf
                    class_confidence_count[label] += 1
                    
                    # 更新整體統計
                    total_samples += 1
                    if pred == label:
                        total_correct += 1
        
        # ========================================
        # Step 2: 計算每類的準確率（10維）
        # ========================================
        class_accuracies = np.zeros(num_classes)
        for c in range(num_classes):
            if class_total[c] > 0:
                class_accuracies[c] = class_correct[c] / class_total[c]
            else:
                # 如果該類沒有樣本，設為-1（表示無數據）
                class_accuracies[c] = -1.0
        
        # ========================================
        # Step 3: 計算每類的平均confidence（10維）
        # ========================================
        class_avg_confidence = np.zeros(num_classes)
        for c in range(num_classes):
            if class_confidence_count[c] > 0:
                class_avg_confidence[c] = class_confidence_sum[c] / class_confidence_count[c]
            else:
                class_avg_confidence[c] = -1.0
        
        # ========================================
        # Step 4: 計算整體指標（3維）
        # ========================================
        overall_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        overall_loss = total_loss / total_samples if total_samples > 0 else 0.0
        
        # 樣本數：如果提供了client_test_loader，用它的大小；否則用傳入的num_samples
        if num_samples is None:
            if client_test_loader is not None:
                num_samples = len(client_test_loader.dataset)
            else:
                num_samples = 1  # 預設值，避免log(0)
        
        # 取log縮小數值範圍（100和10000的差距不會太大）
        log_samples = np.log10(num_samples + 1)  # +1避免log(0)
        
        # ========================================
        # Step 5: 組合成23維向量
        # ========================================
        proxy_features = np.concatenate([
            class_accuracies,        # 10維
            class_avg_confidence,    # 10維
            [overall_accuracy, overall_loss, log_samples]  # 3維
        ])
        
        assert proxy_features.shape == (self.config.PROXY_TASK_DIM,), \
            f"Proxy特徵維度錯誤！預期{self.config.PROXY_TASK_DIM}，實際{proxy_features.shape[0]}"
        
        return proxy_features


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：驗證Embedding提取器是否正確工作
    
    【運行】：python embedding/extractor.py
    """
    print("=" * 60)
    print("測試 Embedding 提取器")
    print("=" * 60)
    
    # 導入必要的庫
    import sys
    sys.path.append('..')  # 讓Python能找到configs模組
    
    from configs.config import Config
    import torch.nn as nn
    
    # ========================================
    # 1. 創建配置
    # ========================================
    cfg = Config()
    cfg.set_seed()
    
    # ========================================
    # 2. 創建一個簡單的測試模型
    # ========================================
    class SimpleTestModel(nn.Module):
        """簡單的測試用CNN（模仿CIFAR-10模型結構）"""
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 32, 3)
            self.conv2 = nn.Conv2d(32, 64, 3)
            self.conv3 = nn.Conv2d(64, 128, 3)
            self.fc1 = nn.Linear(128 * 2 * 2, 256)
            self.fc2 = nn.Linear(256, 10)
        
        def forward(self, x):
            x = F.relu(self.conv1(x))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.conv2(x))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.conv3(x))
            x = F.max_pool2d(x, 2)
            x = x.view(x.size(0), -1)
            x = F.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    print("\n1. 創建測試模型...")
    model = SimpleTestModel()
    model = model.to(cfg.DEVICE)
    print(f"   ✓ 模型創建成功")
    
    # ========================================
    # 3. 創建假的測試數據
    # ========================================
    print("\n2. 創建假測試數據...")
    from torch.utils.data import TensorDataset, DataLoader
    
    # 創建100個假樣本
    fake_images = torch.randn(100, 3, 32, 32)  # CIFAR-10圖片大小
    fake_labels = torch.randint(0, 10, (100,))  # 隨機標籤
    
    fake_dataset = TensorDataset(fake_images, fake_labels)
    fake_loader = DataLoader(fake_dataset, batch_size=10, shuffle=False)
    
    print(f"   ✓ 假數據創建成功：{len(fake_dataset)}個樣本")
    
    # ========================================
    # 4. 測試提取器（不含全局模型）
    # ========================================
    print("\n3. 測試提取器（第一輪，無全局模型）...")
    
    extractor = EmbeddingExtractor(
        config=cfg,
        global_model=None,  # 模擬第一輪HFL
        public_test_loader=fake_loader,
        device=cfg.DEVICE
    )
    
    embedding = extractor.extract(
        client_model=model,
        client_test_loader=fake_loader,
        num_samples=500  # 假設客戶端有500個訓練樣本
    )
    
    print(f"\n   ✓ Embedding提取成功！")
    print(f"   - Shape: {embedding.shape}")
    print(f"   - 前5維（模型統計）: {embedding[:5]}")
    print(f"   - 第16維（divergence）: {embedding[15]}")
    print(f"   - 第17-26維（類別準確率）: {embedding[16:26]}")
    print(f"   - 最後3維（整體指標）: {embedding[-3:]}")
    
    # ========================================
    # 5. 測試提取器（含全局模型）
    # ========================================
    print("\n4. 測試提取器（後續輪，有全局模型）...")
    
    global_model = SimpleTestModel()  # 創建另一個模型當全局模型
    global_model = global_model.to(cfg.DEVICE)
    
    extractor_with_global = EmbeddingExtractor(
        config=cfg,
        global_model=global_model,
        public_test_loader=fake_loader,
        device=cfg.DEVICE
    )
    
    embedding2 = extractor_with_global.extract(
        client_model=model,
        client_test_loader=fake_loader,
        num_samples=500
    )
    
    print(f"\n   ✓ Embedding提取成功（含divergence）！")
    print(f"   - 第16維（divergence）: {embedding2[15]:.4f}")
    print(f"   - 應該 > 0（因為兩個模型不同）")
    
    # ========================================
    # 6. 檢查數值合理性
    # ========================================
    print("\n5. 檢查數值合理性...")
    
    checks = [
        (embedding.shape[0] == 39, f"維度應為39，實際為{embedding.shape[0]}"),
        (not np.isnan(embedding).any(), "不應包含NaN"),
        (not np.isinf(embedding).any(), "不應包含Inf"),
        (embedding[15] >= 0, f"Divergence應≥0，實際為{embedding[15]}"),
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
        print("✓✓✓ 所有測試通過！Embedding提取器正常運作")
    else:
        print("⚠️⚠️⚠️ 部分測試失敗，請檢查")
    print("=" * 60)