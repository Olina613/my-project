"""
=================================================================
FedAvg聚合算法
=================================================================
【功能】：實現聯邦平均算法（Federated Averaging）

【原理】：
    加權平均所有客戶端的模型參數
    權重 = 客戶端樣本數 / 總樣本數
    
【公式】：
    w_global = Σ(w_i * n_i) / Σ(n_i)
    
【使用】：
    from federated.average import average_weights
    global_weights = average_weights(client_weights, sample_nums)
=================================================================
"""

import copy
import torch


def average_weights(w, s_num):
    """
    【FedAvg核心函數】：加權平均模型參數
    
    【輸入】：
        w: list of state_dict - 各客戶端的模型參數
           例如: [client1_dict, client2_dict, ...]
        s_num: list of int - 各客戶端的樣本數
               例如: [2500, 2000, 3000, ...]
    
    【輸出】：
        w_avg: state_dict - 聚合後的全局模型參數
    
    【算法流程】：
        1. 計算總樣本數
        2. 初始化為第一個客戶端的參數（乘以其權重）
        3. 累加其他客戶端的加權參數
    
    【公式】：
        對於每一層的參數 θ：
        θ_global = (n_1*θ_1 + n_2*θ_2 + ... + n_k*θ_k) / (n_1 + n_2 + ... + n_k)
    """
    
    # ========================================
    # Step 1: 計算總樣本數
    # ========================================
    total_sample_num = sum(s_num)
    
    # ========================================
    # Step 2: 初始化（複製第一個客戶端的參數）
    # ========================================
    temp_sample_num = s_num[0]
    w_avg = copy.deepcopy(w[0])
    
    # ========================================
    # Step 3: 對每一層進行加權平均
    # ========================================
    for k in w_avg.keys():  # 遍歷模型的每一層（如 'conv1.weight', 'fc1.bias' 等）
        
        # 先對第一個客戶端的參數乘以權重
        # 這裡不需要額外操作，因為w_avg已經是第一個客戶端的參數了
        
        # 累加其他客戶端的加權參數
        for i in range(1, len(w)):  # 從第二個客戶端開始
            # 加上第i個客戶端的參數 * (其樣本數 / 第一個客戶端的樣本數)
            w_avg[k] += torch.mul(w[i][k], s_num[i] / temp_sample_num)
        
        # 最後乘以歸一化因子：第一個客戶端的樣本數 / 總樣本數
        w_avg[k] = torch.mul(w_avg[k], temp_sample_num / total_sample_num)
    
    return w_avg


def average_weights_simple(w, s_num):
    """
    【簡化版FedAvg】：更直觀的實現方式（效果相同）
    
    【算法】：
        w_avg = Σ(w_i * s_i / total_s)
    """
    total_sample_num = sum(s_num)
    
    # 初始化為全0
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        w_avg[k] = torch.zeros_like(w_avg[k])
    
    # 累加所有客戶端的加權參數
    for i in range(len(w)):
        weight = s_num[i] / total_sample_num
        for k in w_avg.keys():
            w_avg[k] += w[i][k] * weight
    
    return w_avg


# ============================================================
# 測試代碼
# ============================================================
if __name__ == '__main__':
    """
    【測試】：驗證FedAvg算法是否正確
    
    【運行】：python federated/average.py
    """
    print("="*60)
    print("測試FedAvg聚合算法")
    print("="*60)
    
    # ========================================
    # 1. 創建假的模型參數
    # ========================================
    print("\n1. 創建假的客戶端模型...")
    
    # 模擬3個客戶端的模型參數
    client_weights = []
    sample_nums = [100, 200, 300]  # 客戶端的樣本數
    
    for i in range(3):
        # 創建一個簡單的state_dict
        state_dict = {
            'layer1.weight': torch.randn(5, 3) * (i + 1),  # 故意讓每個客戶端不同
            'layer1.bias': torch.randn(5) * (i + 1),
            'layer2.weight': torch.randn(2, 5) * (i + 1),
            'layer2.bias': torch.randn(2) * (i + 1),
        }
        client_weights.append(state_dict)
        print(f"  ✓ 客戶端{i}: {sample_nums[i]}個樣本")
    
    # ========================================
    # 2. 測試原始FedAvg
    # ========================================
    print("\n2. 測試原始FedAvg...")
    averaged_weights = average_weights(client_weights, sample_nums)
    print(f"  ✓ 聚合完成")
    
    # ========================================
    # 3. 測試簡化版FedAvg
    # ========================================
    print("\n3. 測試簡化版FedAvg...")
    averaged_weights_simple = average_weights_simple(client_weights, sample_nums)
    print(f"  ✓ 聚合完成")
    
    # ========================================
    # 4. 驗證兩種方法結果是否一致
    # ========================================
    print("\n4. 驗證兩種方法是否一致...")
    
    all_close = True
    for key in averaged_weights.keys():
        diff = torch.abs(averaged_weights[key] - averaged_weights_simple[key]).max()
        if diff > 1e-6:
            print(f"  ✗ {key}: 差異 = {diff:.6f}")
            all_close = False
    
    if all_close:
        print(f"  ✓ 兩種方法結果完全一致！")
    else:
        print(f"  ✗ 兩種方法結果不一致")
    
    # ========================================
    # 5. 檢查加權平均的正確性
    # ========================================
    print("\n5. 檢查加權平均正確性...")
    
    # 手動計算期望值（以layer1.weight的第一個元素為例）
    total_samples = sum(sample_nums)
    expected_value = (
        client_weights[0]['layer1.weight'][0, 0] * sample_nums[0] +
        client_weights[1]['layer1.weight'][0, 0] * sample_nums[1] +
        client_weights[2]['layer1.weight'][0, 0] * sample_nums[2]
    ) / total_samples
    
    actual_value = averaged_weights['layer1.weight'][0, 0]
    
    print(f"  期望值: {expected_value:.6f}")
    print(f"  實際值: {actual_value:.6f}")
    print(f"  差異: {abs(expected_value - actual_value):.6f}")
    
    if abs(expected_value - actual_value) < 1e-6:
        print(f"  ✓ 加權平均計算正確！")
    else:
        print(f"  ✗ 加權平均計算錯誤")
    
    # ========================================
    # 總結
    # ========================================
    print("\n" + "="*60)
    if all_close and abs(expected_value - actual_value) < 1e-6:
        print("✓✓✓ FedAvg算法測試通過！")
    else:
        print("⚠️⚠️⚠️ FedAvg算法存在問題")
    print("="*60)