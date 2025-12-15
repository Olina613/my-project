"""
=================================================================
GAT-HierFL 結果比較腳本
=================================================================
【功能】：比較 GAT 分群 vs 隨機分群的實驗結果

【使用方式】：
    python compare_results.py

【輸出】：
    - 終端機顯示比較結果
    - 生成準確率曲線對比圖
=================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import os


def load_results(exp_name, save_dir='results'):
    """載入實驗結果"""
    filepath = os.path.join(save_dir, f'{exp_name}_results.npy')
    if os.path.exists(filepath):
        results = np.load(filepath, allow_pickle=True).item()
        return results
    else:
        print(f"⚠️ 找不到 {filepath}")
        return None


def compare_experiments(exp_names, labels=None, save_dir='results'):
    """
    比較多個實驗的結果
    
    【參數】：
        exp_names: list - 實驗名稱列表
        labels: list - 顯示標籤（可選）
        save_dir: str - 結果目錄
    """
    if labels is None:
        labels = exp_names
    
    results_list = []
    for exp_name in exp_names:
        result = load_results(exp_name, save_dir)
        if result is not None:
            results_list.append(result)
        else:
            results_list.append(None)
    
    # 檢查是否有有效結果
    valid_results = [(r, l) for r, l in zip(results_list, labels) if r is not None]
    if len(valid_results) == 0:
        print("❌ 沒有找到任何有效的實驗結果")
        return
    
    print("\n" + "="*70)
    print(" "*20 + "實驗結果比較")
    print("="*70)
    
    # ========================================
    # 1. 基本資訊
    # ========================================
    print("\n【基本資訊】")
    print("-"*70)
    print(f"{'實驗名稱':<20} {'分群方法':<15} {'總輪數':<10} {'最終準確率':<15}")
    print("-"*70)
    
    for result, label in valid_results:
        method = result.get('clustering_method', 'N/A')
        rounds = len(result['phase3_history']['accuracy'])
        final_acc = result['final_accuracy']
        print(f"{label:<20} {method:<15} {rounds:<10} {final_acc:.2f}%")
    
    # ========================================
    # 2. 準確率比較
    # ========================================
    print("\n【準確率比較】")
    print("-"*70)
    
    best_result = None
    best_acc = 0
    
    for result, label in valid_results:
        acc = result['final_accuracy']
        sil = result.get('silhouette_score', None)
        
        sil_str = f"{sil:.4f}" if sil is not None else "N/A"
        
        print(f"{label}:")
        print(f"  - 最終準確率: {acc:.2f}%")
        print(f"  - Silhouette Score: {sil_str}")
        
        if acc > best_acc:
            best_acc = acc
            best_result = label
    
    print("-"*70)
    print(f"🏆 最佳方法: {best_result} ({best_acc:.2f}%)")
    
    # ========================================
    # 3. 提升幅度
    # ========================================
    if len(valid_results) >= 2:
        print("\n【提升幅度】")
        print("-"*70)
        
        # 假設第一個是 GAT，第二個是 Random
        gat_result = valid_results[0][0] if valid_results[0][0]['clustering_method'] == 'gat' else valid_results[1][0]
        random_result = valid_results[1][0] if valid_results[1][0]['clustering_method'] == 'random' else valid_results[0][0]
        
        gat_acc = gat_result['final_accuracy']
        random_acc = random_result['final_accuracy']
        improvement = gat_acc - random_acc
        
        print(f"  GAT 分群準確率:    {gat_acc:.2f}%")
        print(f"  隨機分群準確率:    {random_acc:.2f}%")
        print(f"  GAT 相對提升:      {improvement:+.2f}%")
        
        if improvement > 0:
            print(f"\n  ✅ GAT 分群比隨機分群提升了 {improvement:.2f}%")
        else:
            print(f"\n  ⚠️ GAT 分群沒有優於隨機分群")
    
    # ========================================
    # 4. 收斂速度比較
    # ========================================
    print("\n【收斂速度比較】")
    print("-"*70)
    
    target_accs = [70, 75, 80]
    
    for target in target_accs:
        print(f"\n  達到 {target}% 準確率所需輪數:")
        for result, label in valid_results:
            accs = result['phase3_history']['accuracy']
            reached = False
            for i, acc in enumerate(accs):
                if acc >= target:
                    print(f"    {label}: 第 {i+1} 輪")
                    reached = True
                    break
            if not reached:
                print(f"    {label}: 未達到")
    
    # ========================================
    # 5. 繪製準確率曲線
    # ========================================
    print("\n【生成準確率曲線圖】")
    
    plt.figure(figsize=(12, 5))
    
    # 子圖 1: 準確率曲線
    plt.subplot(1, 2, 1)
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6']
    
    for i, (result, label) in enumerate(valid_results):
        accs = result['phase3_history']['accuracy']
        rounds = range(1, len(accs) + 1)
        plt.plot(rounds, accs, label=label, color=colors[i % len(colors)], linewidth=2)
    
    plt.xlabel('Communication Round', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Accuracy Comparison: GAT vs Random Clustering', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # 子圖 2: 最終準確率對比
    plt.subplot(1, 2, 2)
    
    methods = [label for _, label in valid_results]
    final_accs = [result['final_accuracy'] for result, _ in valid_results]
    
    bars = plt.bar(methods, final_accs, color=colors[:len(methods)], edgecolor='black')
    
    # 在柱狀圖上顯示數值
    for bar, acc in zip(bars, final_accs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=11)
    
    plt.ylabel('Final Accuracy (%)', fontsize=12)
    plt.title('Final Accuracy Comparison', fontsize=14)
    plt.ylim(0, max(final_accs) + 10)
    
    plt.tight_layout()
    
    # 保存圖片
    fig_path = os.path.join(save_dir, 'comparison_plot.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ 圖片已保存至 {fig_path}")
    
    plt.show()
    
    print("\n" + "="*70)
    print(" "*20 + "比較完成！")
    print("="*70)


def main():
    """主函數"""
    # 比較的實驗名稱（三種分群方法）
    exp_names = ['gat_clustering', 'random_baseline', 'kmeans_baseline']
    labels = ['GAT + K-means', 'Random', 'K-means Only']
    
    compare_experiments(exp_names, labels)


if __name__ == '__main__':
    main()