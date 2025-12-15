# =================================================================
# GAT-HierFL 批次實驗腳本 (Windows PowerShell)
# =================================================================
# 【功能】：一次跑完三種分群方法的對比實驗
#   1. GAT + K-means（你的方法）
#   2. Random（隨機分群基線）
#   3. K-means（直接在 embedding 上聚類）
#
# 【使用方式】：
#   1. 開啟 PowerShell
#   2. cd 到專案目錄
#   3. 執行: .\run_comparison.ps1
#
# 【預估時間】：
#   - 快速測試版（30輪）：約 1-1.5 小時
#   - 正式實驗版（100輪）：約 12-15 小時
# =================================================================

# 顯示開始訊息
Write-Host ""
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "  Comparative Experiment of Three Clustering Methods: GAT-HierFL" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "start time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Yellow
Write-Host ""

# =================================================================
# 設定實驗參數
# =================================================================
# 【快速測試版】：約 1-1.5 小時
$PRETRAIN_EPOCHS = 5
$TOTAL_ROUNDS = 30
$LOCAL_EPOCHS = 5

# 【正式實驗版】：約 12-15 小時（取消下面的註解來使用）
# $PRETRAIN_EPOCHS = 20
# $TOTAL_ROUNDS = 100
# $LOCAL_EPOCHS = 5

Write-Host "Experiment Parameters:" -ForegroundColor Green
Write-Host "  - Local Pretrain Epochs: $PRETRAIN_EPOCHS"
Write-Host "  - Total HFL Rounds: $TOTAL_ROUNDS"
Write-Host "  - Local Epochs: $LOCAL_EPOCHS"
Write-Host ""
Write-Host "Will run 3 experiments:" -ForegroundColor Green
Write-Host "  1. GAT + K-means (Your Method)"
Write-Host "  2. Random (Baseline)"
Write-Host "  3. K-means (Direct Clustering)"
Write-Host ""

# =================================================================
# 實驗 1: GAT 分群（你的方法）
# =================================================================
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "[Experiment 1/3] GAT + K-means Clustering (Your Method)" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "Start time: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Yellow

python main_hfl.py `
    --clustering gat `
    --pretrain_epochs $PRETRAIN_EPOCHS `
    --total_rounds $TOTAL_ROUNDS `
    --local_epochs $LOCAL_EPOCHS `
    --exp_name gat_clustering

Write-Host ""
Write-Host "[1/3] GAT Clustering Completed!" -ForegroundColor Green
Write-Host "Completion time: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Yellow
Write-Host ""

# =================================================================
# 實驗 2: 隨機分群（基線）
# =================================================================
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "[Experiment 2/3] Random Clustering (Baseline)" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "Start time: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Yellow

python main_hfl.py `
    --clustering random `
    --pretrain_epochs $PRETRAIN_EPOCHS `
    --total_rounds $TOTAL_ROUNDS `
    --local_epochs $LOCAL_EPOCHS `
    --exp_name random_baseline

Write-Host ""
Write-Host "[2/3] Random Clustering Completed!" -ForegroundColor Green
Write-Host "Completion time: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Yellow
Write-Host ""

# =================================================================
# 實驗 3: 直接 K-means 分群=============================
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "[Experiment 3/3] Direct K-means Clustering" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "Start time: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Yellow

python main_hfl.py `
    --clustering kmeans `
    --pretrain_epochs $PRETRAIN_EPOCHS `
    --total_rounds $TOTAL_ROUNDS `
    --local_epochs $LOCAL_EPOCHS `
    --exp_name kmeans_baseline

Write-Host ""
Write-Host "[3/3] K-means Clustering Completed!" -ForegroundColor Green
Write-Host "Completion time: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Yellow
Write-Host ""

# =================================================================
# 完成
# =================================================================
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "  All Experiments Completed!" -ForegroundColor Green
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "End time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Yellow
Write-Host ""
Write-Host "Results saved in the results/ directory:" -ForegroundColor Green
Write-Host "  - gat_clustering_results.npy      (GAT + K-means)"
Write-Host "  - random_baseline_results.npy     (Random)"
Write-Host "  - kmeans_baseline_results.npy     (K-means)"
Write-Host ""
# 這裡改成用單引號，而且把顏色拿掉，減少 PowerShell 解析怪問題的機會
Write-Host 'Run the following command to compare results:'
Write-Host '  python compare_results.py'
Write-Host ""
""

# 發出聲音提醒（完成時會響兩聲）
# [console]::beep(1000, 500)
# [console]::beep(1500, 500)