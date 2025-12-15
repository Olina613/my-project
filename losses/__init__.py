"""
losses 包初始化文件

【功能】：讓losses資料夾成為Python包
【使用】：from losses.contrastive_loss import ContrastiveLoss
"""

from .contrastive_loss import ContrastiveLoss, compute_contrastive_accuracy

__all__ = ['ContrastiveLoss', 'compute_contrastive_accuracy']