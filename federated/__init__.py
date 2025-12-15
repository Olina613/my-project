"""
=================================================================
Federated Learning模組
=================================================================
【功能】：提供HierFL的核心組件

【包含】：
    - Client: 客戶端類
    - Edge: Edge Server類
    - Cloud: Cloud Server類
    - average_weights: FedAvg聚合函數
    
【使用】：
    from federated import Client, Edge, Cloud, average_weights
=================================================================
"""

from .client import Client
from .edge import Edge
from .cloud import Cloud
from .average import average_weights, average_weights_simple

__all__ = [
    'Client',
    'Edge', 
    'Cloud',
    'average_weights',
    'average_weights_simple'
]