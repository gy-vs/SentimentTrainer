"""FastText 模型"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseTextClassifier, ModelConfig


class FastTextClassifier(BaseTextClassifier):
    """
    FastText 文本分类器
    
    特点:
    - 轻量快速
    - CPU 友好
    - 适合作为 Baseline
    """
    
    model_type: str = "fasttext"
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # 词嵌入层
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=config.padding_idx,
        )
        
        # 分类器
        self.fc = nn.Linear(config.embedding_dim, config.num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: [batch_size, seq_length] 输入序列
            
        Returns:
            logits: [batch_size, num_classes] 分类 logits
        """
        # [batch_size, seq_length, embedding_dim]
        embedded = self.embedding(input_ids)
        
        # 平均池化: [batch_size, embedding_dim]
        # 忽略 padding
        mask = (input_ids != self.config.padding_idx).unsqueeze(-1).float()
        embedded = embedded * mask
        pooled = embedded.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        
        # Dropout
        pooled = self.dropout(pooled)
        
        # 分类
        logits = self.fc(pooled)
        
        return logits
    
    def get_input_keys(self) -> List[str]:
        return ["input_ids"]
