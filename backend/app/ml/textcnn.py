"""TextCNN 模型"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseTextClassifier, ModelConfig


class TextCNNClassifier(BaseTextClassifier):
    """
    TextCNN 文本分类器
    
    特点:
    - 使用多尺度卷积核
    - 训练速度快
    - 经典的 CNN 文本分类方法
    
    Reference:
    - Convolutional Neural Networks for Sentence Classification (Kim, 2014)
    """
    
    model_type: str = "textcnn"
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # 词嵌入层
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=config.padding_idx,
        )
        
        # 多尺度卷积层
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=config.embedding_dim,
                out_channels=config.num_filters,
                kernel_size=fs,
                padding=fs // 2,  # same padding
            )
            for fs in config.filter_sizes
        ])
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # 分类器
        total_filters = config.num_filters * len(config.filter_sizes)
        self.fc = nn.Linear(total_filters, config.num_classes)
    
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
        
        # 转换为卷积输入格式: [batch_size, embedding_dim, seq_length]
        embedded = embedded.permute(0, 2, 1)
        
        # 多尺度卷积 + ReLU + 最大池化
        conv_outputs = []
        for conv in self.convs:
            # [batch_size, num_filters, seq_length]
            x = F.relu(conv(embedded))
            # [batch_size, num_filters]
            x = F.max_pool1d(x, x.size(2)).squeeze(2)
            conv_outputs.append(x)
        
        # 拼接: [batch_size, num_filters * len(filter_sizes)]
        concat = torch.cat(conv_outputs, dim=1)
        
        # Dropout
        concat = self.dropout(concat)
        
        # 分类
        logits = self.fc(concat)
        
        return logits
    
    def get_input_keys(self) -> List[str]:
        return ["input_ids"]
