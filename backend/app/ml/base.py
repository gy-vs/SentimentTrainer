"""模型基类"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    """模型配置"""
    # 基础配置
    num_classes: int = 2
    labels: List[str] = field(default_factory=lambda: ["negative", "positive"])
    max_length: int = 128
    
    # 词嵌入配置 (FastText/TextCNN)
    vocab_size: int = 30000
    embedding_dim: int = 128
    padding_idx: int = 0
    
    # TextCNN 配置
    num_filters: int = 100
    filter_sizes: List[int] = field(default_factory=lambda: [2, 3, 4])
    
    # 通用配置
    dropout: float = 0.5
    
    # BERT 配置
    bert_model_name: str = "bert-base-chinese"
    freeze_bert: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "num_classes": self.num_classes,
            "labels": self.labels,
            "max_length": self.max_length,
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "padding_idx": self.padding_idx,
            "num_filters": self.num_filters,
            "filter_sizes": self.filter_sizes,
            "dropout": self.dropout,
            "bert_model_name": self.bert_model_name,
            "freeze_bert": self.freeze_bert,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        """从字典创建"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class BaseTextClassifier(nn.Module, ABC):
    """文本分类器基类"""
    
    model_type: str = "base"
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.num_classes = config.num_classes
        self.labels = config.labels
    
    @abstractmethod
    def forward(self, **kwargs) -> torch.Tensor:
        """前向传播"""
        pass
    
    @abstractmethod
    def get_input_keys(self) -> List[str]:
        """获取输入键名列表"""
        pass
    
    def predict(self, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """预测"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(**kwargs)
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
        return preds, probs
    
    def get_label(self, idx: int) -> str:
        """获取标签名称"""
        if 0 <= idx < len(self.labels):
            return self.labels[idx]
        return str(idx)
    
    def count_parameters(self) -> int:
        """统计可训练参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            "model_type": self.model_type,
            "config": self.config.to_dict(),
            "state_dict": self.state_dict(),
        }, path)
    
    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "BaseTextClassifier":
        """加载模型"""
        checkpoint = torch.load(path, map_location=device)
        config = ModelConfig.from_dict(checkpoint["config"])
        model = cls(config)
        model.load_state_dict(checkpoint["state_dict"])
        return model
