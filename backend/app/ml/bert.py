"""BERT 模型"""

from typing import List, Optional
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, AutoModel, AutoTokenizer

from .base import BaseTextClassifier, ModelConfig


class BertClassifier(BaseTextClassifier):
    """
    BERT 文本分类器
    
    特点:
    - 使用预训练 BERT 模型
    - 高准确率 (SOTA)
    - 需要 GPU 加速
    
    支持的预训练模型:
    - bert-base-chinese (中文)
    - bert-base-uncased (英文)
    - 其他 HuggingFace 模型
    """
    
    model_type: str = "bert"
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        self.bert_model_name = config.bert_model_name
        
        # 加载预训练 BERT
        self.bert = AutoModel.from_pretrained(config.bert_model_name)
        
        # 获取 BERT 隐藏层维度
        self.hidden_size = self.bert.config.hidden_size
        
        # 是否冻结 BERT 参数
        if config.freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # 分类器
        self.classifier = nn.Linear(self.hidden_size, config.num_classes)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: [batch_size, seq_length] 输入 token IDs
            attention_mask: [batch_size, seq_length] 注意力掩码
            token_type_ids: [batch_size, seq_length] Token 类型 IDs
            
        Returns:
            logits: [batch_size, num_classes] 分类 logits
        """
        # BERT 编码
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        
        # 使用 [CLS] token 的输出: [batch_size, hidden_size]
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Dropout
        pooled_output = self.dropout(pooled_output)
        
        # 分类
        logits = self.classifier(pooled_output)
        
        return logits
    
    def get_input_keys(self) -> List[str]:
        return ["input_ids", "attention_mask", "token_type_ids"]
    
    @staticmethod
    def get_tokenizer(model_name: str) -> AutoTokenizer:
        """获取 BERT tokenizer"""
        return AutoTokenizer.from_pretrained(model_name)
    
    def save(self, path: str):
        """保存模型完整权重 + BERT 配置，支持断网加载"""
        torch.save({
            "model_type": self.model_type,
            "config": self.config.to_dict(),
            "bert_config": self.bert.config.to_dict(),
            "state_dict": self.state_dict(),
        }, path)
    
    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "BertClassifier":
        """离线加载模型 - 断网环境友好
        
        使用 from_config 创建空模型结构 + load_state_dict 加载本地权重，
        避免 from_pretrained 触发联网下载预训练模型
        """
        from transformers import AutoConfig, AutoModel
        
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = ModelConfig.from_dict(checkpoint["config"])
        
        if "bert_config" in checkpoint:
            bert_config = AutoConfig.from_dict(checkpoint["bert_config"])
            bert = AutoModel.from_config(bert_config)  # 仅结构，不联网
            
            model = cls.__new__(cls)  # 绕过 __init__，避免 from_pretrained 联网
            super(BertClassifier, model).__init__(config)
            
            model.bert_model_name = config.bert_model_name
            model.bert = bert  # 用空结构替换
            model.hidden_size = bert.config.hidden_size
            model.dropout = nn.Dropout(config.dropout)
            model.classifier = nn.Linear(model.hidden_size, config.num_classes)
        else:
            # 兼容旧 checkpoint（不支持断网）
            model = cls(config)
        
        # 加载本地训练好的所有权重（包括 BERT 和分类器）
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        
        return model
