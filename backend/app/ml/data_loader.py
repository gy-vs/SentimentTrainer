"""数据加载器"""

from typing import List, Dict, Tuple, Optional, Any
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from .vocab import Vocabulary


class TextDataset(Dataset):
    """文本分类数据集"""
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        vocab: Optional[Vocabulary] = None,
        tokenizer: Optional[Any] = None,
        max_length: int = 128,
        is_bert: bool = False,
    ):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_bert = is_bert
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]
        
        if self.is_bert and self.tokenizer:
            # BERT tokenizer
            encoding = self.tokenizer(
                text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return {
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
                "token_type_ids": encoding.get("token_type_ids", torch.zeros_like(encoding["input_ids"])).squeeze(0),
                "labels": torch.tensor(label, dtype=torch.long),
            }
        else:
            # 使用自定义词汇表
            input_ids = self.vocab.encode(text, self.max_length)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(label, dtype=torch.long),
            }


class DataManager:
    """数据管理器"""
    
    def __init__(
        self,
        file_path: str,
        text_column: str = "text",
        label_column: str = "label",
        file_format: str = "csv",
    ):
        self.file_path = file_path
        self.text_column = text_column
        self.label_column = label_column
        self.file_format = file_format
        
        # 加载数据
        self.df = self._load_data()
        
        # 标签映射
        self.label2idx: Dict[str, int] = {}
        self.idx2label: Dict[int, str] = {}
        self._build_label_mapping()
    
    def _load_data(self) -> pd.DataFrame:
        """加载数据"""
        if self.file_format == "csv":
            return pd.read_csv(self.file_path)
        elif self.file_format == "json":
            return pd.read_json(self.file_path)
        else:
            raise ValueError(f"不支持的格式: {self.file_format}")
    
    def _build_label_mapping(self):
        """构建标签映射"""
        unique_labels = sorted(self.df[self.label_column].unique())
        self.label2idx = {str(label): idx for idx, label in enumerate(unique_labels)}
        self.idx2label = {idx: str(label) for label, idx in self.label2idx.items()}
    
    @property
    def num_classes(self) -> int:
        return len(self.label2idx)
    
    @property
    def labels(self) -> List[str]:
        return list(self.label2idx.keys())
    
    def get_texts_and_labels(self) -> Tuple[List[str], List[int]]:
        """获取文本和标签"""
        texts = self.df[self.text_column].tolist()
        labels = [self.label2idx[str(l)] for l in self.df[self.label_column]]
        return texts, labels
    
    def split_data(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        random_state: int = 42,
    ) -> Tuple[Tuple[List[str], List[int]], ...]:
        """划分数据集"""
        texts, labels = self.get_texts_and_labels()
        
        # 计算测试集比例
        test_ratio = 1.0 - train_ratio - val_ratio
        
        # 第一次划分：训练集 vs (验证集 + 测试集)
        train_texts, temp_texts, train_labels, temp_labels = train_test_split(
            texts, labels,
            test_size=(val_ratio + test_ratio),
            random_state=random_state,
            stratify=labels,
        )
        
        # 第二次划分：验证集 vs 测试集
        if test_ratio > 0:
            relative_test_ratio = test_ratio / (val_ratio + test_ratio)
            val_texts, test_texts, val_labels, test_labels = train_test_split(
                temp_texts, temp_labels,
                test_size=relative_test_ratio,
                random_state=random_state,
                stratify=temp_labels,
            )
        else:
            val_texts, val_labels = temp_texts, temp_labels
            test_texts, test_labels = [], []
        
        return (
            (train_texts, train_labels),
            (val_texts, val_labels),
            (test_texts, test_labels),
        )
    
    def create_dataloaders(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        batch_size: int = 32,
        max_length: int = 128,
        vocab: Optional[Vocabulary] = None,
        tokenizer: Optional[Any] = None,
        is_bert: bool = False,
        num_workers: int = 0,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """创建数据加载器"""
        
        # 划分数据
        (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels) = \
            self.split_data(train_ratio, val_ratio)
        
        # 如果不是 BERT，需要构建词汇表
        if not is_bert and vocab is None:
            vocab = Vocabulary(max_size=30000, min_freq=1)
            vocab.build(train_texts)
        
        # 创建数据集
        train_dataset = TextDataset(
            train_texts, train_labels, vocab, tokenizer, max_length, is_bert
        )
        val_dataset = TextDataset(
            val_texts, val_labels, vocab, tokenizer, max_length, is_bert
        )
        test_dataset = TextDataset(
            test_texts, test_labels, vocab, tokenizer, max_length, is_bert
        ) if test_texts else None
        
        # 创建 DataLoader
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ) if test_dataset else None
        
        return train_loader, val_loader, test_loader, vocab
