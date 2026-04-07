"""词汇表"""

import json
import re
from typing import List, Dict, Optional
from collections import Counter
import jieba


class Vocabulary:
    """词汇表类"""
    
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    
    def __init__(
        self,
        max_size: int = 30000,
        min_freq: int = 1,
        use_jieba: bool = True
    ):
        self.max_size = max_size
        self.min_freq = min_freq
        self.use_jieba = use_jieba
        
        # 特殊 token
        self.word2idx: Dict[str, int] = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
        }
        self.idx2word: Dict[int, str] = {
            0: self.PAD_TOKEN,
            1: self.UNK_TOKEN,
        }
        
        self._is_built = False
    
    @property
    def size(self) -> int:
        """词汇表大小"""
        return len(self.word2idx)
    
    @property
    def pad_idx(self) -> int:
        """PAD token 索引"""
        return self.word2idx[self.PAD_TOKEN]
    
    @property
    def unk_idx(self) -> int:
        """UNK token 索引"""
        return self.word2idx[self.UNK_TOKEN]
    
    def build(self, texts: List[str]):
        """从文本列表构建词汇表"""
        counter = Counter()
        
        for text in texts:
            tokens = self.tokenize(text)
            counter.update(tokens)
        
        # 按频率排序，取 top-k
        sorted_words = sorted(
            counter.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 过滤低频词并限制大小
        for word, freq in sorted_words:
            if freq < self.min_freq:
                continue
            if len(self.word2idx) >= self.max_size:
                break
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        
        self._is_built = True
    
    def tokenize(self, text: str) -> List[str]:
        """分词"""
        # 清洗文本
        text = text.lower().strip()
        text = re.sub(r'[^\w\s\u4e00-\u9fff]', ' ', text)
        
        if self.use_jieba:
            # 中文分词
            tokens = list(jieba.cut(text))
        else:
            # 简单空格分词
            tokens = text.split()
        
        # 过滤空白
        return [t.strip() for t in tokens if t.strip()]
    
    def encode(self, text: str, max_length: int = 128) -> List[int]:
        """将文本编码为索引序列"""
        tokens = self.tokenize(text)
        
        # 截断
        tokens = tokens[:max_length]
        
        # 转换为索引
        indices = [
            self.word2idx.get(token, self.unk_idx)
            for token in tokens
        ]
        
        # 填充
        if len(indices) < max_length:
            indices.extend([self.pad_idx] * (max_length - len(indices)))
        
        return indices
    
    def decode(self, indices: List[int]) -> List[str]:
        """将索引序列解码为文本"""
        return [
            self.idx2word.get(idx, self.UNK_TOKEN)
            for idx in indices
            if idx != self.pad_idx
        ]
    
    def save(self, path: str):
        """保存词汇表"""
        data = {
            "max_size": self.max_size,
            "min_freq": self.min_freq,
            "use_jieba": self.use_jieba,
            "word2idx": self.word2idx,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        """加载词汇表"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        vocab = cls(
            max_size=data["max_size"],
            min_freq=data["min_freq"],
            use_jieba=data.get("use_jieba", True),
        )
        vocab.word2idx = data["word2idx"]
        vocab.idx2word = {int(v): k for k, v in vocab.word2idx.items()}
        vocab._is_built = True
        
        return vocab
