"""预测服务"""

from typing import Dict, Optional, Any
from pathlib import Path
import torch
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from transformers import AutoTokenizer
from loguru import logger

from app.core.config import settings
from app.models.training import TrainedModel
from app.ml import create_model, ModelConfig
from app.ml.vocab import Vocabulary


# 缓存已加载的模型
_model_cache: Dict[int, tuple] = {}


class PredictionService:
    """预测服务类"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    async def get_default_model(self) -> Optional[TrainedModel]:
        """获取默认模型"""
        query = select(TrainedModel).where(TrainedModel.is_default == True)
        result = await self.db.execute(query)
        model_record = result.scalar_one_or_none()
        
        if not model_record:
            # 返回最新的模型
            query = select(TrainedModel).order_by(TrainedModel.created_at.desc()).limit(1)
            result = await self.db.execute(query)
            model_record = result.scalar_one_or_none()
        
        return model_record
    
    async def get_model_by_id(self, model_id: int) -> Optional[TrainedModel]:
        """获取模型"""
        query = select(TrainedModel).where(TrainedModel.id == model_id)
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    def _load_model(self, model_record: TrainedModel) -> tuple:
        """加载模型"""
        model_id = model_record.id
        
        # 检查缓存
        if model_id in _model_cache:
            return _model_cache[model_id]
        
        logger.info(f"加载模型: {model_record.name} ({model_record.model_type})")
        
        # 加载模型
        model_path = Path(model_record.model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        config = ModelConfig.from_dict(checkpoint["config"])
        
        # 创建模型并加载权重
        model = create_model(model_record.model_type, config)
        
        if model_record.model_type == "bert":
            # BERT 模型只加载分类器权重
            model.classifier.load_state_dict(checkpoint["classifier_state_dict"])
        else:
            model.load_state_dict(checkpoint["state_dict"])
        
        model.to(self.device)
        model.eval()
        
        # 加载 tokenizer 或 vocab
        vocab = None
        tokenizer = None
        
        if model_record.model_type == "bert":
            tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name)
        elif model_record.vocab_path:
            vocab_path = Path(model_record.vocab_path)
            if vocab_path.exists():
                vocab = Vocabulary.load(str(vocab_path))
        
        # 缓存
        _model_cache[model_id] = (model, vocab, tokenizer)
        
        return model, vocab, tokenizer
    
    async def predict(
        self,
        text: str,
        model_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """执行预测"""
        # 获取模型记录
        if model_id:
            model_record = await self.get_model_by_id(model_id)
        else:
            model_record = await self.get_default_model()
        
        if not model_record:
            raise ValueError("没有可用的模型")
        
        # 加载模型
        model, vocab, tokenizer = self._load_model(model_record)
        
        # 预处理输入
        if model_record.model_type == "bert":
            encoding = tokenizer(
                text,
                max_length=model.config.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_data = {
                "input_ids": encoding["input_ids"].to(self.device),
                "attention_mask": encoding["attention_mask"].to(self.device),
                "token_type_ids": encoding.get("token_type_ids", torch.zeros_like(encoding["input_ids"])).to(self.device),
            }
        else:
            input_ids = vocab.encode(text, model.config.max_length)
            input_data = {
                "input_ids": torch.tensor([input_ids], dtype=torch.long).to(self.device),
            }
        
        # 预测
        with torch.no_grad():
            logits = model(**input_data)
            probs = torch.softmax(logits, dim=-1)[0]
            pred_idx = torch.argmax(probs).item()
        
        # 构建结果
        labels = model_record.labels or model.labels
        probabilities = {labels[i]: float(probs[i]) for i in range(len(labels))}
        
        return {
            "text": text,
            "prediction": {
                "label": labels[pred_idx],
                "confidence": float(probs[pred_idx]),
                "probabilities": probabilities,
            },
            "model_id": model_record.id,
            "model_name": model_record.name,
            "model_type": model_record.model_type,
        }
    
    async def predict_batch(
        self,
        texts: list,
        model_id: Optional[int] = None
    ) -> list:
        """批量预测"""
        results = []
        for text in texts:
            result = await self.predict(text, model_id)
            results.append(result)
        return results
