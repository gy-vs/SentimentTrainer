"""机器学习模型模块"""

from .base import BaseTextClassifier, ModelConfig
from .fasttext import FastTextClassifier
from .textcnn import TextCNNClassifier
from .bert import BertClassifier
from .vocab import Vocabulary

# 模型注册表
MODEL_REGISTRY = {
    "fasttext": FastTextClassifier,
    "textcnn": TextCNNClassifier,
    "bert": BertClassifier,
}


def get_model_class(model_type: str):
    """获取模型类"""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"不支持的模型类型: {model_type}")
    return MODEL_REGISTRY[model_type]


def create_model(model_type: str, config: ModelConfig):
    """创建模型实例"""
    model_class = get_model_class(model_type)
    return model_class(config)


__all__ = [
    "BaseTextClassifier",
    "ModelConfig",
    "FastTextClassifier",
    "TextCNNClassifier",
    "BertClassifier",
    "Vocabulary",
    "MODEL_REGISTRY",
    "get_model_class",
    "create_model",
]
