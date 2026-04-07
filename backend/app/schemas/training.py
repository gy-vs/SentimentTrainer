"""训练相关 Schemas"""

from datetime import datetime
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field


class HyperParameters(BaseModel):
    """超参数配置"""
    epochs: int = Field(default=10, ge=1, le=100, description="训练轮数")
    batch_size: int = Field(default=32, ge=1, le=256, description="批次大小")
    learning_rate: float = Field(default=0.001, gt=0, le=1, description="学习率")
    optimizer: Literal["adam", "sgd", "adamw"] = Field(default="adam", description="优化器")
    max_length: int = Field(default=128, ge=16, le=512, description="最大序列长度")
    
    # 模型特定参数
    embedding_dim: int = Field(default=128, ge=32, le=512, description="词向量维度 (TextCNN/FastText)")
    num_filters: int = Field(default=100, ge=16, le=512, description="卷积核数量 (TextCNN)")
    filter_sizes: List[int] = Field(default=[2, 3, 4], description="卷积核尺寸 (TextCNN)")
    dropout: float = Field(default=0.5, ge=0, le=0.9, description="Dropout 比例")
    
    # 数据集划分
    train_ratio: float = Field(default=0.8, gt=0, lt=1, description="训练集比例")
    val_ratio: float = Field(default=0.1, gt=0, lt=1, description="验证集比例")
    # test_ratio = 1 - train_ratio - val_ratio


class TrainingJobCreate(BaseModel):
    """创建训练任务请求"""
    dataset_id: int = Field(..., description="数据集 ID")
    model_type: Literal["fasttext", "textcnn", "bert"] = Field(..., description="模型类型")
    model_name: str = Field(..., min_length=1, max_length=255, description="模型名称")
    hyperparameters: HyperParameters = Field(default_factory=HyperParameters, description="超参数")
    
    model_config = {"protected_namespaces": ()}


class TrainingMetrics(BaseModel):
    """训练指标"""
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: Optional[float] = None
    val_accuracy: Optional[float] = None


class TrainingJobProgress(BaseModel):
    """训练进度"""
    job_id: int
    status: str
    current_epoch: int
    total_epochs: int
    current_step: int
    total_steps: int
    progress_percent: float
    train_loss: Optional[float] = None
    train_accuracy: Optional[float] = None
    val_loss: Optional[float] = None
    val_accuracy: Optional[float] = None
    history: List[TrainingMetrics] = []
    error_message: Optional[str] = None
    elapsed_time: Optional[float] = None  # seconds


class TrainingJobResponse(BaseModel):
    """训练任务响应"""
    id: int
    dataset_id: int
    model_type: str
    model_name: str
    status: str
    hyperparameters: Dict[str, Any]
    current_epoch: int
    total_epochs: int
    train_loss: Optional[float] = None
    train_accuracy: Optional[float] = None
    val_loss: Optional[float] = None
    val_accuracy: Optional[float] = None
    training_history: Optional[List[Dict]] = None
    error_message: Optional[str] = None
    log_dir: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    model_config = {"from_attributes": True, "protected_namespaces": ()}


class EvaluationMetrics(BaseModel):
    """评估指标"""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, Any]


class TrainedModelResponse(BaseModel):
    """已训练模型响应"""
    id: int
    training_job_id: int
    dataset_id: int
    name: str
    model_type: str
    description: Optional[str] = None
    file_size: int
    labels: List[str]
    num_classes: int
    test_accuracy: Optional[float] = None
    test_precision: Optional[float] = None
    test_recall: Optional[float] = None
    test_f1: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    is_active: bool = True
    is_default: bool = False
    created_at: datetime
    
    model_config = {"from_attributes": True, "protected_namespaces": ()}


class PredictionRequest(BaseModel):
    """预测请求"""
    text: str = Field(..., min_length=1, description="待预测文本")
    model_id: Optional[int] = Field(None, description="模型 ID (可选，默认使用默认模型)")
    
    model_config = {"protected_namespaces": ()}


class PredictionResult(BaseModel):
    """单个预测结果"""
    label: str
    confidence: float
    probabilities: Dict[str, float]


class PredictionResponse(BaseModel):
    """预测响应"""
    text: str
    prediction: PredictionResult
    model_id: int
    model_name: str
    model_type: str
    
    model_config = {"protected_namespaces": ()}
