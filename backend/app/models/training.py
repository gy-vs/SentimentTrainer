"""训练相关模型"""

from datetime import datetime
from typing import Optional
from sqlalchemy import String, Text, Integer, Float, DateTime, JSON, ForeignKey, Boolean
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


class TrainingJob(Base):
    """训练任务表"""
    
    __tablename__ = "training_jobs"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    
    # 关联数据集
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"), nullable=False)
    
    # 模型配置
    model_type: Mapped[str] = mapped_column(String(50), nullable=False)  # fasttext, textcnn, bert
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    
    # 训练参数 (JSON)
    hyperparameters: Mapped[dict] = mapped_column(JSON, default=dict)
    # {
    #     "epochs": 10,
    #     "batch_size": 32,
    #     "learning_rate": 0.001,
    #     "optimizer": "adam",
    #     "max_length": 128,
    #     "embedding_dim": 128,
    #     ...
    # }
    
    # 训练状态
    status: Mapped[str] = mapped_column(String(20), default="pending")
    # pending, running, completed, failed, cancelled
    
    # 训练进度
    current_epoch: Mapped[int] = mapped_column(Integer, default=0)
    total_epochs: Mapped[int] = mapped_column(Integer, default=10)
    current_step: Mapped[int] = mapped_column(Integer, default=0)
    total_steps: Mapped[int] = mapped_column(Integer, default=0)
    
    # 当前指标
    train_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    train_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    val_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    val_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    # 历史记录 (JSON: [{"epoch": 1, "train_loss": 0.5, ...}, ...])
    training_history: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    
    # 错误信息
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    
    # TensorBoard 日志路径
    log_dir: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    
    # 时间戳
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    
    def __repr__(self) -> str:
        return f"<TrainingJob(id={self.id}, model='{self.model_type}', status='{self.status}')>"


class TrainedModel(Base):
    """已训练模型表"""
    
    __tablename__ = "trained_models"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    
    # 关联训练任务
    training_job_id: Mapped[int] = mapped_column(ForeignKey("training_jobs.id"), nullable=False)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"), nullable=False)
    
    # 模型信息
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_type: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    
    # 模型文件
    model_path: Mapped[str] = mapped_column(String(500), nullable=False)
    vocab_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    config_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    file_size: Mapped[int] = mapped_column(Integer, default=0)  # bytes
    
    # 类别信息
    labels: Mapped[list] = mapped_column(JSON, default=list)
    num_classes: Mapped[int] = mapped_column(Integer, default=2)
    
    # 评估指标
    test_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    test_precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    test_recall: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    test_f1: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    # 混淆矩阵 (JSON: [[10, 2], [3, 15]])
    confusion_matrix: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    
    # 分类报告 (JSON)
    classification_report: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    
    # 状态
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)
    
    # 时间戳
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    
    def __repr__(self) -> str:
        return f"<TrainedModel(id={self.id}, name='{self.name}', type='{self.model_type}')>"
