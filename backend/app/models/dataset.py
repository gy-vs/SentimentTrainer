"""数据集模型"""

from datetime import datetime
from typing import Optional
from sqlalchemy import String, Text, Integer, DateTime, JSON
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class Dataset(Base):
    """数据集表"""
    
    __tablename__ = "datasets"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    
    # 基本信息
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(50), default="upload")  # upload, builtin
    
    # 文件信息
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    file_format: Mapped[str] = mapped_column(String(20), default="csv")  # csv, json
    file_size: Mapped[int] = mapped_column(Integer, default=0)  # bytes
    
    # 数据统计
    total_samples: Mapped[int] = mapped_column(Integer, default=0)
    train_samples: Mapped[int] = mapped_column(Integer, default=0)
    val_samples: Mapped[int] = mapped_column(Integer, default=0)
    test_samples: Mapped[int] = mapped_column(Integer, default=0)
    
    # 类别信息 (JSON: {"positive": 100, "negative": 80, "neutral": 50})
    label_distribution: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    labels: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)  # ["positive", "negative", "neutral"]
    num_classes: Mapped[int] = mapped_column(Integer, default=2)
    
    # 预处理状态
    is_processed: Mapped[bool] = mapped_column(default=False)
    text_column: Mapped[str] = mapped_column(String(100), default="text")
    label_column: Mapped[str] = mapped_column(String(100), default="label")
    
    # 时间戳
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )
    
    def __repr__(self) -> str:
        return f"<Dataset(id={self.id}, name='{self.name}', samples={self.total_samples})>"
