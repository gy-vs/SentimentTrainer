"""数据集相关 Schemas"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class DatasetCreate(BaseModel):
    """创建数据集请求"""
    name: str = Field(..., min_length=1, max_length=255, description="数据集名称")
    description: Optional[str] = Field(None, description="数据集描述")
    text_column: str = Field(default="text", description="文本列名")
    label_column: str = Field(default="label", description="标签列名")


class DatasetStats(BaseModel):
    """数据集统计信息"""
    total_samples: int = Field(default=0, description="总样本数")
    train_samples: int = Field(default=0, description="训练集样本数")
    val_samples: int = Field(default=0, description="验证集样本数")
    test_samples: int = Field(default=0, description="测试集样本数")
    num_classes: int = Field(default=2, description="类别数")
    labels: List[str] = Field(default=[], description="类别标签列表")
    label_distribution: Dict[str, int] = Field(default={}, description="类别分布")


class DatasetResponse(BaseModel):
    """数据集响应"""
    id: int
    name: str
    description: Optional[str] = None
    source: str = "upload"
    file_format: str = "csv"
    file_size: int = 0
    is_processed: bool = False
    text_column: str = "text"
    label_column: str = "label"
    stats: DatasetStats
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True


class DatasetListResponse(BaseModel):
    """数据集列表响应"""
    items: List[DatasetResponse]
    total: int
    page: int = 1
    page_size: int = 10


class DatasetPreviewSample(BaseModel):
    """数据集预览样本"""
    text: str
    label: str


class DatasetPreview(BaseModel):
    """数据集预览"""
    samples: List[DatasetPreviewSample]
    total: int
    columns: List[str]
