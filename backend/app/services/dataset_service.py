"""数据集服务"""

import os
import json
import shutil
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import pandas as pd
import aiofiles
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.core.config import settings
from app.models.dataset import Dataset
from app.schemas.dataset import (
    DatasetCreate,
    DatasetResponse,
    DatasetStats,
    DatasetPreview,
    DatasetPreviewSample,
)


class DatasetService:
    """数据集服务类"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
    
    async def get_all(
        self,
        page: int = 1,
        page_size: int = 10
    ) -> Tuple[List[Dataset], int]:
        """获取所有数据集"""
        # 计算总数
        count_query = select(func.count(Dataset.id))
        total = await self.db.scalar(count_query) or 0
        
        # 分页查询
        query = (
            select(Dataset)
            .order_by(Dataset.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        result = await self.db.execute(query)
        datasets = result.scalars().all()
        
        return list(datasets), total
    
    async def get_by_id(self, dataset_id: int) -> Optional[Dataset]:
        """根据 ID 获取数据集"""
        query = select(Dataset).where(Dataset.id == dataset_id)
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def create_from_upload(
        self,
        file_content: bytes,
        filename: str,
        name: str,
        description: Optional[str] = None,
        text_column: str = "text",
        label_column: str = "label"
    ) -> Dataset:
        """从上传文件创建数据集"""
        # 确定文件格式
        file_ext = Path(filename).suffix.lower()
        if file_ext not in [".csv", ".json"]:
            raise ValueError(f"不支持的文件格式: {file_ext}")
        
        file_format = file_ext[1:]  # 去掉点号
        
        # 保存文件
        upload_dir = Path(settings.DATA_DIR) / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成唯一文件名
        import uuid
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        file_path = upload_dir / unique_filename
        
        async with aiofiles.open(file_path, "wb") as f:
            await f.write(file_content)
        
        logger.info(f"文件已保存: {file_path}")
        
        # 解析数据并统计
        stats = await self._analyze_dataset(file_path, file_format, text_column, label_column)
        
        # 创建数据库记录
        dataset = Dataset(
            name=name,
            description=description,
            source="upload",
            file_path=str(file_path),
            file_format=file_format,
            file_size=len(file_content),
            text_column=text_column,
            label_column=label_column,
            total_samples=stats["total_samples"],
            num_classes=stats["num_classes"],
            labels=stats["labels"],
            label_distribution=stats["label_distribution"],
            is_processed=True,
        )
        
        self.db.add(dataset)
        await self.db.commit()
        await self.db.refresh(dataset)
        
        logger.info(f"数据集已创建: {dataset.name} (ID: {dataset.id})")
        return dataset
    
    async def create_builtin(self) -> Dataset:
        """创建所有内置示例数据集"""
        # 首先清理无效的数据集记录
        await self._cleanup_invalid_datasets()
        
        # 内置数据集配置
        builtin_datasets = [
            {
                "filename": "imdb_sample.csv",
                "name": "IMDb 电影评论示例",
                "description": "英文电影评论数据集，包含 200 条样本，用于冒烟测试",
            },
            {
                "filename": "chinese_sentiment.csv",
                "name": "中文情感评论数据集",
                "description": "中文情感分析数据集，包含 90 条正负面评论样本",
            },
        ]
        
        last_dataset = None
        
        for config in builtin_datasets:
            sample_path = Path(settings.DATA_DIR) / "sample" / config["filename"]
            
            # 检查文件是否存在
            if not sample_path.exists():
                logger.warning(f"内置数据集文件不存在: {sample_path}")
                continue
            
            # 检查数据库中是否已存在该数据集
            query = select(Dataset).where(
                Dataset.source == "builtin",
                Dataset.file_path == str(sample_path)
            )
            result = await self.db.execute(query)
            existing = result.scalar_one_or_none()
            
            if existing:
                logger.info(f"内置数据集已存在: {existing.name}")
                last_dataset = existing
                continue
            
            # 分析数据
            stats = await self._analyze_dataset(sample_path, "csv", "text", "label")
            
            # 创建记录
            dataset = Dataset(
                name=config["name"],
                description=config["description"],
                source="builtin",
                file_path=str(sample_path),
                file_format="csv",
                file_size=sample_path.stat().st_size,
                text_column="text",
                label_column="label",
                total_samples=stats["total_samples"],
                num_classes=stats["num_classes"],
                labels=stats["labels"],
                label_distribution=stats["label_distribution"],
                is_processed=True,
            )
            
            self.db.add(dataset)
            await self.db.commit()
            await self.db.refresh(dataset)
            
            logger.info(f"内置数据集已创建: {dataset.name}")
            last_dataset = dataset
        
        return last_dataset
    
    async def _cleanup_invalid_datasets(self):
        """清理无效的数据集记录（文件不存在的）"""
        query = select(Dataset)
        result = await self.db.execute(query)
        datasets = result.scalars().all()
        
        for dataset in datasets:
            if not Path(dataset.file_path).exists():
                logger.warning(f"清理无效数据集: {dataset.name} (文件不存在: {dataset.file_path})")
                await self.db.delete(dataset)
        
        await self.db.commit()
    
    async def get_preview(
        self,
        dataset_id: int,
        limit: int = 10
    ) -> DatasetPreview:
        """获取数据集预览"""
        dataset = await self.get_by_id(dataset_id)
        if not dataset:
            raise ValueError(f"数据集不存在: {dataset_id}")
        
        # 读取数据
        df = self._read_dataset_file(dataset.file_path, dataset.file_format)
        
        # 获取样本
        samples = []
        for _, row in df.head(limit).iterrows():
            samples.append(DatasetPreviewSample(
                text=str(row[dataset.text_column])[:500],  # 截断长文本
                label=str(row[dataset.label_column])
            ))
        
        return DatasetPreview(
            samples=samples,
            total=len(df),
            columns=df.columns.tolist()
        )
    
    async def delete(self, dataset_id: int) -> bool:
        """删除数据集"""
        dataset = await self.get_by_id(dataset_id)
        if not dataset:
            return False
        
        # 删除文件 (仅删除上传的文件，保留内置数据集)
        if dataset.source == "upload" and os.path.exists(dataset.file_path):
            os.remove(dataset.file_path)
            logger.info(f"文件已删除: {dataset.file_path}")
        
        # 删除数据库记录
        await self.db.delete(dataset)
        await self.db.commit()
        
        logger.info(f"数据集已删除: {dataset.name}")
        return True
    
    async def _analyze_dataset(
        self,
        file_path: Path,
        file_format: str,
        text_column: str,
        label_column: str
    ) -> Dict[str, Any]:
        """分析数据集统计信息"""
        df = self._read_dataset_file(str(file_path), file_format)
        
        # 验证列是否存在
        if text_column not in df.columns:
            raise ValueError(f"文本列 '{text_column}' 不存在")
        if label_column not in df.columns:
            raise ValueError(f"标签列 '{label_column}' 不存在")
        
        # 统计类别
        label_counts = df[label_column].value_counts().to_dict()
        labels = list(label_counts.keys())
        
        return {
            "total_samples": len(df),
            "num_classes": len(labels),
            "labels": [str(l) for l in labels],
            "label_distribution": {str(k): int(v) for k, v in label_counts.items()},
        }
    
    def _read_dataset_file(self, file_path: str, file_format: str) -> pd.DataFrame:
        """读取数据集文件"""
        if file_format == "csv":
            return pd.read_csv(file_path)
        elif file_format == "json":
            return pd.read_json(file_path)
        else:
            raise ValueError(f"不支持的格式: {file_format}")
    
    async def _create_sample_data(self, file_path: Path):
        """创建示例数据"""
        # 示例电影评论数据
        samples = [
            # 正面评论
            ("This movie was absolutely fantastic! Great acting and storyline.", "positive"),
            ("I loved every minute of it. Highly recommended!", "positive"),
            ("One of the best films I've ever seen. Masterpiece!", "positive"),
            ("Brilliant performances by the entire cast.", "positive"),
            ("A must-watch movie. Very entertaining and engaging.", "positive"),
            ("The cinematography was stunning and the plot was gripping.", "positive"),
            ("Exceeded my expectations. Will watch again!", "positive"),
            ("Beautiful story with amazing visual effects.", "positive"),
            ("Heartwarming and inspiring. Left me in tears of joy.", "positive"),
            ("Perfect blend of action, drama, and comedy.", "positive"),
            # 负面评论
            ("Terrible movie. Complete waste of time.", "negative"),
            ("I couldn't even finish watching it. So boring!", "negative"),
            ("The worst film I've seen this year. Awful acting.", "negative"),
            ("Plot made no sense. Very disappointing.", "negative"),
            ("Don't waste your money on this garbage.", "negative"),
            ("Boring and predictable. Nothing original.", "negative"),
            ("The script was poorly written and the pacing was off.", "negative"),
            ("I want my two hours back. Terrible experience.", "negative"),
            ("Overrated and overhyped. Not worth watching.", "negative"),
            ("Dull characters and a confusing storyline.", "negative"),
        ]
        
        # 扩充数据集到 200 条
        expanded_samples = []
        variations = [
            "Really", "Absolutely", "Truly", "Honestly", "Definitely",
            "Certainly", "Undoubtedly", "Clearly", "Obviously", "Surely"
        ]
        
        for text, label in samples:
            expanded_samples.append((text, label))
            for var in variations:
                modified = f"{var} {text.lower()}"
                expanded_samples.append((modified, label))
        
        # 取前 200 条
        expanded_samples = expanded_samples[:200]
        
        # 创建 DataFrame 并保存
        df = pd.DataFrame(expanded_samples, columns=["text", "label"])
        file_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(file_path, index=False)
        
        logger.info(f"示例数据已创建: {file_path} ({len(df)} 条)")
    
    def to_response(self, dataset: Dataset) -> DatasetResponse:
        """转换为响应模型"""
        return DatasetResponse(
            id=dataset.id,
            name=dataset.name,
            description=dataset.description,
            source=dataset.source,
            file_format=dataset.file_format,
            file_size=dataset.file_size,
            is_processed=dataset.is_processed,
            text_column=dataset.text_column,
            label_column=dataset.label_column,
            stats=DatasetStats(
                total_samples=dataset.total_samples,
                train_samples=dataset.train_samples,
                val_samples=dataset.val_samples,
                test_samples=dataset.test_samples,
                num_classes=dataset.num_classes,
                labels=dataset.labels or [],
                label_distribution=dataset.label_distribution or {},
            ),
            created_at=dataset.created_at,
            updated_at=dataset.updated_at,
        )
