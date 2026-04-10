"""训练服务"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger
from fastapi import Request

from app.core.config import settings
from app.models.dataset import Dataset
from app.models.training import TrainingJob, TrainedModel
from app.schemas.training import TrainingJobCreate, HyperParameters
from app.ml import MODEL_REGISTRY


# 全局跟踪的任务 future (用于取消和状态管理)
_active_jobs: Dict[int, Any] = {}


class TrainingService:
    """训练服务类"""
    
    def __init__(self, db: AsyncSession, request: Optional[Request] = None):
        self.db = db
        self._request = request
        self._process_pool = None
        if request:
            self._process_pool = request.app.state.process_pool
    
    async def check_queue_availability(self):
        """预先检查队列是否可用（未满），在提交任务前调用"""
        from app.services.training_service import _active_jobs
        running_count = sum(1 for f in _active_jobs.values() if not f.done())
        if running_count >= 2:
            raise RuntimeError("训练队列已满，请稍后再试")
    
    async def get_all_jobs(
        self,
        status: Optional[str] = None,
        page: int = 1,
        page_size: int = 10
    ) -> List[TrainingJob]:
        """获取所有训练任务"""
        query = select(TrainingJob).order_by(TrainingJob.created_at.desc())
        
        if status:
            query = query.where(TrainingJob.status == status)
        
        query = query.offset((page - 1) * page_size).limit(page_size)
        result = await self.db.execute(query)
        return list(result.scalars().all())
    
    async def get_job_by_id(self, job_id: int, auto_sync: bool = True) -> Optional[TrainingJob]:
        """获取训练任务
        
        Args:
            job_id: 任务ID
            auto_sync: 是否自动从进度文件同步最新状态
        """
        if auto_sync:
            await self.update_job_progress_from_file(job_id)
        
        query = select(TrainingJob).where(TrainingJob.id == job_id)
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def create_job(self, request: TrainingJobCreate) -> TrainingJob:
        """创建训练任务"""
        dataset_query = select(Dataset).where(Dataset.id == request.dataset_id)
        dataset_result = await self.db.execute(dataset_query)
        dataset = dataset_result.scalar_one_or_none()
        
        if not dataset:
            raise ValueError(f"数据集不存在: {request.dataset_id}")
        
        job = TrainingJob(
            dataset_id=request.dataset_id,
            model_type=request.model_type,
            model_name=request.model_name,
            hyperparameters=request.hyperparameters.model_dump(),
            status="pending",
            total_epochs=request.hyperparameters.epochs,
        )
        
        self.db.add(job)
        await self.db.commit()
        await self.db.refresh(job)
        
        logger.info(f"训练任务已创建: {job.id}")
        return job
    
    async def start_training(self, job_id: int):
        """启动训练 (使用进程池执行)"""
        job = await self.get_job_by_id(job_id)
        if not job:
            raise ValueError(f"任务不存在: {job_id}")
        
        if job.status != "pending":
            raise ValueError(f"任务状态无效: {job.status}")
        
        # 检查进程池
        process_pool = self._get_process_pool()
        if not process_pool:
            raise RuntimeError("进程池未初始化")
        
        # 检查正在运行的任务数量 (限制为 2 个并发)
        running_count = sum(1 for f in _active_jobs.values() if not f.done())
        if running_count >= 2:
            raise RuntimeError("训练队列已满，请稍后再试")
        
        # 更新状态
        job.status = "running"
        job.started_at = datetime.utcnow()
        await self.db.commit()
        
        # 向进程池提交任务
        from app.ml.training_worker import run_training_process
        future = process_pool.submit(run_training_process, job_id)
        _active_jobs[job_id] = future
        
        logger.info(f"训练任务已提交到进程池: {job_id}")
    
    async def update_job_progress_from_file(self, job_id: int):
        """从进度文件更新任务进度到数据库"""
        progress_file = Path(settings.DATA_DIR) / f"training_{job_id}_progress.json"
        
        if not progress_file.exists():
            return False
        
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                progress = json.load(f)
            
            job = await self.get_job_by_id(job_id, auto_sync=False)
            if not job:
                return False
            
            # 从进度文件更新字段
            if progress.get("epoch"):
                job.current_epoch = progress["epoch"]
            if progress.get("total_epochs"):
                job.total_epochs = progress["total_epochs"]
            if progress.get("train_loss") is not None:
                job.train_loss = progress["train_loss"]
            if progress.get("val_accuracy") is not None:
                job.val_accuracy = progress["val_accuracy"]
            if progress.get("history"):
                job.training_history = progress["history"]
            
            # 状态同步 (仅当状态不是最终状态时才更新)
            status_map = {
                "preparing": "running",
                "loading_data": "running",
                "training": "running",
                "completed": "completed",
                "failed": "failed",
            }
            progress_status = progress.get("status", "")
            if progress_status in status_map:
                if job.status in ["pending", "running"]:
                    if progress_status == "completed":
                        job.status = "completed"
                        job.completed_at = datetime.utcnow()
                    elif progress_status == "failed":
                        job.status = "failed"
                        job.completed_at = datetime.utcnow()
            
            await self.db.commit()
            return True
            
        except Exception as e:
            logger.warning(f"更新进度失败: {e}")
            return False
    
    async def stop_training(self, job_id: int) -> bool:
        """停止训练 - 创建信号文件让训练进程自动退出"""
        job = await self.get_job_by_id(job_id)
        if not job or job.status != "running":
            return False
        
        # 创建停止信号文件（比 ProcessPoolExecutor.cancel() 更可靠）
        stop_file = Path(settings.DATA_DIR) / f"training_{job_id}_stop.signal"
        stop_file.touch()
        logger.info(f"已创建停止信号: {stop_file}")
        
        if job_id in _active_jobs:
            future = _active_jobs[job_id]
            if not future.done():
                future.cancel()
            del _active_jobs[job_id]
        
        job.status = "cancelled"
        job.completed_at = datetime.utcnow()
        await self.db.commit()
        
        logger.info(f"训练已停止: {job_id}")
        return True
    
    async def get_all_models(self) -> List[TrainedModel]:
        """获取所有已训练模型"""
        query = select(TrainedModel).order_by(TrainedModel.created_at.desc())
        result = await self.db.execute(query)
        return list(result.scalars().all())
    
    async def get_model_by_id(self, model_id: int) -> Optional[TrainedModel]:
        """获取已训练模型"""
        query = select(TrainedModel).where(TrainedModel.id == model_id)
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def get_default_model(self) -> Optional[TrainedModel]:
        """获取默认模型"""
        query = select(TrainedModel).where(TrainedModel.is_default == True)
        result = await self.db.execute(query)
        model = result.scalar_one_or_none()
        
        if not model:
            query = select(TrainedModel).order_by(TrainedModel.created_at.desc()).limit(1)
            result = await self.db.execute(query)
            model = result.scalar_one_or_none()
        
        return model
    
    async def set_default_model(self, model_id: int) -> bool:
        """设置默认模型"""
        query = select(TrainedModel).where(TrainedModel.is_default == True)
        result = await self.db.execute(query)
        for m in result.scalars():
            m.is_default = False
        
        model = await self.get_model_by_id(model_id)
        if model:
            model.is_default = True
            await self.db.commit()
            return True
        return False
    
    async def delete_model(self, model_id: int) -> bool:
        """删除模型（包括文件和数据库记录）"""
        import shutil
        
        model = await self.get_model_by_id(model_id)
        if not model:
            return False
        
        try:
            model_path = Path(model.model_path)
            if model_path.exists():
                model_path.unlink()
                logger.info(f"已删除模型文件: {model_path}")
            
            if model.vocab_path:
                vocab_path = Path(model.vocab_path)
                if vocab_path.exists():
                    vocab_path.unlink()
                    logger.info(f"已删除词汇表文件: {vocab_path}")
            
            if model.config_path:
                config_path = Path(model.config_path)
                if config_path.exists():
                    config_path.unlink()
            
            model_dir = model_path.parent
            if model_dir.exists() and not any(model_dir.iterdir()):
                model_dir.rmdir()
                logger.info(f"已删除空目录: {model_dir}")
            
            from app.services.prediction_service import _model_cache
            if model_id in _model_cache:
                del _model_cache[model_id]
            
            await self.db.delete(model)
            await self.db.commit()
            
            logger.info(f"模型已删除: {model.name} (ID: {model_id})")
            return True
            
        except Exception as e:
            logger.error(f"删除模型失败: {e}")
            return False
    
    async def cleanup_invalid_records(self):
        """清理无效的模型和训练任务记录"""
        cleaned_models = 0
        cleaned_jobs = 0
        
        query = select(TrainedModel)
        result = await self.db.execute(query)
        models = result.scalars().all()
        
        for model in models:
            if not Path(model.model_path).exists():
                logger.warning(f"清理无效模型: {model.name} (文件不存在)")
                await self.db.delete(model)
                cleaned_models += 1
        
        query = select(TrainingJob)
        result = await self.db.execute(query)
        jobs = result.scalars().all()
        
        for job in jobs:
            should_delete = False
            dataset = await self.db.get(Dataset, job.dataset_id)
            if not dataset:
                should_delete = True
            elif not Path(dataset.file_path).exists():
                should_delete = True
            elif job.status == "completed":
                model_query = select(TrainedModel).where(TrainedModel.training_job_id == job.id)
                model_result = await self.db.execute(model_query)
                if not model_result.scalar_one_or_none():
                    should_delete = True
            elif job.status == "failed":
                should_delete = True
            
            if should_delete:
                logger.warning(f"清理无效训练任务: {job.id}")
                await self.db.delete(job)
                cleaned_jobs += 1
        
        await self.db.commit()
        return cleaned_models, cleaned_jobs
