"""训练服务"""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any, List, Set
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.core.config import settings
from app.models.dataset import Dataset
from app.models.training import TrainingJob, TrainedModel
from app.schemas.training import TrainingJobCreate, HyperParameters
from app.ml.training_process import (
    training_process_entry,
    read_progress,
    get_progress_file_path,
    cleanup_progress_file,
)


class TrainingService:
    """训练服务类"""
    
    def __init__(self, db: AsyncSession, executor: Optional[ProcessPoolExecutor] = None):
        self.db = db
        self.executor = executor
        # 跟踪正在运行的任务 (仅用于停止功能)
        self._running_jobs: Set[int] = set()
    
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
    
    async def get_job_by_id(self, job_id: int) -> Optional[TrainingJob]:
        """获取训练任务"""
        query = select(TrainingJob).where(TrainingJob.id == job_id)
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def create_job(self, request: TrainingJobCreate) -> TrainingJob:
        """创建训练任务"""
        # 验证数据集存在
        dataset_query = select(Dataset).where(Dataset.id == request.dataset_id)
        dataset_result = await self.db.execute(dataset_query)
        dataset = dataset_result.scalar_one_or_none()
        
        if not dataset:
            raise ValueError(f"数据集不存在: {request.dataset_id}")
        
        # 创建任务记录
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
    
    async def start_training(self, job_id: int, executor: ProcessPoolExecutor) -> Dict[str, Any]:
        """
        启动训练 (提交到进程池)
        
        Returns:
            Dict with 'success' and optional 'message' keys
        """
        job = await self.get_job_by_id(job_id)
        if not job:
            raise ValueError(f"任务不存在: {job_id}")
        
        if job.status != "pending":
            raise ValueError(f"任务状态无效: {job.status}")
        
        # 检查进程池是否已满
        if hasattr(executor, '_processes') and len(executor._processes) >= executor._max_workers:
            # 检查是否有正在运行的任务
            active_count = sum(1 for f in executor._futures if not f.done())
            if active_count >= executor._max_workers:
                # 进程池已满，更新任务状态为失败并返回错误
                job.status = "failed"
                job.error_message = "训练队列已满，请稍后再试"
                job.completed_at = datetime.utcnow()
                await self.db.commit()
                return {"success": False, "message": "训练队列已满，请稍后再试"}
        
        # 获取数据集信息
        dataset = await self.db.get(Dataset, job.dataset_id)
        if not dataset:
            raise ValueError(f"数据集不存在: {job.dataset_id}")
        
        dataset_info = {
            'file_path': dataset.file_path,
            'text_column': dataset.text_column,
            'label_column': dataset.label_column,
            'file_format': dataset.file_format,
        }
        
        # 更新状态
        job.status = "running"
        job.started_at = datetime.utcnow()
        await self.db.commit()
        
        # 提交到进程池
        try:
            future = executor.submit(
                training_process_entry,
                job_id=job_id,
                dataset_id=job.dataset_id,
                model_type=job.model_type,
                model_name=job.model_name,
                hyperparameters=job.hyperparameters,
                dataset_info=dataset_info,
                data_dir=settings.DATA_DIR,
                models_dir=settings.MODELS_DIR,
                logs_dir=settings.LOGS_DIR,
                bert_model_name=settings.BERT_MODEL_NAME,
                db_url=settings.DATABASE_URL,
            )
            
            # 添加到运行中的任务集合
            self._running_jobs.add(job_id)
            
            # 添加回调以处理完成
            future.add_done_callback(
                lambda f, jid=job_id: self._on_training_complete(jid, f)
            )
            
            logger.info(f"训练任务已提交到进程池: {job_id}")
            return {"success": True}
            
        except Exception as e:
            logger.error(f"提交训练任务失败: {e}")
            job.status = "failed"
            job.error_message = str(e)
            job.completed_at = datetime.utcnow()
            await self.db.commit()
            raise
    
    def _on_training_complete(self, job_id: int, future):
        """训练完成回调"""
        # 从运行中任务集合移除
        self._running_jobs.discard(job_id)
        
        try:
            future.result()  # 检查是否有异常
            logger.info(f"训练任务完成: {job_id}")
        except Exception as e:
            logger.error(f"训练任务失败: {job_id}, 错误: {e}")
    
    async def sync_progress_from_file(self, job_id: int):
        """从进度文件同步训练进度到数据库"""
        progress = read_progress(job_id, settings.DATA_DIR)
        if not progress:
            return
        
        job = await self.get_job_by_id(job_id)
        if not job or job.status in ["completed", "failed", "cancelled"]:
            return
        
        # 更新数据库中的进度
        job.current_epoch = progress.epoch
        job.total_epochs = progress.total_epochs
        job.current_step = progress.current_step
        job.total_steps = progress.total_steps
        job.train_loss = progress.train_loss
        job.train_accuracy = progress.train_accuracy
        job.val_loss = progress.val_loss
        job.val_accuracy = progress.val_accuracy
        job.training_history = progress.history
        
        if progress.status == "failed" and job.status != "failed":
            job.status = "failed"
            job.error_message = progress.error_message
            job.completed_at = datetime.utcnow()
            self._running_jobs.discard(job_id)
        elif progress.status == "completed" and job.status != "completed":
            job.status = "completed"
            job.completed_at = datetime.utcnow()
            self._running_jobs.discard(job_id)
        
        await self.db.commit()
    
    async def stop_training(self, job_id: int) -> bool:
        """
        停止训练
        注意：由于进程池的限制，无法直接终止子进程，
        只能通过创建停止标志文件来通知训练进程
        """
        job = await self.get_job_by_id(job_id)
        if not job:
            return False
        
        if job.status != "running":
            return False
        
        # 创建停止标志文件
        stop_flag_file = Path(settings.DATA_DIR) / f"training_{job_id}_stop.flag"
        try:
            stop_flag_file.touch()
            logger.info(f"已创建停止标志文件: {stop_flag_file}")
        except Exception as e:
            logger.warning(f"创建停止标志文件失败: {e}")
        
        # 更新任务状态
        job.status = "cancelled"
        job.completed_at = datetime.utcnow()
        await self.db.commit()
        
        self._running_jobs.discard(job_id)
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
        
        # 如果没有默认模型，返回最新的
        if not model:
            query = select(TrainedModel).order_by(TrainedModel.created_at.desc()).limit(1)
            result = await self.db.execute(query)
            model = result.scalar_one_or_none()
        
        return model
    
    async def set_default_model(self, model_id: int) -> bool:
        """设置默认模型"""
        # 清除其他默认
        query = select(TrainedModel).where(TrainedModel.is_default == True)
        result = await self.db.execute(query)
        for m in result.scalars():
            m.is_default = False
        
        # 设置新默认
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
            # 删除模型文件
            model_path = Path(model.model_path)
            if model_path.exists():
                model_path.unlink()
                logger.info(f"已删除模型文件: {model_path}")
            
            # 删除词汇表文件
            if model.vocab_path:
                vocab_path = Path(model.vocab_path)
                if vocab_path.exists():
                    vocab_path.unlink()
                    logger.info(f"已删除词汇表文件: {vocab_path}")
            
            # 删除配置文件
            if model.config_path:
                config_path = Path(model.config_path)
                if config_path.exists():
                    config_path.unlink()
            
            # 删除模型目录（如果为空）
            model_dir = model_path.parent
            if model_dir.exists() and not any(model_dir.iterdir()):
                model_dir.rmdir()
                logger.info(f"已删除空目录: {model_dir}")
            
            # 清除模型缓存
            from app.services.prediction_service import _model_cache
            if model_id in _model_cache:
                del _model_cache[model_id]
            
            # 删除数据库记录
            await self.db.delete(model)
            await self.db.commit()
            
            logger.info(f"模型已删除: {model.name} (ID: {model_id})")
            return True
            
        except Exception as e:
            logger.error(f"删除模型失败: {e}")
            return False
    
    async def cleanup_invalid_records(self):
        """清理无效的模型和训练任务记录（文件不存在的、数据集不存在的）"""
        cleaned_models = 0
        cleaned_jobs = 0
        
        # 清理无效的模型记录
        query = select(TrainedModel)
        result = await self.db.execute(query)
        models = result.scalars().all()
        
        for model in models:
            if not Path(model.model_path).exists():
                logger.warning(f"清理无效模型: {model.name} (文件不存在: {model.model_path})")
                await self.db.delete(model)
                cleaned_models += 1
        
        # 清理无效的训练任务记录
        query = select(TrainingJob)
        result = await self.db.execute(query)
        jobs = result.scalars().all()
        
        for job in jobs:
            should_delete = False
            reason = ""
            
            # 检查数据集是否存在
            dataset = await self.db.get(Dataset, job.dataset_id)
            if not dataset:
                should_delete = True
                reason = "数据集不存在"
            elif not Path(dataset.file_path).exists():
                should_delete = True
                reason = f"数据集文件不存在: {dataset.file_path}"
            elif job.status in ["completed", "failed", "cancelled"]:
                # 已完成的任务：检查是否有对应的有效模型
                model_query = select(TrainedModel).where(TrainedModel.training_job_id == job.id)
                model_result = await self.db.execute(model_query)
                model = model_result.scalar_one_or_none()
                
                if job.status == "completed" and not model:
                    should_delete = True
                    reason = "已完成但模型不存在"
                elif job.status == "failed":
                    should_delete = True
                    reason = "失败任务"
            
            if should_delete:
                logger.warning(f"清理无效训练任务: {job.model_name} (ID: {job.id}, 原因: {reason})")
                await self.db.delete(job)
                cleaned_jobs += 1
        
        await self.db.commit()
        
        if cleaned_models > 0 or cleaned_jobs > 0:
            logger.info(f"清理完成: 删除 {cleaned_models} 个无效模型, {cleaned_jobs} 个无效训练任务")
        
        return cleaned_models, cleaned_jobs
