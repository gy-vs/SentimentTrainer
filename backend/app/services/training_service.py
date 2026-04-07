"""训练服务"""

import asyncio
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger
from transformers import AutoTokenizer

from app.core.config import settings
from app.models.dataset import Dataset
from app.models.training import TrainingJob, TrainedModel
from app.schemas.training import TrainingJobCreate, HyperParameters
from app.ml import create_model, MODEL_REGISTRY, ModelConfig
from app.ml.trainer import Trainer, TrainingConfig, TrainingState
from app.ml.data_loader import DataManager
from app.ml.vocab import Vocabulary


# 全局训练任务管理
_active_trainers: Dict[int, Trainer] = {}


class TrainingService:
    """训练服务类"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
    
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
    
    async def start_training(self, job_id: int):
        """启动训练 (在后台线程中运行)"""
        job = await self.get_job_by_id(job_id)
        if not job:
            raise ValueError(f"任务不存在: {job_id}")
        
        if job.status != "pending":
            raise ValueError(f"任务状态无效: {job.status}")
        
        # 更新状态
        job.status = "running"
        job.started_at = datetime.utcnow()
        await self.db.commit()
        
        # 在后台线程中运行训练
        thread = threading.Thread(
            target=self._run_training_sync,
            args=(job_id,),
            daemon=True
        )
        thread.start()
        
        logger.info(f"训练任务已启动: {job_id}")
    
    def _run_training_sync(self, job_id: int):
        """同步训练函数 (在线程中运行)"""
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            loop.run_until_complete(self._run_training(job_id))
        except Exception as e:
            logger.error(f"训练失败: {e}")
        finally:
            loop.close()
    
    async def _run_training(self, job_id: int):
        """执行训练"""
        from app.models.database import async_session
        
        async with async_session() as db:
            try:
                # 获取任务
                job = await db.get(TrainingJob, job_id)
                dataset = await db.get(Dataset, job.dataset_id)
                
                if not job or not dataset:
                    return
                
                params = HyperParameters(**job.hyperparameters)
                
                # 加载数据
                data_manager = DataManager(
                    file_path=dataset.file_path,
                    text_column=dataset.text_column,
                    label_column=dataset.label_column,
                    file_format=dataset.file_format,
                )
                
                is_bert = job.model_type == "bert"
                
                # 准备 tokenizer 或 vocab
                tokenizer = None
                vocab = None
                
                if is_bert:
                    tokenizer = AutoTokenizer.from_pretrained(settings.BERT_MODEL_NAME)
                
                # 创建数据加载器
                train_loader, val_loader, test_loader, vocab = data_manager.create_dataloaders(
                    train_ratio=params.train_ratio,
                    val_ratio=params.val_ratio,
                    batch_size=params.batch_size,
                    max_length=params.max_length,
                    vocab=vocab,
                    tokenizer=tokenizer,
                    is_bert=is_bert,
                )
                
                # 创建模型配置
                model_config = ModelConfig(
                    num_classes=data_manager.num_classes,
                    labels=data_manager.labels,
                    max_length=params.max_length,
                    vocab_size=vocab.size if vocab else 30000,
                    embedding_dim=params.embedding_dim,
                    num_filters=params.num_filters,
                    filter_sizes=params.filter_sizes,
                    dropout=params.dropout,
                    bert_model_name=settings.BERT_MODEL_NAME,
                )
                
                # 创建模型
                model = create_model(job.model_type, model_config)
                
                # 训练配置
                train_config = TrainingConfig(
                    epochs=params.epochs,
                    batch_size=params.batch_size,
                    learning_rate=params.learning_rate,
                    optimizer=params.optimizer,
                    save_dir=f"{settings.MODELS_DIR}/job_{job_id}",
                    log_dir=settings.LOGS_DIR,
                )
                
                # 创建训练器
                trainer = Trainer(model, train_config)
                _active_trainers[job_id] = trainer
                
                # 设置日志
                log_dir = trainer.setup_logging(job_id)
                job.log_dir = log_dir
                await db.commit()
                
                # 创建同步进度回调函数
                def progress_callback(state: TrainingState):
                    """同步回调：使用新的事件循环更新进度"""
                    self._sync_update_progress(job_id, state)
                
                # 训练 (使用进度回调实时更新)
                state = trainer.train(train_loader, val_loader, progress_callback)
                
                # 保存模型
                model_path = Path(train_config.save_dir) / "final.pt"
                model.save(str(model_path))
                
                # 保存词汇表
                vocab_path = None
                if vocab:
                    vocab_path = Path(train_config.save_dir) / "vocab.json"
                    vocab.save(str(vocab_path))
                
                # 创建已训练模型记录
                trained_model = TrainedModel(
                    training_job_id=job_id,
                    dataset_id=dataset.id,
                    name=job.model_name,
                    model_type=job.model_type,
                    model_path=str(model_path),
                    vocab_path=str(vocab_path) if vocab_path else None,
                    file_size=model_path.stat().st_size,
                    labels=data_manager.labels,
                    num_classes=data_manager.num_classes,
                    test_accuracy=state.best_val_accuracy,
                )
                db.add(trained_model)
                
                # 更新任务状态
                job.status = "completed"
                job.completed_at = datetime.utcnow()
                job.training_history = state.history
                job.val_accuracy = state.best_val_accuracy
                
                await db.commit()
                logger.info(f"训练完成: {job_id}")
                
            except Exception as e:
                logger.error(f"训练错误: {e}")
                job = await db.get(TrainingJob, job_id)
                if job:
                    job.status = "failed"
                    job.error_message = str(e)
                    job.completed_at = datetime.utcnow()
                    await db.commit()
            finally:
                if job_id in _active_trainers:
                    del _active_trainers[job_id]
    
    def _sync_update_progress(self, job_id: int, state: TrainingState):
        """同步更新训练进度到数据库 (用于回调)"""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        
        try:
            # 使用同步引擎进行更新
            sync_url = settings.DATABASE_URL.replace("+aiosqlite", "")
            engine = create_engine(sync_url)
            
            with Session(engine) as session:
                job = session.get(TrainingJob, job_id)
                if job:
                    job.current_epoch = state.current_epoch
                    job.current_step = state.current_step
                    job.total_steps = state.total_steps
                    job.train_loss = state.train_loss
                    job.train_accuracy = state.train_accuracy
                    job.val_loss = state.val_loss
                    job.val_accuracy = state.val_accuracy
                    job.training_history = state.history
                    session.commit()
                    logger.debug(f"训练进度已更新: Job {job_id}, Epoch {state.current_epoch}/{state.total_epochs}")
            
            engine.dispose()
        except Exception as e:
            logger.warning(f"更新训练进度失败: {e}")
    
    async def stop_training(self, job_id: int) -> bool:
        """停止训练"""
        if job_id in _active_trainers:
            _active_trainers[job_id].stop()
            
            job = await self.get_job_by_id(job_id)
            if job:
                job.status = "cancelled"
                job.completed_at = datetime.utcnow()
                await self.db.commit()
            
            logger.info(f"训练已停止: {job_id}")
            return True
        return False
    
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
