"""训练服务"""

import asyncio
import json
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.core.config import settings
from app.models.dataset import Dataset
from app.models.training import TrainingJob, TrainedModel
from app.schemas.training import TrainingJobCreate, HyperParameters
from app.ml import create_model, MODEL_REGISTRY, ModelConfig
from app.ml.trainer import Trainer, TrainingConfig, TrainingState
from app.ml.data_loader import DataManager
from app.ml.vocab import Vocabulary


_active_jobs: Set[int] = set()
_active_jobs_lock = threading.Lock()


def _get_progress_file_path(job_id: int) -> Path:
    """获取进度文件路径"""
    return Path(settings.DATA_DIR) / f"training_{job_id}_progress.json"


def _get_stop_file_path(job_id: int) -> Path:
    """获取停止信号文件路径"""
    return Path(settings.DATA_DIR) / f"training_{job_id}_stop"


def _write_progress(job_id: int, progress_data: Dict[str, Any]):
    """训练进程写入进度到 JSON 文件"""
    file_path = _get_progress_file_path(job_id)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(progress_data, f, indent=2, ensure_ascii=False)


def _check_stop_requested(job_id: int) -> bool:
    """检查是否请求停止训练"""
    return _get_stop_file_path(job_id).exists()


def training_worker_entrypoint(
    job_id: int,
    hyperparameters: Dict[str, Any],
    dataset_file_path: str,
    dataset_file_format: str,
    dataset_text_column: str,
    dataset_label_column: str,
    model_type: str,
    model_name: str
) -> bool:
    """
    训练工作函数（模块顶层函数，支持 ProcessPoolExecutor 序列化）
    
    训练进程独立运行，通过 JSON 文件通信进度
    """
    from transformers import AutoTokenizer
    
    try:
        # 初始化进度
        _write_progress(job_id, {
            "task_id": job_id,
            "epoch": 0,
            "total_epochs": hyperparameters["epochs"],
            "train_loss": 0.0,
            "val_accuracy": 0.0,
            "status": "running",
            "current_step": 0,
            "total_steps": 0,
        })
        
        params = HyperParameters(**hyperparameters)
        is_bert = model_type == "bert"
        
        # 加载数据
        data_manager = DataManager(
            file_path=dataset_file_path,
            text_column=dataset_text_column,
            label_column=dataset_label_column,
            file_format=dataset_file_format,
        )
        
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
        model = create_model(model_type, model_config)
        
        # 训练配置
        save_dir = Path(f"{settings.MODELS_DIR}/job_{job_id}")
        save_dir.mkdir(parents=True, exist_ok=True)
        
        train_config = TrainingConfig(
            epochs=params.epochs,
            batch_size=params.batch_size,
            learning_rate=params.learning_rate,
            optimizer=params.optimizer,
            save_dir=str(save_dir),
            log_dir=settings.LOGS_DIR,
        )
        
        # 创建训练器
        trainer = Trainer(model, train_config)
        
        # 训练进度回调
        def progress_callback(state: TrainingState):
            if _check_stop_requested(job_id):
                trainer.stop()
            
            _write_progress(job_id, {
                "task_id": job_id,
                "epoch": state.current_epoch,
                "total_epochs": state.total_epochs,
                "train_loss": state.train_loss,
                "val_accuracy": state.val_accuracy,
                "status": "running",
                "current_step": state.current_step,
                "total_steps": state.total_steps,
                "train_accuracy": state.train_accuracy,
                "val_loss": state.val_loss,
                "history": state.history,
            })
        
        # 开始训练
        state = trainer.train(train_loader, val_loader, progress_callback)
        
        # 检查是否被停止
        if _check_stop_requested(job_id):
            _write_progress(job_id, {
                "task_id": job_id,
                "epoch": state.current_epoch,
                "total_epochs": state.total_epochs,
                "train_loss": state.train_loss,
                "val_accuracy": state.val_accuracy,
                "status": "cancelled",
                "current_step": state.current_step,
                "total_steps": state.total_steps,
            })
            # 清理停止信号文件
            _get_stop_file_path(job_id).unlink(missing_ok=True)
            return True
        
        # 训练完成 - 保存模型
        model_path = save_dir / "final.pt"
        model.save(str(model_path))
        
        vocab_path = None
        if vocab:
            vocab_path = save_dir / "vocab.json"
            vocab.save(str(vocab_path))
        
        # 最终进度
        _write_progress(job_id, {
            "task_id": job_id,
            "epoch": state.current_epoch,
            "total_epochs": state.total_epochs,
            "train_loss": state.train_loss,
            "val_accuracy": state.best_val_accuracy,
            "status": "completed",
            "current_step": state.current_step,
            "total_steps": state.total_steps,
            "train_accuracy": state.train_accuracy,
            "val_loss": state.val_loss,
            "history": state.history,
            "model_path": str(model_path),
            "vocab_path": str(vocab_path) if vocab_path else None,
            "file_size": model_path.stat().st_size,
            "labels": data_manager.labels,
            "num_classes": data_manager.num_classes,
            "test_accuracy": state.best_val_accuracy,
        })
        
        return True
        
    except Exception as e:
        logger.error(f"训练进程错误 (Job {job_id}): {e}")
        _write_progress(job_id, {
            "task_id": job_id,
            "epoch": 0,
            "total_epochs": hyperparameters["epochs"],
            "train_loss": 0.0,
            "val_accuracy": 0.0,
            "status": "failed",
            "error": str(e),
        })
        return False


class TrainingService:
    """训练服务类"""
    
    def __init__(self, db: AsyncSession, process_pool: Optional[ProcessPoolExecutor] = None):
        self.db = db
        self.process_pool = process_pool
    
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
        """提交训练任务到进程池执行"""
        if not self.process_pool:
            raise RuntimeError("进程池未初始化")
        
        # 检查并发限制（最多同时2个训练任务）
        with _active_jobs_lock:
            if len(_active_jobs) >= 2:
                raise ValueError("训练队列已满，请稍后再试")
            
            if job_id in _active_jobs:
                raise ValueError(f"任务 {job_id} 已在训练中")
            
            _active_jobs.add(job_id)
        
        try:
            job = await self.get_job_by_id(job_id)
            if not job:
                with _active_jobs_lock:
                    _active_jobs.discard(job_id)
                raise ValueError(f"任务不存在: {job_id}")
            
            if job.status != "pending":
                with _active_jobs_lock:
                    _active_jobs.discard(job_id)
                raise ValueError(f"任务状态无效: {job.status}")
            
            dataset = await self.db.get(Dataset, job.dataset_id)
            if not dataset:
                with _active_jobs_lock:
                    _active_jobs.discard(job_id)
                raise ValueError(f"数据集不存在")
            
            job.status = "running"
            job.started_at = datetime.utcnow()
            await self.db.commit()
            
            # 提交训练任务到进程池
            # 捕获当前 asyncio 事件循环，用于在同步回调(_task_done)中调用异步方法(sync_job_progress)
            import asyncio
            try:
                async_loop = asyncio.get_running_loop()
            except RuntimeError:
                async_loop = asyncio.new_event_loop()
            training_service_self = self
            
            def _task_done(future):
                """任务完成回调 - 同步线程安全调用异步同步方法"""
                with _active_jobs_lock:
                    _active_jobs.discard(job_id)
                try:
                    result = future.result()
                    logger.info(f"训练进程完成: Job {job_id}, result={result}")
                except Exception as e:
                    logger.error(f"训练进程异常: Job {job_id}, {e}")
                
                # 任务完成/失败/取消后自动同步 JSON 进度文件状态到数据库
                # 避免任务永久 "running"
                try:
                    asyncio.run_coroutine_threadsafe(
                        training_service_self.sync_job_progress(job_id),
                        async_loop
                    )
                    logger.info(f"已调度数据库状态同步: Job {job_id}")
                except Exception as sync_err:
                    logger.warning(f"调度数据库状态同步失败: {sync_err}")
            
            future = self.process_pool.submit(
                training_worker_entrypoint,
                job_id,
                job.hyperparameters,
                dataset.file_path,
                dataset.file_format,
                dataset.text_column,
                dataset.label_column,
                job.model_type,
                job.model_name
            )
            future.add_done_callback(_task_done)
            
            logger.info(f"训练任务已提交到进程池: {job_id}")
            
        except Exception as e:
            with _active_jobs_lock:
                _active_jobs.discard(job_id)
            raise
    
    async def sync_job_progress(self, job_id: int) -> bool:
        """
        从进度文件同步训练进度到数据库
        主进程调用此方法来更新数据库中训练任务状态
        """
        progress_file = _get_progress_file_path(job_id)
        if not progress_file.exists():
            return False
        
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                progress = json.load(f)
        except Exception as e:
            logger.warning(f"读取进度文件失败: {e}")
            return False
        
        job = await self.get_job_by_id(job_id)
        if not job:
            return False
        
        status = progress.get("status", job.status)
        job.current_epoch = progress.get("epoch", job.current_epoch)
        job.current_step = progress.get("current_step", job.current_step)
        job.total_steps = progress.get("total_steps", job.total_steps)
        job.train_loss = progress.get("train_loss", job.train_loss)
        job.train_accuracy = progress.get("train_accuracy", job.train_accuracy)
        job.val_loss = progress.get("val_loss", job.val_loss)
        job.val_accuracy = progress.get("val_accuracy", job.val_accuracy)
        job.training_history = progress.get("history", job.training_history)
        
        if status in ["completed", "failed", "cancelled"] and job.status == "running":
            job.status = status
            job.completed_at = datetime.utcnow()
            
            if status == "completed":
                job.val_accuracy = progress.get("test_accuracy", job.val_accuracy)
                
                trained_model = TrainedModel(
                    training_job_id=job_id,
                    dataset_id=job.dataset_id,
                    name=job.model_name,
                    model_type=job.model_type,
                    model_path=progress.get("model_path"),
                    vocab_path=progress.get("vocab_path"),
                    file_size=progress.get("file_size", 0),
                    labels=progress.get("labels", []),
                    num_classes=progress.get("num_classes", 2),
                    test_accuracy=progress.get("test_accuracy", 0.0),
                )
                self.db.add(trained_model)
            
            elif status == "failed":
                job.error_message = progress.get("error", "训练失败")
        
        await self.db.commit()
        return True
    
    async def stop_training(self, job_id: int) -> bool:
        """停止训练（创建停止信号文件）"""
        with _active_jobs_lock:
            if job_id not in _active_jobs:
                return False
        
        # 创建停止信号文件，训练进程将检测到此文件并优雅退出
        stop_file = _get_stop_file_path(job_id)
        stop_file.parent.mkdir(parents=True, exist_ok=True)
        stop_file.touch()
        
        job = await self.get_job_by_id(job_id)
        if job:
            job.status = "cancelling"
            await self.db.commit()
        
        logger.info(f"停止信号已发送: {job_id}")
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
        """删除模型"""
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
            elif job.status in ["completed", "failed", "cancelled"]:
                model_query = select(TrainedModel).where(TrainedModel.training_job_id == job.id)
                model_result = await self.db.execute(model_query)
                model = model_result.scalar_one_or_none()
                if job.status == "completed" and not model:
                    should_delete = True
                elif job.status == "failed":
                    should_delete = True
            
            if should_delete:
                logger.warning(f"清理无效训练任务: {job.model_name} (ID: {job.id})")
                await self.db.delete(job)
                cleaned_jobs += 1
        
        await self.db.commit()
        
        if cleaned_models > 0 or cleaned_jobs > 0:
            logger.info(f"清理完成: 删除 {cleaned_models} 个无效模型, {cleaned_jobs} 个无效训练任务")
        
        return cleaned_models, cleaned_jobs
