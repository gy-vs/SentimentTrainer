"""训练进程入口函数 - 训练工作进程"""

import json
import sys
from pathlib import Path
from datetime import datetime

# 需要先初始化配置
from app.core.config import settings

def _write_progress(task_id, progress_data):
    """写入进度到 JSON 文件"""
    progress_file = Path(settings.DATA_DIR) / f"training_{task_id}_progress.json"
    try:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, indent=2, default=str)
    except Exception as e:
        print(f"写入进度失败: {e}", file=sys.stderr)

def run_training_process(job_id: int):
    """
    训练进程入口函数 - 在独立进程中运行
    此函数必须是模块级函数，以便被 ProcessPoolExecutor pickle
    """
    import asyncio
    from loguru import logger
    
    # 配置日志
    logger.remove()
    logger.add(
        sys.stdout,
        format=f"[Job {job_id}] <green>{{time:YYYY-MM-DD HH:mm:ss}}</green> | <level>{{level: <8}}</level> | <cyan>{{name}}</cyan>:<cyan>{{function}}</cyan>:<cyan>{{line}}</cyan> - <level>{{message}}</level>",
        level="DEBUG" if settings.DEBUG else "INFO"
    )
    
    logger.info(f"开始训练进程: {job_id}")
    
    # 更新初始进度
    _write_progress(job_id, {
        "task_id": job_id,
        "epoch": 0,
        "total_epochs": 0,
        "train_loss": 0.0,
        "val_accuracy": None,
        "status": "preparing"
    })
    
    async def _async_training():
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from transformers import AutoTokenizer
        
        from app.models.dataset import Dataset
        from app.models.training import TrainingJob, TrainedModel
        from app.schemas.training import HyperParameters
        from app.ml import create_model, ModelConfig
        from app.ml.trainer import Trainer, TrainingConfig, TrainingState
        from app.ml.data_loader import DataManager
        from app.ml.vocab import Vocabulary
        
        # 使用同步引擎
        sync_url = settings.DATABASE_URL.replace("+aiosqlite", "")
        engine = create_engine(sync_url)
        
        try:
            with Session(engine) as session:
                # 获取任务
                job = session.get(TrainingJob, job_id)
                if not job:
                    logger.error(f"任务不存在: {job_id}")
                    _write_progress(job_id, {
                        "task_id": job_id, "epoch": 0, "total_epochs": 0,
                        "train_loss": 0.0, "val_accuracy": None, "status": "failed"
                    })
                    return
                
                dataset = session.get(Dataset, job.dataset_id)
                if not dataset:
                    logger.error(f"数据集不存在")
                    job.status = "failed"
                    job.error_message = "数据集不存在"
                    job.completed_at = datetime.utcnow()
                    session.commit()
                    _write_progress(job_id, {
                        "task_id": job_id, "epoch": 0, "total_epochs": 0,
                        "train_loss": 0.0, "val_accuracy": None, "status": "failed"
                    })
                    return
                
                params = HyperParameters(**job.hyperparameters)
                
                # 更新状态
                _write_progress(job_id, {
                    "task_id": job_id,
                    "epoch": 0,
                    "total_epochs": params.epochs,
                    "train_loss": 0.0,
                    "val_accuracy": None,
                    "status": "loading_data"
                })
                
                # 加载数据
                data_manager = DataManager(
                    file_path=dataset.file_path,
                    text_column=dataset.text_column,
                    label_column=dataset.label_column,
                    file_format=dataset.file_format,
                )
                
                is_bert = job.model_type == "bert"
                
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
                
                # 设置日志
                log_dir = trainer.setup_logging(job_id)
                job.log_dir = log_dir
                session.commit()
                
                # 训练进度回调
                def progress_callback(state: TrainingState):
                    _write_progress(job_id, {
                        "task_id": job_id,
                        "epoch": state.current_epoch,
                        "total_epochs": state.total_epochs,
                        "train_loss": float(state.train_loss),
                        "val_accuracy": float(state.val_accuracy) if state.val_accuracy is not None else None,
                        "status": "training",
                        "history": state.history
                    })
                    logger.debug(f"进度: Epoch {state.current_epoch}/{state.total_epochs}, "
                                 f"Loss: {state.train_loss:.4f}, Acc: {state.val_accuracy:.4f}" if state.val_accuracy else "")
                
                logger.info("开始训练...")
                _write_progress(job_id, {
                    "task_id": job_id,
                    "epoch": 0,
                    "total_epochs": params.epochs,
                    "train_loss": 0.0,
                    "val_accuracy": None,
                    "status": "training"
                })
                
                # 训练
                state = trainer.train(train_loader, val_loader, progress_callback)
                
                # 保存模型
                model_path = Path(train_config.save_dir) / "final.pt"
                model_path.parent.mkdir(parents=True, exist_ok=True)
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
                session.add(trained_model)
                
                # 更新任务状态
                job.status = "completed"
                job.completed_at = datetime.utcnow()
                job.training_history = state.history
                job.val_accuracy = state.best_val_accuracy
                
                session.commit()
                
                _write_progress(job_id, {
                    "task_id": job_id,
                    "epoch": state.current_epoch,
                    "total_epochs": state.total_epochs,
                    "train_loss": float(state.train_loss),
                    "val_accuracy": float(state.best_val_accuracy),
                    "status": "completed"
                })
                
                logger.info(f"训练完成: {job_id}")
                
        except Exception as e:
            logger.error(f"训练错误: {e}")
            with Session(engine) as session:
                job = session.get(TrainingJob, job_id)
                if job:
                    job.status = "failed"
                    job.error_message = str(e)
                    job.completed_at = datetime.utcnow()
                    session.commit()
                    
            _write_progress(job_id, {
                "task_id": job_id,
                "epoch": 0,
                "total_epochs": 0,
                "train_loss": 0.0,
                "val_accuracy": None,
                "status": "failed"
            })
        finally:
            engine.dispose()
    
    # 运行异步训练
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_async_training())
    finally:
        loop.close()
