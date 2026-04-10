"""
训练进程模块 - 在独立进程中执行训练任务
通过 JSON 文件与主进程通信进度
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import torch
from loguru import logger

# 添加项目根目录到路径
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import Settings


@dataclass
class ProgressInfo:
    """训练进度信息 - 用于 JSON 文件通信"""
    task_id: int
    epoch: int
    total_epochs: int
    current_step: int
    total_steps: int
    train_loss: float
    train_accuracy: float
    val_loss: Optional[float] = None
    val_accuracy: Optional[float] = None
    best_val_accuracy: float = 0.0
    status: str = "running"  # running, completed, failed, cancelled
    error_message: Optional[str] = None
    history: list = None
    
    def __post_init__(self):
        if self.history is None:
            self.history = []
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProgressInfo":
        """从字典创建"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def get_stop_flag_path(task_id: int, data_dir: str) -> Path:
    """获取停止标志文件路径"""
    return Path(data_dir) / f"training_{task_id}_stop.flag"


def check_stop_flag(task_id: int, data_dir: str) -> bool:
    """检查是否存在停止标志文件"""
    return get_stop_flag_path(task_id, data_dir).exists()


def remove_stop_flag(task_id: int, data_dir: str):
    """移除停止标志文件"""
    try:
        flag_path = get_stop_flag_path(task_id, data_dir)
        if flag_path.exists():
            flag_path.unlink()
    except Exception:
        pass


def get_progress_file_path(task_id: int, data_dir: str) -> Path:
    """获取进度文件路径"""
    return Path(data_dir) / f"training_{task_id}_progress.json"


def write_progress(progress: ProgressInfo, data_dir: str):
    """写入进度到 JSON 文件"""
    progress_file = get_progress_file_path(progress.task_id, data_dir)
    try:
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress.to_dict(), f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"写入进度文件失败: {e}")


def read_progress(task_id: int, data_dir: str) -> Optional[ProgressInfo]:
    """从 JSON 文件读取进度"""
    progress_file = get_progress_file_path(task_id, data_dir)
    if not progress_file.exists():
        return None
    try:
        with open(progress_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return ProgressInfo.from_dict(data)
    except Exception as e:
        logger.error(f"读取进度文件失败: {e}")
        return None


def cleanup_progress_file(task_id: int, data_dir: str):
    """清理进度文件"""
    progress_file = get_progress_file_path(task_id, data_dir)
    try:
        if progress_file.exists():
            progress_file.unlink()
            logger.info(f"已清理进度文件: {progress_file}")
    except Exception as e:
        logger.warning(f"清理进度文件失败: {e}")


def training_process_entry(
    job_id: int,
    dataset_id: int,
    model_type: str,
    model_name: str,
    hyperparameters: Dict[str, Any],
    dataset_info: Dict[str, Any],
    data_dir: str,
    models_dir: str,
    logs_dir: str,
    bert_model_name: str,
    db_url: str,
):
    """
    训练进程入口函数 - 在独立进程中执行
    
    Args:
        job_id: 训练任务 ID
        dataset_id: 数据集 ID
        model_type: 模型类型 (fasttext, textcnn, bert)
        model_name: 模型名称
        hyperparameters: 超参数字典
        dataset_info: 数据集信息字典
        data_dir: 数据目录路径
        models_dir: 模型保存目录路径
        logs_dir: 日志目录路径
        bert_model_name: BERT 模型名称
        db_url: 数据库 URL
    """
    # 配置日志
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO"
    )
    
    logger.info(f"训练进程启动: job_id={job_id}, model_type={model_type}")
    
    # 初始化进度
    progress = ProgressInfo(
        task_id=job_id,
        epoch=0,
        total_epochs=hyperparameters.get('epochs', 10),
        current_step=0,
        total_steps=0,
        train_loss=0.0,
        train_accuracy=0.0,
        status="running"
    )
    write_progress(progress, data_dir)
    
    try:
        # 延迟导入，避免在进程启动时就加载所有依赖
        from transformers import AutoTokenizer
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        
        # 导入训练相关模块
        from app.ml import create_model, MODEL_REGISTRY, ModelConfig
        from app.ml.trainer import Trainer, TrainingConfig, TrainingState
        from app.ml.data_loader import DataManager
        from app.ml.vocab import Vocabulary
        from app.models.training import TrainingJob, TrainedModel
        
        # 创建同步数据库会话
        sync_url = db_url.replace("+aiosqlite", "")
        engine = create_engine(sync_url)
        
        with Session(engine) as db:
            # 获取任务和数据集信息
            job = db.get(TrainingJob, job_id)
            if not job:
                raise ValueError(f"任务不存在: {job_id}")
            
            # 准备超参数
            epochs = hyperparameters.get('epochs', 10)
            batch_size = hyperparameters.get('batch_size', 32)
            learning_rate = hyperparameters.get('learning_rate', 0.001)
            optimizer = hyperparameters.get('optimizer', 'adam')
            max_length = hyperparameters.get('max_length', 128)
            train_ratio = hyperparameters.get('train_ratio', 0.8)
            val_ratio = hyperparameters.get('val_ratio', 0.1)
            embedding_dim = hyperparameters.get('embedding_dim', 128)
            num_filters = hyperparameters.get('num_filters', 100)
            filter_sizes = hyperparameters.get('filter_sizes', [2, 3, 4])
            dropout = hyperparameters.get('dropout', 0.5)
            
            # 加载数据
            data_manager = DataManager(
                file_path=dataset_info['file_path'],
                text_column=dataset_info['text_column'],
                label_column=dataset_info['label_column'],
                file_format=dataset_info['file_format'],
            )
            
            is_bert = model_type == "bert"
            
            # 准备 tokenizer 或 vocab
            tokenizer = None
            vocab = None
            
            if is_bert:
                tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
            
            # 创建数据加载器
            train_loader, val_loader, test_loader, vocab = data_manager.create_dataloaders(
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                batch_size=batch_size,
                max_length=max_length,
                vocab=vocab,
                tokenizer=tokenizer,
                is_bert=is_bert,
            )
            
            # 更新总步数
            progress.total_steps = len(train_loader) * epochs
            write_progress(progress, data_dir)
            
            # 创建模型配置
            model_config = ModelConfig(
                num_classes=data_manager.num_classes,
                labels=data_manager.labels,
                max_length=max_length,
                vocab_size=vocab.size if vocab else 30000,
                embedding_dim=embedding_dim,
                num_filters=num_filters,
                filter_sizes=filter_sizes,
                dropout=dropout,
                bert_model_name=bert_model_name,
            )
            
            # 创建模型
            model = create_model(model_type, model_config)
            
            # 训练配置
            save_dir = f"{models_dir}/job_{job_id}"
            train_config = TrainingConfig(
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                optimizer=optimizer,
                save_dir=save_dir,
                log_dir=logs_dir,
            )
            
            # 创建训练器
            trainer = Trainer(model, train_config)
            
            # 设置日志
            log_dir = trainer.setup_logging(job_id)
            job.log_dir = log_dir
            db.commit()
            
            # 创建进度回调函数
            def progress_callback(state: TrainingState):
                """进度回调 - 写入 JSON 文件并检查停止标志"""
                # 检查停止标志
                if check_stop_flag(job_id, data_dir):
                    logger.info(f"检测到停止标志，正在停止训练: {job_id}")
                    trainer.stop()
                    progress.status = "cancelled"
                    write_progress(progress, data_dir)
                    return
                
                progress.epoch = state.current_epoch
                progress.total_epochs = state.total_epochs
                progress.current_step = state.current_step
                progress.total_steps = state.total_steps
                progress.train_loss = state.train_loss
                progress.train_accuracy = state.train_accuracy
                progress.val_loss = state.val_loss
                progress.val_accuracy = state.val_accuracy
                progress.best_val_accuracy = state.best_val_accuracy
                progress.status = "running"
                progress.history = state.history
                write_progress(progress, data_dir)
            
            # 训练
            state = trainer.train(train_loader, val_loader, progress_callback)
            
            # 检查是否因停止标志而停止
            if check_stop_flag(job_id, data_dir):
                progress.status = "cancelled"
                job.status = "cancelled"
                db.commit()
                remove_stop_flag(job_id, data_dir)
                logger.info(f"训练已取消: {job_id}")
                return
            
            # 保存模型
            model_path = Path(save_dir) / "final.pt"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(model_path))
            
            # 保存词汇表
            vocab_path = None
            if vocab:
                vocab_path = Path(save_dir) / "vocab.json"
                vocab.save(str(vocab_path))
            
            # 创建已训练模型记录
            trained_model = TrainedModel(
                training_job_id=job_id,
                dataset_id=dataset_id,
                name=model_name,
                model_type=model_type,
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
            from datetime import datetime
            job.completed_at = datetime.utcnow()
            job.training_history = state.history
            job.val_accuracy = state.best_val_accuracy
            
            db.commit()
            
            # 更新最终进度
            progress.status = "completed"
            progress.epoch = state.current_epoch
            progress.val_accuracy = state.best_val_accuracy
            write_progress(progress, data_dir)
            
            logger.info(f"训练完成: job_id={job_id}, best_val_acc={state.best_val_accuracy:.4f}")
            
        engine.dispose()
        
    except Exception as e:
        logger.error(f"训练进程错误: {e}")
        import traceback
        logger.error(traceback.format_exc())
        
        # 更新进度为失败状态
        progress.status = "failed"
        progress.error_message = str(e)
        write_progress(progress, data_dir)
        
        # 更新数据库状态
        try:
            from sqlalchemy import create_engine
            from sqlalchemy.orm import Session
            from app.models.training import TrainingJob
            from datetime import datetime
            
            sync_url = db_url.replace("+aiosqlite", "")
            engine = create_engine(sync_url)
            with Session(engine) as db:
                job = db.get(TrainingJob, job_id)
                if job:
                    job.status = "failed"
                    job.error_message = str(e)
                    job.completed_at = datetime.utcnow()
                    db.commit()
            engine.dispose()
        except Exception as db_err:
            logger.error(f"更新数据库失败状态失败: {db_err}")
        
        raise


if __name__ == "__main__":
    # 测试代码
    print("Training process module loaded successfully")
