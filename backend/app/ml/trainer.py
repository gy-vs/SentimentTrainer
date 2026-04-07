"""训练器"""

import os
import time
import csv
from pathlib import Path
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam, SGD, AdamW
from torch.utils.tensorboard import SummaryWriter
from loguru import logger

from .base import BaseTextClassifier, ModelConfig


@dataclass
class TrainingConfig:
    """训练配置"""
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 0.001
    optimizer: str = "adam"  # adam, sgd, adamw
    weight_decay: float = 0.01
    warmup_steps: int = 0
    max_grad_norm: float = 1.0
    
    # 早停
    early_stopping: bool = True
    patience: int = 3
    
    # 保存
    save_dir: str = "./models"
    save_best: bool = True
    
    # 日志
    log_dir: str = "./logs"
    log_interval: int = 10  # 每 N 步记录一次


@dataclass
class TrainingState:
    """训练状态"""
    current_epoch: int = 0
    total_epochs: int = 0
    current_step: int = 0
    total_steps: int = 0
    train_loss: float = 0.0
    train_accuracy: float = 0.0
    val_loss: Optional[float] = None
    val_accuracy: Optional[float] = None
    best_val_accuracy: float = 0.0
    is_best: bool = False
    should_stop: bool = False
    history: List[Dict] = field(default_factory=list)


class Trainer:
    """模型训练器"""
    
    def __init__(
        self,
        model: BaseTextClassifier,
        config: TrainingConfig,
        device: str = "auto",
    ):
        self.model = model
        self.config = config
        
        # 设备
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        
        # 优化器
        self.optimizer = self._create_optimizer()
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 训练状态
        self.state = TrainingState()
        
        # TensorBoard
        self.writer: Optional[SummaryWriter] = None
        
        # CSV 日志
        self.csv_path: Optional[str] = None
        
        # 回调
        self.callbacks: List[Callable] = []
        
        # 停止标志
        self._stop_requested = False
    
    def _create_optimizer(self):
        """创建优化器"""
        params = filter(lambda p: p.requires_grad, self.model.parameters())
        
        if self.config.optimizer == "adam":
            return Adam(params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        elif self.config.optimizer == "sgd":
            return SGD(params, lr=self.config.learning_rate, momentum=0.9, weight_decay=self.config.weight_decay)
        elif self.config.optimizer == "adamw":
            return AdamW(params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        else:
            raise ValueError(f"不支持的优化器: {self.config.optimizer}")
    
    def setup_logging(self, job_id: int):
        """设置日志"""
        # TensorBoard
        log_dir = Path(self.config.log_dir) / f"job_{job_id}"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))
        
        # CSV 日志
        self.csv_path = log_dir / "training_log.csv"
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "step", "train_loss", "train_accuracy",
                "val_loss", "val_accuracy", "learning_rate", "timestamp"
            ])
        
        logger.info(f"日志目录: {log_dir}")
        return str(log_dir)
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        progress_callback: Optional[Callable[[TrainingState], None]] = None,
    ) -> TrainingState:
        """训练模型"""
        
        self.state.total_epochs = self.config.epochs
        self.state.total_steps = len(train_loader) * self.config.epochs
        
        no_improve_count = 0
        
        for epoch in range(self.config.epochs):
            if self._stop_requested:
                logger.info("训练已停止")
                self.state.should_stop = True
                break
            
            self.state.current_epoch = epoch + 1
            
            # 训练一个 epoch
            train_loss, train_acc = self._train_epoch(train_loader, progress_callback)
            self.state.train_loss = train_loss
            self.state.train_accuracy = train_acc
            
            # 验证
            val_loss, val_acc = self._validate(val_loader)
            self.state.val_loss = val_loss
            self.state.val_accuracy = val_acc
            
            # 记录历史
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
            self.state.history.append(epoch_record)
            
            # TensorBoard
            if self.writer:
                self.writer.add_scalars("Loss", {
                    "train": train_loss,
                    "val": val_loss,
                }, epoch + 1)
                self.writer.add_scalars("Accuracy", {
                    "train": train_acc,
                    "val": val_acc,
                }, epoch + 1)
            
            # 检查是否是最佳模型
            if val_acc > self.state.best_val_accuracy:
                self.state.best_val_accuracy = val_acc
                self.state.is_best = True
                no_improve_count = 0
                
                # 保存最佳模型
                if self.config.save_best:
                    self._save_checkpoint("best")
            else:
                self.state.is_best = False
                no_improve_count += 1
            
            # 日志
            logger.info(
                f"Epoch {epoch + 1}/{self.config.epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
                f"{' (Best)' if self.state.is_best else ''}"
            )
            
            # 回调
            if progress_callback:
                progress_callback(self.state)
            
            # 早停
            if self.config.early_stopping and no_improve_count >= self.config.patience:
                logger.info(f"早停: {self.config.patience} 个 epoch 没有改善")
                break
        
        # 关闭 TensorBoard
        if self.writer:
            self.writer.close()
        
        return self.state
    
    def _train_epoch(
        self,
        train_loader: DataLoader,
        progress_callback: Optional[Callable] = None,
    ) -> tuple:
        """训练一个 epoch"""
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(train_loader):
            if self._stop_requested:
                break
            
            self.state.current_step += 1
            
            # 移动数据到设备
            batch = {k: v.to(self.device) for k, v in batch.items()}
            labels = batch.pop("labels")
            
            # 前向传播
            self.optimizer.zero_grad()
            logits = self.model(**batch)
            loss = self.criterion(logits, labels)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm
                )
            
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            # 定期记录
            if batch_idx % self.config.log_interval == 0 and self.writer:
                self.writer.add_scalar(
                    "Train/Loss_step",
                    loss.item(),
                    self.state.current_step
                )
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _validate(self, val_loader: DataLoader) -> tuple:
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                labels = batch.pop("labels")
                
                logits = self.model(**batch)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _save_checkpoint(self, name: str):
        """保存检查点"""
        save_dir = Path(self.config.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        path = save_dir / f"{name}.pt"
        self.model.save(str(path))
        logger.info(f"模型已保存: {path}")
    
    def stop(self):
        """请求停止训练"""
        self._stop_requested = True
        logger.info("收到停止请求")
    
    def get_progress(self) -> Dict[str, Any]:
        """获取训练进度"""
        total_steps = self.state.total_steps or 1
        return {
            "current_epoch": self.state.current_epoch,
            "total_epochs": self.state.total_epochs,
            "current_step": self.state.current_step,
            "total_steps": total_steps,
            "progress_percent": (self.state.current_step / total_steps) * 100,
            "train_loss": self.state.train_loss,
            "train_accuracy": self.state.train_accuracy,
            "val_loss": self.state.val_loss,
            "val_accuracy": self.state.val_accuracy,
            "best_val_accuracy": self.state.best_val_accuracy,
            "history": self.state.history,
        }
