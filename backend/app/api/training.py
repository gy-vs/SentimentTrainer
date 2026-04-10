"""训练 API 路由"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.models.database import get_db
from app.services.training_service import TrainingService
from app.schemas.training import (
    TrainingJobCreate,
    TrainingJobResponse,
    TrainingJobProgress,
)

router = APIRouter()


async def get_training_service(
    request: Request,
    db: AsyncSession = Depends(get_db)
) -> TrainingService:
    """依赖注入：获取带进程池的训练服务"""
    process_pool = request.app.state.process_pool
    return TrainingService(db, process_pool)


@router.get("", response_model=List[TrainingJobResponse])
async def list_training_jobs(
    status: Optional[str] = None,
    page: int = 1,
    page_size: int = 10,
    service: TrainingService = Depends(get_training_service)
):
    """获取训练任务列表"""
    jobs = await service.get_all_jobs(status, page, page_size)
    return jobs


@router.post("", response_model=TrainingJobResponse)
async def create_training_job(
    request: TrainingJobCreate,
    service: TrainingService = Depends(get_training_service)
):
    """创建并启动训练任务
    
    直接提交训练任务到进程池（提交操作本身非阻塞），ValueError包括：
    - 训练队列已满（最大同时2个并发）
    - 数据集不存在
    - 任务状态无效
    """
    try:
        job = await service.create_job(request)
        # 提交训练任务到进程池（仅提交，不阻塞）
        # 队列已满会抛出 ValueError，被捕获并返回 400 错误
        await service.start_training(job.id)
        return job
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{job_id}", response_model=TrainingJobResponse)
async def get_training_job(
    job_id: int,
    service: TrainingService = Depends(get_training_service)
):
    """获取训练任务详情"""
    job = await service.get_job_by_id(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job


@router.get("/{job_id}/progress", response_model=TrainingJobProgress)
async def get_training_progress(
    job_id: int,
    service: TrainingService = Depends(get_training_service)
):
    """获取训练进度
    
    从 JSON 进度文件同步最新状态到数据库后返回
    """
    # 从文件同步进度到数据库（进程池中的训练进程通过文件通信）
    await service.sync_job_progress(job_id)
    
    job = await service.get_job_by_id(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    total_steps = job.total_steps or 1
    progress_percent = (job.current_step / total_steps) * 100 if total_steps > 0 else 0
    
    return TrainingJobProgress(
        job_id=job.id,
        status=job.status,
        current_epoch=job.current_epoch,
        total_epochs=job.total_epochs,
        current_step=job.current_step,
        total_steps=job.total_steps,
        progress_percent=progress_percent,
        train_loss=job.train_loss,
        train_accuracy=job.train_accuracy,
        val_loss=job.val_loss,
        val_accuracy=job.val_accuracy,
        history=job.training_history or [],
        error_message=job.error_message,
    )


@router.post("/{job_id}/stop")
async def stop_training(
    job_id: int,
    service: TrainingService = Depends(get_training_service)
):
    """停止训练任务"""
    success = await service.stop_training(job_id)
    if not success:
        raise HTTPException(status_code=404, detail="任务不存在或已完成")
    return {"message": "已发送停止请求", "job_id": job_id}
