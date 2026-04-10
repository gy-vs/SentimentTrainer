"""训练 API 路由"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Request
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


def get_training_executor(request: Request):
    """获取训练进程池执行器"""
    return request.app.state.training_executor


async def get_training_service(db: AsyncSession = Depends(get_db)) -> TrainingService:
    return TrainingService(db)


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
    service: TrainingService = Depends(get_training_service),
    executor=Depends(get_training_executor),
):
    """创建并启动训练任务"""
    try:
        job = await service.create_job(request)
        # 启动训练并检查结果
        result = await service.start_training(job.id, executor)
        if not result.get("success", True):
            # 队列已满，返回 503 服务不可用
            raise HTTPException(
                status_code=503,
                detail=result.get("message", "训练队列已满，请稍后再试")
            )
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
    """获取训练进度"""
    job = await service.get_job_by_id(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    # 如果任务正在运行，从进度文件同步最新状态
    if job.status == "running":
        await service.sync_progress_from_file(job_id)
    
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
