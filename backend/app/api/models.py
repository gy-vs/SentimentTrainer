"""模型 API 路由"""

from typing import List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.training_service import TrainingService
from app.schemas.training import TrainedModelResponse

router = APIRouter()


async def get_training_service(db: AsyncSession = Depends(get_db)) -> TrainingService:
    return TrainingService(db)


@router.get("", response_model=List[TrainedModelResponse])
async def list_models(
    service: TrainingService = Depends(get_training_service)
):
    """获取已训练模型列表"""
    models = await service.get_all_models()
    return models


@router.get("/default", response_model=TrainedModelResponse)
async def get_default_model(
    service: TrainingService = Depends(get_training_service)
):
    """获取默认模型"""
    model = await service.get_default_model()
    if not model:
        raise HTTPException(status_code=404, detail="没有可用的模型")
    return model


@router.get("/{model_id}", response_model=TrainedModelResponse)
async def get_model(
    model_id: int,
    service: TrainingService = Depends(get_training_service)
):
    """获取模型详情"""
    model = await service.get_model_by_id(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="模型不存在")
    return model


@router.post("/{model_id}/set-default")
async def set_default_model(
    model_id: int,
    service: TrainingService = Depends(get_training_service)
):
    """设置默认模型"""
    success = await service.set_default_model(model_id)
    if not success:
        raise HTTPException(status_code=404, detail="模型不存在")
    return {"message": "已设置为默认模型", "model_id": model_id}


@router.delete("/{model_id}")
async def delete_model(
    model_id: int,
    service: TrainingService = Depends(get_training_service)
):
    """删除模型"""
    model = await service.get_model_by_id(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="模型不存在")
    
    # 删除模型文件和数据库记录
    success = await service.delete_model(model_id)
    if not success:
        raise HTTPException(status_code=500, detail="删除模型失败")
    
    return {"message": "模型已删除", "model_id": model_id}
