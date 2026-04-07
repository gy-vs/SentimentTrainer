"""数据集 API 路由"""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.models.database import get_db
from app.services.dataset_service import DatasetService
from app.schemas.dataset import (
    DatasetResponse,
    DatasetListResponse,
    DatasetPreview,
)

router = APIRouter()


async def get_dataset_service(db: AsyncSession = Depends(get_db)) -> DatasetService:
    """获取数据集服务实例"""
    return DatasetService(db)


@router.get("", response_model=DatasetListResponse)
async def list_datasets(
    page: int = 1,
    page_size: int = 10,
    service: DatasetService = Depends(get_dataset_service)
):
    """获取数据集列表"""
    datasets, total = await service.get_all(page, page_size)
    return DatasetListResponse(
        items=[service.to_response(d) for d in datasets],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/builtin", response_model=DatasetResponse)
async def get_or_create_builtin(
    service: DatasetService = Depends(get_dataset_service)
):
    """获取或创建内置示例数据集"""
    dataset = await service.create_builtin()
    return service.to_response(dataset)


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(
    dataset_id: int,
    service: DatasetService = Depends(get_dataset_service)
):
    """获取数据集详情"""
    dataset = await service.get_by_id(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="数据集不存在")
    return service.to_response(dataset)


@router.get("/{dataset_id}/preview", response_model=DatasetPreview)
async def preview_dataset(
    dataset_id: int,
    limit: int = 10,
    service: DatasetService = Depends(get_dataset_service)
):
    """预览数据集内容"""
    try:
        return await service.get_preview(dataset_id, limit)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/upload", response_model=DatasetResponse)
async def upload_dataset(
    file: UploadFile = File(..., description="CSV 或 JSON 文件"),
    name: str = Form(..., description="数据集名称"),
    description: str = Form(None, description="数据集描述"),
    text_column: str = Form("text", description="文本列名"),
    label_column: str = Form("label", description="标签列名"),
    service: DatasetService = Depends(get_dataset_service)
):
    """上传数据集文件"""
    # 验证文件类型
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    
    filename = file.filename.lower()
    if not (filename.endswith(".csv") or filename.endswith(".json")):
        raise HTTPException(status_code=400, detail="仅支持 CSV 和 JSON 格式")
    
    # 读取文件内容
    content = await file.read()
    
    # 验证文件大小
    from app.core.config import settings
    if len(content) > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"文件大小超过限制 ({settings.MAX_UPLOAD_SIZE // 1024 // 1024}MB)"
        )
    
    try:
        dataset = await service.create_from_upload(
            file_content=content,
            filename=file.filename,
            name=name,
            description=description,
            text_column=text_column,
            label_column=label_column,
        )
        return service.to_response(dataset)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"上传失败: {e}")
        raise HTTPException(status_code=500, detail="上传处理失败")


@router.delete("/{dataset_id}")
async def delete_dataset(
    dataset_id: int,
    service: DatasetService = Depends(get_dataset_service)
):
    """删除数据集"""
    success = await service.delete(dataset_id)
    if not success:
        raise HTTPException(status_code=404, detail="数据集不存在")
    return {"message": "删除成功", "id": dataset_id}
