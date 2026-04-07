"""预测 API 路由"""

from typing import List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.prediction_service import PredictionService
from app.schemas.training import PredictionRequest, PredictionResponse

router = APIRouter()


async def get_prediction_service(db: AsyncSession = Depends(get_db)) -> PredictionService:
    return PredictionService(db)


@router.post("", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    service: PredictionService = Depends(get_prediction_service)
):
    """执行情感预测"""
    try:
        result = await service.predict(request.text, request.model_id)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@router.post("/batch")
async def predict_batch(
    texts: List[str],
    model_id: int = None,
    service: PredictionService = Depends(get_prediction_service)
):
    """批量预测"""
    if not texts:
        raise HTTPException(status_code=400, detail="文本列表不能为空")
    
    if len(texts) > 100:
        raise HTTPException(status_code=400, detail="批量预测最多支持 100 条文本")
    
    try:
        results = await service.predict_batch(texts, model_id)
        return {"results": results, "total": len(results)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")
