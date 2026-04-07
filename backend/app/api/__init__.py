"""API 路由模块"""

from fastapi import APIRouter
from .datasets import router as datasets_router
from .training import router as training_router
from .models import router as models_router
from .prediction import router as prediction_router

# 主路由
api_router = APIRouter()

# 注册子路由
api_router.include_router(datasets_router, prefix="/datasets", tags=["Datasets"])
api_router.include_router(training_router, prefix="/training", tags=["Training"])
api_router.include_router(models_router, prefix="/models", tags=["Models"])
api_router.include_router(prediction_router, prefix="/prediction", tags=["Prediction"])

__all__ = ["api_router"]
