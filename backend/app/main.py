"""
FastAPI 应用入口
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import sys
from concurrent.futures import ProcessPoolExecutor

from app.core.config import settings


# 配置日志
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="DEBUG" if settings.DEBUG else "INFO"
)
logger.add(
    f"{settings.LOGS_DIR}/app_{{time:YYYY-MM-DD}}.log",
    rotation="00:00",
    retention="7 days",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时
    logger.info("=" * 60)
    logger.info(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"🌍 Environment: {settings.ENV}")
    logger.info(f"📁 Data Directory: {settings.DATA_DIR}")
    logger.info(f"📁 Models Directory: {settings.MODELS_DIR}")
    logger.info(f"📁 Logs Directory: {settings.LOGS_DIR}")
    
    # 初始化进程池 (max_workers=2)
    app.state.training_executor = ProcessPoolExecutor(max_workers=2)
    logger.info("🔄 训练进程池已初始化 (max_workers=2)")
    
    # 初始化数据库
    from app.models import init_db
    await init_db()
    
    # 清理无效记录并初始化数据
    from app.models.database import async_session
    from app.services.training_service import TrainingService
    from app.services.dataset_service import DatasetService
    
    async with async_session() as db:
        # 清理无效的数据集记录（文件不存在的）
        dataset_service = DatasetService(db)
        await dataset_service._cleanup_invalid_datasets()
        
        # 初始化内置示例数据集
        await dataset_service.create_builtin()
        logger.info("📊 示例数据集已初始化")
        
        # 清理无效的模型和训练任务记录
        training_service = TrainingService(db)
        cleaned_models, cleaned_jobs = await training_service.cleanup_invalid_records()
        if cleaned_models > 0 or cleaned_jobs > 0:
            logger.info(f"🧹 已清理无效记录: {cleaned_models} 个模型, {cleaned_jobs} 个任务")
    
    logger.info("=" * 60)
    logger.info("✅ Startup Success")
    logger.info(f"🔗 API: http://localhost:{settings.PORT}")
    logger.info(f"📚 Docs: http://localhost:{settings.PORT}/docs")
    logger.info("=" * 60)
    
    yield
    
    # 关闭时
    logger.info("👋 Shutting down...")
    
    # 关闭进程池
    if hasattr(app.state, 'training_executor'):
        logger.info("正在关闭训练进程池...")
        app.state.training_executor.shutdown(wait=True)
        logger.info("训练进程池已关闭")


# 创建 FastAPI 应用
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="基于 PyTorch 的文本情感分类模型训练平台",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
async def health_check():
    """健康检查接口"""
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION
    }


@app.get("/", tags=["Root"])
async def root():
    """根路径"""
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "version": settings.APP_VERSION,
        "docs": "/docs"
    }


# API 路由
from app.api import api_router
app.include_router(api_router, prefix="/api")
