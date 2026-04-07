"""应用配置"""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field, model_validator


class Settings(BaseSettings):
    """应用设置"""
    
    # 基础配置
    APP_NAME: str = "Sentiment Training Platform"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = Field(default=False)
    ENV: str = Field(default="production")
    
    # 服务器配置
    HOST: str = Field(default="0.0.0.0")
    PORT: int = Field(default=8000)
    
    # 路径配置 - 使用字符串，稍后转换为 Path
    BASE_DIR: str = str(Path(__file__).resolve().parent.parent.parent)
    DATA_DIR: Optional[str] = None
    MODELS_DIR: Optional[str] = None
    LOGS_DIR: Optional[str] = None
    
    # 数据库配置
    DATABASE_URL: Optional[str] = None
    
    # 训练配置
    MAX_UPLOAD_SIZE: int = 100 * 1024 * 1024  # 100MB
    DEFAULT_BATCH_SIZE: int = 32
    DEFAULT_EPOCHS: int = 10
    DEFAULT_LEARNING_RATE: float = 0.001
    
    # BERT 配置
    BERT_MODEL_NAME: str = "bert-base-chinese"
    
    @model_validator(mode='after')
    def set_default_paths(self):
        """设置默认路径"""
        base_dir = Path(self.BASE_DIR)
        
        if self.DATA_DIR is None:
            self.DATA_DIR = str(base_dir / "data")
        if self.MODELS_DIR is None:
            self.MODELS_DIR = str(base_dir / "models" / "saved")
        if self.LOGS_DIR is None:
            self.LOGS_DIR = str(base_dir / "logs")
        if self.DATABASE_URL is None:
            self.DATABASE_URL = f"sqlite+aiosqlite:///{self.DATA_DIR}/sentiment.db"
        
        # 确保目录存在
        Path(self.DATA_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.MODELS_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.LOGS_DIR).mkdir(parents=True, exist_ok=True)
        (Path(self.DATA_DIR) / "uploads").mkdir(exist_ok=True)
        (Path(self.DATA_DIR) / "sample").mkdir(exist_ok=True)
        
        return self
    
    @property
    def data_path(self) -> Path:
        return Path(self.DATA_DIR)
    
    @property
    def models_path(self) -> Path:
        return Path(self.MODELS_DIR)
    
    @property
    def logs_path(self) -> Path:
        return Path(self.LOGS_DIR)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
